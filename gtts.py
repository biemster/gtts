#!/usr/bin/env python3
r"""
gtts.py - Phase 0 Pure-Python/NumPy Reference Pipeline for burdock_valerian_model.

Usage:
    ./gtts.py en-us-x-multi out_burdock --text "good morning this is a test of the speech engine" --inspect-frames --out test_cal.wav
    ./gtts.py en-us-x-multi out_burdock --text "hello world" --speaker hol --stdout | aplay -r24000 -fFLOAT_LE -c1
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import wave
from collections import defaultdict
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# Protobuf Wire Helpers
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int):
    val, shift = 0, 0
    while pos < len(buf):
        b = buf[pos]; pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint")


def parse_pb(buf: bytes):
    pos, end, out = 0, len(buf), []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fnum, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 1:
            v = buf[pos:pos + 8]; pos += 8
        elif wt == 2:
            n, pos = _read_varint(buf, pos)
            v = buf[pos:pos + n]; pos += n
        elif wt == 5:
            v = buf[pos:pos + 4]; pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wt}")
        out.append((fnum, wt, v))
    return out


def safe_str(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.hex()


# ---------------------------------------------------------------------------
# Pack & Weights Loader
# ---------------------------------------------------------------------------
class BurdockModel:
    def __init__(self, pack_dir: Path, burdock_dir: Path):
        self.pack_dir = pack_dir
        self.burdock_dir = burdock_dir
        self.graph = json.loads((burdock_dir / "graph.json").read_text(encoding="utf-8"))
        self.wbytes = (burdock_dir / "weights.bin").read_bytes()
        self.sg = self.graph["subgraphs"][0]
        self.tensors_meta = self.sg["tensors"]
        self.consts = {}
        self._load_constants()
        self.speakers = self._load_speakers()
        self.phonology = self._load_phonology()
        self.param_spec = self._load_params_pb()

    def _load_constants(self):
        dt_map = {"FLOAT32": np.float32, "INT32": np.int32, "INT8": np.int8, "INT64": np.int64}
        for t in self.tensors_meta:
            if t["const_bytes"] > 0:
                off = t["weights_bin_offset"]
                sz = t["weights_bin_size"]
                arr = np.frombuffer(self.wbytes[off:off + sz], dtype=dt_map[t["dtype"]]).reshape(t["shape"]).copy()
                if t["dtype"] == "INT8" and t["quantization"]:
                    arr = arr.astype(np.float32) * np.float32(t["quantization"]["scales"][0])
                self.consts[t["index"]] = arr
            elif t.get("is_variable"):
                shp = t["shape"] if t["shape"] else [1]
                self.consts[t["index"]] = np.zeros(shp, dtype=dt_map.get(t["dtype"], np.float32))

    def _load_speakers(self):
        bpt = self.pack_dir / "backend_pipeline.textproto"
        gains = {}
        if bpt.exists():
            txt = bpt.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r'speaker:\s*"([^"]+)".*?output_gain:\s*([0-9.eE+-]+)', txt, re.S):
                gains[m.group(1)] = float(m.group(2))
        return gains

    def _load_phonology(self):
        raw = (self.pack_dir / "en_us_phonology.pb").read_bytes()
        info = {}
        for fnum, wt, val in parse_pb(raw):
            if fnum == 3 and wt == 2:
                d = {k: (safe_str(v) if swt == 2 else v) for k, swt, v in parse_pb(val)}
                ph = d.get(1)
                if ph:
                    info[ph] = d
        info.setdefault("sil", {1: "sil", 10: 0})
        return info

    def _load_params_pb(self):
        raw = (self.pack_dir / "burdock_model.params.pb").read_bytes()
        f1_list = []
        f2_groups = defaultdict(list)
        for fnum, wt, val in parse_pb(raw):
            if fnum == 1 and wt == 2:
                d = {k: v for k, _, v in parse_pb(val)}
                f1_list.append(d)
            elif fnum == 2 and wt == 2:
                feat_key = None
                entry = {}
                for k, swt, sval in parse_pb(val):
                    if k == 1 and swt == 2:
                        feat_key = tuple((fk, fv) for fk, _, fv in parse_pb(sval))
                    elif swt == 2:
                        entry[k] = safe_str(sval)
                    elif swt == 0:
                        entry[k] = sval
                f2_groups[feat_key].append(entry.get(3, entry.get(4)))
        return {"f1": f1_list, "f2": dict(f2_groups)}


# ---------------------------------------------------------------------------
# 84-Op NumPy Execution Engine for burdock_valerian_model
# ---------------------------------------------------------------------------
def _sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _apply_act(x, act_id: int):
    if act_id == 0:
        return x
    if act_id == 1:
        return np.maximum(0.0, x)
    if act_id == 2:
        return np.clip(x, -1.0, 1.0)
    if act_id == 3:
        return np.clip(x, 0.0, 6.0)
    if act_id == 4:
        return np.tanh(x)
    raise ValueError(f"Unsupported activation {act_id}")


def op_unroll_broadcast_idx(inputs) -> np.ndarray:
    if len(inputs) == 2:
        starts = np.asarray(inputs[0], dtype=np.int64).ravel()
        ends = np.asarray(inputs[1], dtype=np.int64).ravel()
        counts = np.maximum(0, ends - starts)
    elif len(inputs) == 1:
        counts = np.maximum(0, np.rint(np.asarray(inputs[0], dtype=np.float64)).astype(np.int64).ravel())
    else:
        raise ValueError(f"UNROLL_BROADCAST_IDX expected 1 or 2 inputs, got {len(inputs)}")
    return np.repeat(np.arange(counts.size, dtype=np.int32), counts)


def op_durations_to_idx(durs) -> tuple[np.ndarray, np.ndarray]:
    d = np.maximum(0, np.rint(np.asarray(durs, dtype=np.float64)).astype(np.int32).ravel())
    ends = np.cumsum(d, dtype=np.int32)
    starts = ends - d
    return starts, ends


def op_coarse_coding(lengths, code_length: int, pad_length: int,
                     mode: str = "cosine", radius: float = 2.0) -> np.ndarray:
    """Exact match to speech::tts::coarse_coding::CoarseCodeBatch(int L, int k, float* out) @0x942630."""
    lens = np.maximum(0, np.rint(np.asarray(lengths, dtype=np.float64)).astype(np.int32).ravel())
    k = int(code_length)
    total = int(lens.sum())
    out = np.zeros((total, 1, k), dtype=np.float32)
    bins = np.arange(k, dtype=np.float64)[None, :]

    cur = 0
    for L in lens:
        if L <= 0:
            continue
        if k == 1:
            feats = np.arange(L, dtype=np.float32)[:, None]
        else:
            pos = np.zeros(L, dtype=np.float64) if L == 1 else (np.arange(L, dtype=np.float64) / float(L - 1))
            scaled = pos * float(k - 1)
            diff = scaled[:, None] - bins
            dist = np.abs(diff)
            if mode == "cosine":
                feats = np.where(dist < radius, 0.5 * (1.0 + np.cos(np.pi * diff / radius)), 0.0)
            elif mode == "gaussian":
                feats = np.exp(-0.5 * (dist / 0.55) ** 2)
            else:
                feats = np.maximum(0.0, 1.0 - dist / radius)
        out[cur:cur + L, 0, :] = feats.astype(np.float32)
        cur += L
    return out


def op_modify_and_round_durations(pred_sec, dur_override, dur_scale, frame_shift_arr, phone_to_syl):
    """Exact match to MODIFY_AND_ROUND_DURATIONS::Invoke @0x9429d0."""
    pred = np.asarray(pred_sec, dtype=np.float64).ravel()
    ovr = np.asarray(dur_override, dtype=np.float64).ravel()
    scl = np.asarray(dur_scale, dtype=np.float64).ravel()
    dt = float(np.asarray(frame_shift_arr).ravel()[0])
    p2s = np.asarray(phone_to_syl, dtype=np.int64).ravel()

    n_syl = int(p2s.max()) + 1 if p2s.size > 0 else 0
    phone_sec = np.zeros(pred.size, dtype=np.float32)
    phone_frames = np.zeros(pred.size, dtype=np.int32)
    syl_sec = np.zeros(n_syl, dtype=np.float32)
    syl_frames = np.zeros(n_syl, dtype=np.int32)

    residual = 0.0
    for i in range(pred.size):
        d = ovr[i] if (ovr.size == pred.size and ovr[i] > 0.0) else pred[i]
        s = scl[i] if scl.size == pred.size else (scl[0] if scl.size == 1 else 1.0)
        target = residual + d * s
        clamped = max(target, dt)
        nf = int(round(clamped / dt))
        rf = float(np.float32(nf) * np.float32(dt))
        phone_sec[i] = rf
        phone_frames[i] = nf
        syl_sec[p2s[i]] += rf
        syl_frames[p2s[i]] += nf
        residual = clamped - rf

    return (
        phone_sec.reshape(-1, 1, 1),
        phone_frames,
        syl_sec.reshape(-1, 1, 1),
        syl_frames,
    )


def op_fused_seq_lstm(x, w_i, bias, w_r, proj_w=None, gate_order="ifoc"):
    """Exact match to FUSED_SEQ_LSTM::Eval @0x93a570 (q0=i, q1=f, q2=o, q3=g)."""
    T = x.shape[0]
    C = bias.size // 4
    P = proj_w.shape[0] if proj_w is not None else w_r.shape[1]
    h = np.zeros((1, P), dtype=np.float32)
    c = np.zeros((1, C), dtype=np.float32)
    out = np.empty((T, 1, P), dtype=np.float32)

    w_i_T = w_i.T
    w_r_T = w_r.T
    proj_T = proj_w.T if proj_w is not None else None
    x_proj = x.reshape(T, x.shape[2]) @ w_i_T + bias

    for t in range(T):
        gates = x_proj[t:t + 1] + h @ w_r_T
        q0, q1, q2, q3 = gates[:, :C], gates[:, C:2*C], gates[:, 2*C:3*C], gates[:, 3*C:]
        if gate_order == "ifoc":
            i, f, o, g = _sigmoid(q0), _sigmoid(q1), _sigmoid(q2), np.tanh(q3)
        elif gate_order == "ifco":
            i, f, g, o = _sigmoid(q0), _sigmoid(q1), np.tanh(q2), _sigmoid(q3)
        elif gate_order == "icfo":
            i, g, f, o = _sigmoid(q0), np.tanh(q1), _sigmoid(q2), _sigmoid(q3)
        else:
            raise ValueError(gate_order)
        c = f * c + i * g
        m = o * np.tanh(c)
        h = m @ proj_T if proj_T is not None else m
        out[t] = h
    return out


def op_sequence_rnn(x, w_i, w_r, bias, h_init=None, act_id=0):
    T = x.shape[0]
    H = bias.size
    h = np.array(h_init, dtype=np.float32).reshape(1, H) if h_init is not None else np.zeros((1, H), dtype=np.float32)
    out = np.empty((T, 1, H), dtype=np.float32)
    w_r_T = w_r.T
    x_proj = x.reshape(T, x.shape[2]) @ w_i.T + bias
    for t in range(T):
        h = _apply_act(x_proj[t:t + 1] + h @ w_r_T, act_id)
        out[t] = h
    return out


def run_burdock_graph(model: BurdockModel, feed: dict[int, np.ndarray],
                      coarse_mode="cosine", coarse_radius=2.0, lstm_order="ifoc",
                      return_tids=(90, 94, 95, 190)) -> dict[int, np.ndarray]:
    env = {k: v for k, v in model.consts.items()}
    env.update(feed)

    for op in model.sg["operators"]:
        name = op["op"]
        ins = [env.get(i) if i >= 0 else None for i in op["inputs"]]
        outs_idx = op["outputs"]
        opts = op["builtin_options"]

        if name == "ADD":
            env[outs_idx[0]] = _apply_act(ins[0] + ins[1], opts.get("FusedActivationFunction", 0))
        elif name == "SUB":
            env[outs_idx[0]] = _apply_act(ins[0] - ins[1], opts.get("FusedActivationFunction", 0))
        elif name == "MUL":
            env[outs_idx[0]] = _apply_act(ins[0] * ins[1], opts.get("FusedActivationFunction", 0))
        elif name == "FULLY_CONNECTED":
            x, w, b = ins[0], ins[1], ins[2]
            b_flat = b.reshape(-1) if b is not None else 0.0
            env[outs_idx[0]] = _apply_act(x @ w.T + b_flat, opts.get("FusedActivationFunction", 0))
        elif name == "GATHER":
            params, indices = ins[0], np.asarray(ins[1], dtype=np.int64)
            env[outs_idx[0]] = np.take(params, indices, axis=opts.get("Axis", 0))
        elif name == "CONCATENATION":
            env[outs_idx[0]] = _apply_act(np.concatenate(ins, axis=opts.get("Axis", -1)),
                                          opts.get("FusedActivationFunction", 0))
        elif name == "TILE":
            reps = np.asarray(ins[1], dtype=np.int64).ravel()
            env[outs_idx[0]] = np.tile(ins[0], reps)
        elif name == "SUM":
            axes = tuple(int(a) for a in np.asarray(ins[1]).ravel())
            env[outs_idx[0]] = np.sum(ins[0], axis=axes, keepdims=bool(opts.get("KeepDims", False)))
        elif name == "SHAPE":
            env[outs_idx[0]] = np.array(ins[0].shape, dtype=np.int32)
        elif name == "SPLIT_V":
            val, sizes, axis = ins[0], np.asarray(ins[1], dtype=np.int64).ravel(), int(np.asarray(ins[2]).ravel()[0])
            parts = np.split(val, np.cumsum(sizes[:-1]), axis=axis)
            for oid, p in zip(outs_idx, parts):
                env[oid] = p
        elif name == "CUSTOM:UNROLL_BROADCAST_IDX":
            env[outs_idx[0]] = op_unroll_broadcast_idx(ins)
        elif name == "CUSTOM:COARSE_CODING":
            code_len = int(np.asarray(ins[1]).ravel()[0])
            pad_len = int(np.asarray(ins[2]).ravel()[0])
            env[outs_idx[0]] = op_coarse_coding(ins[0], code_len, pad_len, mode=coarse_mode, radius=coarse_radius)
        elif name == "CUSTOM:FUSED_SEQ_LSTM":
            env[outs_idx[0]] = op_fused_seq_lstm(ins[0], ins[1], ins[2], ins[3], ins[4], gate_order=lstm_order)
        elif name == "UNIDIRECTIONAL_SEQUENCE_RNN":
            h_init = ins[4] if len(ins) > 4 else None
            env[outs_idx[0]] = op_sequence_rnn(ins[0], ins[1], ins[2], ins[3], h_init=h_init,
                                               act_id=opts.get("FusedActivationFunction", 0))
        elif name == "CUSTOM:MODIFY_AND_ROUND_DURATIONS":
            o0, o1, o2, o3 = op_modify_and_round_durations(ins[0], ins[1], ins[2], ins[3], ins[4])
            env[outs_idx[0]], env[outs_idx[1]], env[outs_idx[2]], env[outs_idx[3]] = o0, o1, o2, o3
        elif name == "CUSTOM:DURATIONS_TO_IDX":
            s_idx, e_idx = op_durations_to_idx(ins[0])
            env[outs_idx[0]], env[outs_idx[1]] = s_idx, e_idx
        else:
            raise NotImplementedError(f"Op {op['index']} {name} not implemented")

    tids = set(model.sg["outputs"]) | set(return_tids)
    return {oid: env[oid] for oid in tids if oid in env}


# ---------------------------------------------------------------------------
# Phase 0 Linguistic Frontend & Feature Builder (AddSpecification Spec)
# ---------------------------------------------------------------------------
MINI_DICT = {
    "sil": [["sil"]],
    "hello": [["h", "@"], ["l", "oU"]],
    "world": [["w", "@`", "l", "d"]],
    "this": [["D", "I", "s"]],
    "is": [["I", "z"]],
    "a": [["@"]],
    "test": [["t", "E", "s", "t"]],
    "of": [["V", "v"]],
    "the": [["D", "@"]],
    "speech": [["s", "p", "i:", "tS"]],
    "engine": [["E", "n"], ["dZ", "@", "n"]],
    "good": [["g", "U", "d"]],
    "morning": [["m", "O:", "r\\"], ["n", "@", "N"]],
    "google": [["g", "u:"], ["g", "@", "l"]],
    "voice": [["v", "OI", "s"]],
    "zero": [["z", "i:"], ["r\\", "oU"]],
    "phase": [["f", "eI", "z"]],
}

FUNC_WORDS = {
    "a": "FUNCTION", "an": "FUNCTION", "the": "FUNCTION",
    "of": "FUNCTION", "in": "FUNCTION", "on": "FUNCTION", "to": "FUNCTION",
    "for": "FUNCTION", "with": "FUNCTION", "at": "FUNCTION", "by": "FUNCTION",
    "from": "FUNCTION", "is": "FUNCTION", "are": "FUNCTION", "was": "FUNCTION",
    "were": "FUNCTION", "be": "FUNCTION", "and": "FUNCTION", "or": "FUNCTION",
    "but": "FUNCTION", "this": "FUNCTION_NR", "that": "FUNCTION_NR",
    "these": "FUNCTION_NR", "those": "FUNCTION_NR",
}

IPA_TO_XSAMPA = {
    "ɑ": "A:", "ɑː": "A:", "æ": "{", "ʌ": "V", "ɔ": "O:", "ɔː": "O:",
    "aʊ": "aU", "aɪ": "aI", "ə": "@", "ɚ": "@`", "ɝ": "@`", "ɛ": "E",
    "eɪ": "eI", "ɪ": "I", "i": "i:", "iː": "i:", "oʊ": "oU", "ɔɪ": "OI",
    "ʊ": "U", "u": "u:", "uː": "u:", "b": "b", "tʃ": "tS", "d": "d",
    "ð": "D", "f": "f", "ɡ": "g", "g": "g", "h": "h", "dʒ": "dZ",
    "k": "k", "l": "l", "m": "m", "n": "n", "ŋ": "N", "p": "p",
    "ɹ": "r\\", "r": "r\\", "s": "s", "ʃ": "S", "t": "t", "θ": "T",
    "v": "v", "w": "w", "j": "j", "z": "z", "ʒ": "Z", "ɾ": "t", "ʔ": "t",
}


def text_to_word_syllables(text: str, xsampa: str | None = None):
    if xsampa:
        words = []
        for w in [x.strip() for x in xsampa.split("|") if x.strip()]:
            syls = []
            for s in [y.strip() for y in w.split(".") if y.strip()]:
                stress = 100
                if s.startswith("'"):
                    stress, s = 101, s[1:].strip()
                elif s.startswith(","):
                    stress, s = 102, s[1:].strip()
                syls.append((s.split(), stress))
            words.append(("word", syls))
        return words

    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    words = []
    for tok in tokens:
        if tok in MINI_DICT:
            syls = [(ph, 101 if idx == 0 else 100) for idx, ph in enumerate(MINI_DICT[tok])]
            words.append((tok, syls))
        elif shutil.which("espeak-ng"):
            res = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", tok],
                                 capture_output=True, text=True, timeout=5)
            ipa = res.stdout.strip()
            phones, i = [], 0
            while i < len(ipa):
                if ipa[i:i + 2] in IPA_TO_XSAMPA:
                    phones.append(IPA_TO_XSAMPA[ipa[i:i + 2]]); i += 2
                elif ipa[i] in IPA_TO_XSAMPA:
                    phones.append(IPA_TO_XSAMPA[ipa[i]]); i += 1
                else:
                    i += 1
            if not phones:
                phones = ["t", "E", "s", "t"]
            words.append((tok, [(phones, 101)]))
        else:
            raise ValueError(
                f"Word {tok!r} not in Phase-0 mini dictionary and 'espeak-ng' not found.\n"
                f"Pass --xsampa \"...\" or use words from: {sorted(MINI_DICT.keys())}"
            )
    return words


def build_feature_feeds(m: BurdockModel, words_syls, speaker: str = "hol",
                        dur_scale: float = 1.0, end_sil_sec: float = 0.35):
    all_words = [("sil", [(["sil"], 100)])] + words_syls + [("sil", [(["sil"], 100)])]

    syl_starts, syl_ends = [], []
    ph_starts, ph_ends = [], []
    flat_syls = []
    flat_phones = []

    for wi, (wtext, syls) in enumerate(all_words):
        syl_starts.append(len(flat_syls))
        for si, (phs, stress) in enumerate(syls):
            ph_starts.append(len(flat_phones))
            s_idx = len(flat_syls)
            flat_syls.append((phs, stress, wi, si, len(syls)))
            for pi, p in enumerate(phs):
                flat_phones.append((p, s_idx, wi, pi, len(phs)))
            ph_ends.append(len(flat_phones))
        syl_ends.append(len(flat_syls))

    W, S, P = len(all_words), len(flat_syls), len(flat_phones)
    f2 = m.param_spec["f2"]

    def get_vocab(fam, fid, ctx=0):
        return f2.get(((3, ctx), (12, fam), (13, fid)),
               f2.get(((2, ctx), (12, fam), (13, fid)), []))

    genders = get_vocab(3, 16, ctx=0)
    speakers = get_vocab(3, 94, ctx=0)
    puncts = get_vocab(5, 86, ctx=0)
    word_pos = get_vocab(5, 112, ctx=0)
    stresses = get_vocab(4, 95, ctx=0)
    vowels = get_vocab(4, 106, ctx=0)

    ph_21 = get_vocab(1, 21, ctx=0)
    ph_29 = get_vocab(1, 29, ctx=0)
    ph_31 = get_vocab(1, 31, ctx=0)
    ph_32 = get_vocab(1, 32, ctx=0)
    ph_84 = get_vocab(1, 84, ctx=0)
    ph_85 = get_vocab(1, 85, ctx=0)

    assert len(speakers) == 29 and len(ph_32) == 41 and len(vowels) == 16

    # 1. Sentence [1, 1, 147]: Field 2 (gender[2], speaker[29], intent[115]) + Field 1 (n_sent)
    sent_x = np.zeros((1, 1, 147), dtype=np.float32)
    spk_gender = "male" if speaker in ("jmp", "tme", "iod", "iof", "iol", "iom", "tpd") else "female"
    if spk_gender in genders:
        sent_x[0, 0, genders.index(spk_gender)] = 1.0
    if speaker in speakers:
        sent_x[0, 0, 2 + speakers.index(speaker)] = 1.0
    sent_x[0, 0, 146] = float(_sigmoid(1.0))

    # 2. Word [W, 1, 105]: col 0 (13:247), 1..39 (13:86), 40..78 (13:96), 79..93 (13:112), 94..104 (sigmoid scalars)
    word_x = np.zeros((W, 1, 105), dtype=np.float32)
    w_sil_id = puncts.index("WORD_IS_SIL")
    w_none_id = puncts.index("none")
    w_other_id = puncts.index("OTHER")
    non_sil_w = max(1, W - 2)
    is_func = [wtext in FUNC_WORDS for wtext, _ in all_words]

    for wi in range(W):
        for c, wj in enumerate((wi, wi + 1, wi + 2)):
            if 0 <= wj < W:
                wj_sil = (wj == 0 or wj == W - 1)
                p86 = w_sil_id if wj_sil else (w_other_id if wj == 1 else w_none_id)
                p96 = w_sil_id if wj_sil else (w_other_id if wj == W - 2 else w_none_id)
                word_x[wi, 0, 1 + c * 13 + p86] = 1.0
                word_x[wi, 0, 40 + c * 13 + p96] = 1.0
                pos_tag = FUNC_WORDS.get(all_words[wj][0])
                if pos_tag in word_pos:
                    word_x[wi, 0, 79 + c * 5 + word_pos.index(pos_tag)] = 1.0

        is_sil = (wi == 0 or wi == W - 1)
        if is_sil:
            scalars = [0, 0, 0, 0, 0, 0, 1, 1 if wi == 0 else 0, 2 if wi == 0 else 0, 0, 0]
        else:
            w_idx = wi - 1
            w_rem = non_sil_w - 1 - w_idx
            c_before = sum(1 for j in range(1, wi) if not is_func[j])
            c_after = sum(1 for j in range(wi + 1, W - 1) if not is_func[j])
            next_c = next((j - wi for j in range(wi + 1, W - 1) if not is_func[j]), 0)
            prev_c = next((wi - j for j in range(wi - 1, 0, -1) if not is_func[j]), 0)
            n_syl = len(all_words[wi][1])
            n_syl_nxt = len(all_words[wi + 1][1]) if wi + 1 < W - 1 else 0
            n_syl_prv = len(all_words[wi - 1][1]) if wi - 1 > 0 else (2 if wi == 1 else 0)
            scalars = [c_before, 0, w_idx, c_after, 0, w_rem, n_syl, n_syl_nxt, n_syl_prv, next_c, prev_c]
        word_x[wi, 0, 94:105] = _sigmoid(np.array(scalars, dtype=np.float32))

    # 3. Syllable [S, 1, 68]: 0..8 (13:95 stress), 9..56 (13:106 vowel), 57..67 (sigmoid scalars)
    syl_x = np.zeros((S, 1, 68), dtype=np.float32)
    syl_is_stressed = [flat_syls[s][1] == 101 for s in range(S)]
    non_sil_s = max(1, S - 2)
    for si in range(S):
        phs, stress, wi, pos_w, n_sw = flat_syls[si]
        for c, sj in enumerate((si, si + 1, si + 2)):
            if 0 <= sj < S:
                s_phs, s_st, _, _, _ = flat_syls[sj]
                if s_phs != ["sil"]:
                    if s_st in stresses:
                        syl_x[si, 0, c * 3 + stresses.index(s_st)] = 1.0
                    sv = next((p for p in s_phs if p in vowels), None)
                    if sv in vowels:
                        syl_x[si, 0, 9 + c * 16 + vowels.index(sv)] = 1.0
                syl_x[si, 0, 57 + c] = float(_sigmoid(len(s_phs)))
            else:
                syl_x[si, 0, 57 + c] = 0.5

        if phs == ["sil"]:
            rest = [0, 0, 0, 0, 0, 0, 0, 0]
        else:
            s_idx = si - 1
            s_rem = non_sil_s - 1 - s_idx
            st_before = sum(1 for j in range(1, si) if syl_is_stressed[j])
            st_after = sum(1 for j in range(si + 1, S - 1) if syl_is_stressed[j])
            nxt_st = next((j - si for j in range(si + 1, S - 1) if syl_is_stressed[j]), 0)
            prv_st = next((si - j for j in range(si - 1, 0, -1) if syl_is_stressed[j]), 0)
            rest = [st_before, s_idx, pos_w, st_after, s_rem, n_sw - 1 - pos_w, nxt_st, prv_st]
        syl_x[si, 0, 60:68] = _sigmoid(np.array(rest, dtype=np.float32))

    # 4. Phoneme [P, 1, 223]: Field 1 (9=0) [0..17] -> Field 2 [18..218] -> Field 1 (9=1) [219..222]
    ph_x = np.zeros((P, 1, 223), dtype=np.float32)
    word_ph_spans = {}
    for pi, (_, si, wi, _, _) in enumerate(flat_phones):
        if wi not in word_ph_spans:
            word_ph_spans[wi] = [pi, pi]
        word_ph_spans[wi][1] = pi

    for pi, (ph, si, wi, pos_s, n_ps) in enumerate(flat_phones):
        for c, pj in enumerate((pi, pi + 1, pi + 2)):
            if 0 <= pj < P:
                p_name = flat_phones[pj][0]
                p_info = m.phonology.get(p_name, {})
                is_sil_p = (p_name == "sil")
                is_v = bool(p_info.get(10, 0))
                is_voiced = bool(p_info.get(8, is_v))
                is_cons = (not is_v) and (not is_sil_p)
                is_lax = bool(p_info.get(11, 0))
                is_round = bool(p_info.get(7, 0))
                is_schwa = bool(p_info.get(9, 0))

                if is_lax:    ph_x[pi, 0, 0 + c] = 1.0
                if is_cons:   ph_x[pi, 0, 3 + c] = 1.0
                if is_round:  ph_x[pi, 0, 6 + c] = 1.0
                if is_schwa:  ph_x[pi, 0, 9 + c] = 1.0
                if is_voiced: ph_x[pi, 0, 12 + c] = 1.0
                if is_v:      ph_x[pi, 0, 15 + c] = 1.0

                if p_info.get(2) in ph_21: ph_x[pi, 0, 18 + c * 6 + ph_21.index(p_info[2])] = 1.0
                if p_info.get(4) in ph_29: ph_x[pi, 0, 36 + c * 3 + ph_29.index(p_info[4])] = 1.0
                if p_info.get(6) in ph_31: ph_x[pi, 0, 45 + c * 5 + ph_31.index(p_info[6])] = 1.0
                if p_name in ph_32:        ph_x[pi, 0, 60 + c * 41 + ph_32.index(p_name)] = 1.0
                if p_info.get(5) in ph_84: ph_x[pi, 0, 183 + c * 7 + ph_84.index(p_info[5])] = 1.0
                if p_info.get(3) in ph_85: ph_x[pi, 0, 204 + c * 5 + ph_85.index(p_info[3])] = 1.0

        if ph == "sil":
            p_scalars = [0, 0, 0, 0]
        else:
            w0, w1 = word_ph_spans[wi]
            p_scalars = [pos_s, pi - w0, n_ps - 1 - pos_s, w1 - pi]
        ph_x[pi, 0, 219:223] = _sigmoid(np.array(p_scalars, dtype=np.float32))

    dur_ovr = np.full((P, 1, 1), -1.0, dtype=np.float32)
    if P > 0 and end_sil_sec > 0.0:
        dur_ovr[-1, 0, 0] = np.float32(end_sil_sec)

    return [p[0] for p in flat_phones], {
        0: np.array([0], dtype=np.int32),
        1: np.array([W], dtype=np.int32),
        2: np.array(syl_starts, dtype=np.int32),
        3: np.array(syl_ends, dtype=np.int32),
        4: np.array(ph_starts, dtype=np.int32),
        5: np.array(ph_ends, dtype=np.int32),
        6: sent_x,
        14: word_x,
        22: np.zeros((1, 1, 256), dtype=np.float32),
        27: syl_x,
        61: ph_x,
        91: dur_ovr,
        92: np.full((P, 1, 1), dur_scale, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Frame Spectral Inspector
# ---------------------------------------------------------------------------
def inspect_predicted_frames(frames: np.ndarray, phone_names: list[str], phone_frames: np.ndarray,
                           sr: int = 24000, alpha: float = 0.46, file=sys.stdout):
    n_fft = 1024
    half = n_fft // 2 + 1
    freqs_hz = np.linspace(0.0, sr * 0.5, half)
    w_tilde = math.pi * np.log1p(freqs_hz / 700.0) / math.log1p((sr * 0.5) / 700.0)
    m_idx = np.arange(40, dtype=np.float64)[None, :]
    basis = np.exp(-1j * w_tilde[:, None] * m_idx)
    freqs_hz = np.linspace(0.0, sr * 0.5, half)

    ph_per_frame = np.repeat(phone_names, phone_frames.astype(int))
    print("\n=== Frame-by-Frame Acoustic Inspection (every 4th frame) ===", file=file)
    print("  frame  ph    c0    c1    c2    bap0  bap6   f0_Hz   vuv    top-2 spectral peaks (150..4500Hz)", file=file)
    lo_bin = int(150.0 / (sr * 0.5) * (half - 1))
    hi_bin = int(4500.0 / (sr * 0.5) * (half - 1))
    for t in range(0, frames.shape[0], 4):
        mc = frames[t, :40].astype(np.float64)
        log_mag = np.real(basis @ mc)
        sub = log_mag[lo_bin:hi_bin]
        peaks = np.where((sub[1:-1] > sub[:-2]) & (sub[1:-1] > sub[2:]))[0] + 1 + lo_bin
        peaks = sorted(peaks, key=lambda idx: -log_mag[idx])[:2]
        pk_hz = [int(round(freqs_hz[p])) for p in sorted(peaks)]
        f0 = math.exp(float(frames[t, 47]))
        ph_lbl = ph_per_frame[t] if t < len(ph_per_frame) else "?"
        print(f"  {t:4d}  {ph_lbl:4s} {mc[0]:5.2f} {mc[1]:5.2f} {mc[2]:5.2f}  "
              f"{frames[t,40]:4.2f}  {frames[t,46]:4.2f}  {f0:6.1f}  {frames[t,48]:5.2f}   {pk_hz}", file=file)


# ---------------------------------------------------------------------------
# Vocaine-Aligned Harmonic + Aperiodic MCEP Vocoder (24 kHz, alpha=0.46)
# ---------------------------------------------------------------------------
def vocode_mcep_bap(frames: np.ndarray, sr: int = 24000, hop_sec: float = 0.005,
                    alpha: float = 0.46, output_gain: float = 1.0,
                    trim_start_sec: float = 0.015, pf_beta: float = 0.221581,
                    max_voiced_hz: float = 7000.0, bap_scale: float = 1.0,
                    vuv_thresh: float = 0.0, mute_silences: bool = True,
                    normalize: bool = True) -> np.ndarray:
    trim_frames = int(round(trim_start_sec / hop_sec))
    if frames.shape[0] > trim_frames + 2:
        frames = frames[trim_frames:]

    F = frames.shape[0]
    hop = int(round(sr * hop_sec))
    n_fft = 1024
    half = n_fft // 2 + 1

    mcep = frames[:, :40].astype(np.float64)
    bap = np.clip(frames[:, 40:47].astype(np.float64) * bap_scale, 0.0, 0.99)
    log_f0 = frames[:, 47].astype(np.float64)
    vuv = frames[:, 48].astype(np.float64)

    freqs_hz = np.linspace(0.0, sr * 0.5, half)
    w_tilde = math.pi * np.log1p(freqs_hz / 700.0) / math.log1p((sr * 0.5) / 700.0)
    cos_m = np.cos(w_tilde[:, None] * np.arange(40, dtype=np.float64)[None, :])
    freqs_hz = np.linspace(0.0, sr * 0.5, half)

    # 7-band centers for 24 kHz (ConstructBandApEnvelope linear scale)
    band_centers_hz = np.array([250.0, 850.0, 1700.0, 2850.0, 4350.0, 6350.0, 9500.0])

    voiced = vuv > vuv_thresh
    f0_arr = np.where(voiced, np.clip(np.exp(log_f0), 55.0, 480.0), 0.0)

    seg_len = 2 * hop
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(seg_len) / seg_len))
    t_idx = np.arange(seg_len, dtype=np.float64)
    y_out = np.zeros(F * hop + n_fft, dtype=np.float64)
    rng = np.random.default_rng(12345)
    noise_buf = rng.standard_normal(F * hop + n_fft)

    max_harm = int(min(max_voiced_hz, sr * 0.48) / 55.0) + 1
    harm_phases = rng.uniform(0.0, 2.0 * math.pi, size=max_harm)

    for t in range(F):
        s0 = t * hop
        c = mcep[t]
        base_log = c[0] + c[1] * cos_m[:, 1]
        hi_log = cos_m[:, 2:] @ c[2:]
        amp_pre = np.exp(np.clip(base_log + hi_log, -15.0, 15.0))
        amp_pf = np.exp(np.clip(base_log + (1.0 + pf_beta) * hi_log, -15.0, 15.0))
        eq = math.sqrt(np.sum(amp_pre**2) / (np.sum(amp_pf**2) + 1e-12))
        mag = amp_pf * eq

        # Mute near-silence frames matching AudioManipulationParams.mute_silences
        if mute_silences and not voiced[t] and c[0] < 3.6:
            mag *= 0.05

        ap_spec = np.interp(freqs_hz, band_centers_hz, bap[t])
        ap_spec = np.where(freqs_hz > max_voiced_hz, 1.0, ap_spec)
        if not voiced[t]:
            ap_spec[:] = 1.0

        # Aperiodic component (filtered noise)
        xn = noise_buf[s0:s0 + seg_len] * win
        Xn = np.fft.rfft(xn, n=n_fft)
        y_noise = np.fft.irfft(mag * ap_spec * Xn, n=n_fft)[:seg_len] * win

        # Harmonic sinusoidal component (ProcessVoiced: harmonic amplitudes + ±pi*ap phase jitter)
        y_harm = np.zeros(seg_len, dtype=np.float64)
        if voiced[t]:
            f0 = f0_arr[t]
            n_h = min(max_harm - 1, int(min(max_voiced_hz, sr * 0.48) / f0))
            if n_h >= 1:
                ks = np.arange(1, n_h + 1, dtype=np.float64)
                f_k = ks * f0
                amp_k = np.interp(f_k, freqs_hz, mag)
                ap_k = np.interp(f_k, freqs_hz, ap_spec)
                hp_k = np.sqrt(np.maximum(0.0, 1.0 - ap_k**2))
                # Normalize energy relative to hop/f0
                scale = math.sqrt(2.0 * f0 / sr)
                jitter = rng.uniform(-math.pi, math.pi, size=n_h) * ap_k * 0.5
                ph_k = harm_phases[1:n_h + 1] + jitter
                y_harm = np.sum((amp_k * hp_k * scale)[:, None] *
                                np.cos(2.0 * math.pi * (f_k[:, None] / sr) * t_idx[None, :] + ph_k[:, None]),
                                axis=0) * win
                harm_phases[1:n_h + 1] = np.mod(harm_phases[1:n_h + 1] + 2.0 * math.pi * f_k * hop / sr,
                                                2.0 * math.pi)
        else:
            harm_phases[:] = rng.uniform(0.0, 2.0 * math.pi, size=max_harm)

        y_out[s0:s0 + seg_len] += y_harm + y_noise

    y = y_out[:F * hop] * output_gain
    if normalize and np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y)) * 0.85
    else:
        y = np.clip(y / 32768.0, -1.0, 1.0)
    return y.astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sr: int = 24000):
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Phase-0 Pure-Python/NumPy Burdock TTS Runner")
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("burdock_dir", type=Path)
    ap.add_argument("--text", type=str, default="hello world")
    ap.add_argument("--xsampa", type=str, default=None)
    ap.add_argument("--speaker", type=str, default="hol")
    ap.add_argument("--dur-scale", type=float, default=1.0)
    ap.add_argument("--coarse-mode", choices=("cosine", "gaussian", "triangular"), default="cosine")
    ap.add_argument("--coarse-radius", type=float, default=2.0)
    ap.add_argument("--lstm-order", choices=("ifoc", "ifco", "icfo"), default="ifoc")
    ap.add_argument("--pf-beta", type=float, default=0.221581)
    ap.add_argument("--bap-scale", type=float, default=1.0)
    ap.add_argument("--vuv-thresh", type=float, default=0.0)
    ap.add_argument("--no-mute-silences", action="store_true")
    ap.add_argument("--inspect-frames", action="store_true", help="Print frame table to stderr/log")
    ap.add_argument("--stdout", action="store_true", help="Write raw FLOAT_LE 24kHz mono PCM to stdout")
    ap.add_argument("--out", type=Path, default=Path("phase0_out.wav"))
    args = ap.parse_args()

    log = sys.stderr if args.stdout else sys.stdout

    model = BurdockModel(args.pack_dir, args.burdock_dir)
    words_syls = text_to_word_syllables(args.text, xsampa=args.xsampa)
    phone_names, feed = build_feature_feeds(model, words_syls, speaker=args.speaker, dur_scale=args.dur_scale)
    outs = run_burdock_graph(model, feed, coarse_mode=args.coarse_mode,
                             coarse_radius=args.coarse_radius, lstm_order=args.lstm_order)

    durs = outs[94].ravel()
    phone_frames = outs[95].ravel()
    frames = outs[190][:, 0, :]

    print(f"Utterance phonemes: {phone_names}", file=log)
    print(f"Rounded durations (s): {np.round(durs, 3).tolist()} (total={durs.sum():.3f}s)", file=log)

    if args.inspect_frames:
        inspect_predicted_frames(frames, phone_names, phone_frames, file=log)

    gain = model.speakers.get(args.speaker, 1.0)
    wav = vocode_mcep_bap(
        frames, sr=24000, hop_sec=0.005, alpha=0.46, output_gain=gain,
        pf_beta=args.pf_beta, bap_scale=args.bap_scale, vuv_thresh=args.vuv_thresh,
        mute_silences=not args.no_mute_silences,
    )

    if args.stdout:
        sys.stdout.buffer.write(wav.astype("<f4").tobytes())
        sys.stdout.buffer.flush()
    else:
        write_wav(args.out, wav, sr=24000)
        print(f"Wrote {args.out} ({len(wav)/24000:.2f}s, 24kHz mono PCM)", file=log)


if __name__ == "__main__":
    main()
