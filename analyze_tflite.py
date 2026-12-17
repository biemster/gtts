#!/usr/bin/env python3
"""
analyze_tflite.py - Deep static FlatBuffer inspector, C-portability auditor,
optional runtime tester, Phase-2 weights/graph exporter, and unified C11 mmap
pack compiler (.vpack) for burdock_valerian_model packs.

Usage:
    python3 analyze_tflite.py burdock_valerian_model.tflite --run-test --export-dir ./out_burdock
    python3 analyze_tflite.py en-us-x-multi/burdock_valerian_model.tflite \
        --export-dir ./out_burdock --export-pack ./en-us-x-multi ./en_us.vpack
    python3 analyze_tflite.py nl-nl-x-multi/burdock_valerian_model.tflite \
        --export-dir ./out_nl --export-pack ./nl-nl-x-multi ./nl_nl.vpack
"""

import argparse
import importlib
import inspect
import json
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


def load_tflite_schema():
    for mod_name in (
        "ai_edge_litert.schema_py_generated",
        "tensorflow.lite.python.schema_py_generated",
        "tflite",
    ):
        try:
            return importlib.import_module(mod_name), mod_name
        except ImportError:
            continue
    sys.exit(
        "No TFLite FlatBuffer schema found. Install one of:\n"
        "  pip install ai-edge-litert flatbuffers numpy\n"
        "  pip install tensorflow flatbuffers numpy\n"
        "  pip install tflite flatbuffers numpy"
    )


def resolve_sym(schema_mod, name: str):
    obj = getattr(schema_mod, name, None)
    if obj is None:
        try:
            obj = importlib.import_module(f"{schema_mod.__name__}.{name}")
        except ImportError:
            return None
    if hasattr(obj, name):
        return getattr(obj, name)
    return obj


def enum_map(enum_cls) -> dict[int, str]:
    if enum_cls is None:
        return {}
    return {v: k for k, v in vars(enum_cls).items() if isinstance(v, int)}


def get_root_model(model_cls, buf: bytes):
    if hasattr(model_cls, "GetRootAsModel"):
        return model_cls.GetRootAsModel(buf, 0)
    return model_cls.GetRootAs(buf, 0)


def read_buffer_bytes(buf_obj) -> bytes:
    if buf_obj is None:
        return b""
    n = buf_obj.DataLength()
    if n <= 0:
        return b""
    arr = buf_obj.DataAsNumpy()
    if arr is not None and not isinstance(arr, int) and hasattr(arr, "tobytes"):
        return arr.tobytes()
    return bytes(buf_obj.Data(i) for i in range(n))


def decode_builtin_options(schema_mod, opt_type_id: int, opt_table, opt_enum_names: dict[int, str]):
    if opt_table is None or opt_type_id == 0:
        return {}
    opt_name = opt_enum_names.get(opt_type_id, f"UNKNOWN_OPT_{opt_type_id}")
    if opt_name == "NONE":
        return {}
    opt_cls = resolve_sym(schema_mod, opt_name)
    if opt_cls is None:
        return {"_type": opt_name}
    obj = opt_cls()
    obj.Init(opt_table.Bytes, opt_table.Pos)
    res = {"_type": opt_name}
    for attr in dir(obj):
        if attr.startswith("_") or attr in ("Init", "Pack") or attr.startswith("GetRootAs"):
            continue
        if attr.endswith("Length") or attr.endswith("AsNumpy") or attr.endswith("IsNone"):
            continue
        fn = getattr(obj, attr)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
            if req:
                len_fn = getattr(obj, f"{attr}Length", None)
                if callable(len_fn):
                    res[attr] = [int(fn(i)) if isinstance(fn(i), int) else fn(i) for i in range(len_fn())]
                continue
            val = fn()
            if isinstance(val, (bytes, bytearray)):
                val = val.decode("utf-8", errors="replace")
            elif not isinstance(val, (int, float, bool, str, list, type(None))):
                val = type(val).__name__
            res[attr] = val
        except Exception:
            pass
    return res


DTYPE_BYTES = {
    "FLOAT32": 4, "FLOAT16": 2, "INT32": 4, "UINT8": 1, "INT64": 8,
    "BOOL": 1, "INT16": 2, "COMPLEX64": 8, "INT8": 1, "FLOAT64": 8,
    "COMPLEX128": 16, "UINT64": 8, "UINT32": 4, "UINT16": 2, "INT4": 0.5,
}


def inspect_tflite(model_path: Path, export_dir: Path | None = None, dump_ops: int = 80):
    schema_mod, schema_name = load_tflite_schema()
    ModelCls = resolve_sym(schema_mod, "Model")
    BuiltinOperatorCls = resolve_sym(schema_mod, "BuiltinOperator")
    TensorTypeCls = resolve_sym(schema_mod, "TensorType")
    BuiltinOptionsCls = resolve_sym(schema_mod, "BuiltinOptions")

    op_names = enum_map(BuiltinOperatorCls)
    dtype_names = enum_map(TensorTypeCls)
    opt_names = enum_map(BuiltinOptionsCls)

    raw = model_path.read_bytes()
    model = get_root_model(ModelCls, raw)

    desc = model.Description().decode("utf-8", errors="replace") if model.Description() else ""
    print(f"=== TFLite Static Analysis: {model_path} ({len(raw):,} bytes) ===")
    print(f"Schema module: {schema_name} | Model Version: {model.Version()} | Description: {desc!r}")

    meta_len = model.MetadataLength() if hasattr(model, "MetadataLength") else 0
    if meta_len:
        print(f"\n[Metadata] ({meta_len} entries)")
        for i in range(meta_len):
            m = model.Metadata(i)
            mname = m.Name().decode("utf-8", errors="replace") if m.Name() else f"meta_{i}"
            mbuf = read_buffer_bytes(model.Buffers(m.Buffer()))
            preview = mbuf[:80].decode("utf-8", errors="replace") if all(32 <= b < 127 or b in (9, 10, 13) for b in mbuf[:80]) else mbuf[:24].hex()
            print(f"  - {mname}: {len(mbuf)} bytes | preview={preview!r}")

    opcodes, custom_ops = [], []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        bcode = oc.BuiltinCode() if hasattr(oc, "BuiltinCode") else 0
        dcode = oc.DeprecatedBuiltinCode() if hasattr(oc, "DeprecatedBuiltinCode") else 0
        code = max(bcode, dcode)
        oname = op_names.get(code, f"OP_{code}")
        ccode = oc.CustomCode().decode("utf-8", errors="replace") if oc.CustomCode() else ""
        ver = oc.Version() if hasattr(oc, "Version") else 1
        label = f"CUSTOM:{ccode}" if (oname == "CUSTOM" or ccode) else oname
        if oname == "CUSTOM" or ccode:
            custom_ops.append(ccode or "CUSTOM")
        opcodes.append({"index": i, "name": label, "builtin_code": code, "custom_code": ccode, "version": ver})

    print(f"\n[OperatorCodes] ({len(opcodes)} distinct opcodes)")
    for oc in opcodes:
        print(f"  [{oc['index']:2d}] {oc['name']} (v{oc['version']})")

    sig_defs = []
    if hasattr(model, "SignatureDefsLength") and model.SignatureDefsLength() > 0:
        print(f"\n[SignatureDefs] ({model.SignatureDefsLength()} signatures)")
        for i in range(model.SignatureDefsLength()):
            sd = model.SignatureDefs(i)
            key = sd.SignatureKey().decode("utf-8", errors="replace") if sd.SignatureKey() else f"sig_{i}"
            sg_idx = sd.SubgraphIndex()
            ins = [(sd.Inputs(j).Name().decode("utf-8", errors="replace"), sd.Inputs(j).TensorIndex()) for j in range(sd.InputsLength())]
            outs = [(sd.Outputs(j).Name().decode("utf-8", errors="replace"), sd.Outputs(j).TensorIndex()) for j in range(sd.OutputsLength())]
            sig_defs.append({"signature_key": key, "subgraph_index": sg_idx, "inputs": ins, "outputs": outs})
            print(f"  - {key!r} (subgraph {sg_idx}):")
            print(f"      inputs : {ins}")
            print(f"      outputs: {outs}")

    weights_buf = bytearray()
    exported_buffers = {}
    op_hist, dtypes_used = Counter(), Counter()
    dynamic_tensors, variable_tensors, subgraphs_json = [], [], []
    total_const_bytes = 0

    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        sg_name = sg.Name().decode("utf-8", errors="replace") if sg.Name() else f"subgraph_{sg_idx}"
        sg_inputs = [sg.Inputs(i) for i in range(sg.InputsLength())]
        sg_outputs = [sg.Outputs(i) for i in range(sg.OutputsLength())]

        tensors_info = []
        activation_bytes_sum = 0
        for t_idx in range(sg.TensorsLength()):
            t = sg.Tensors(t_idx)
            tname = t.Name().decode("utf-8", errors="replace") if t.Name() else f"tensor_{t_idx}"
            dtype = dtype_names.get(t.Type(), f"TYPE_{t.Type()}")
            dtypes_used[dtype] += 1
            shape = [int(t.Shape(k)) for k in range(t.ShapeLength())]
            shape_sig = (
                [int(t.ShapeSignature(k)) for k in range(t.ShapeSignatureLength())]
                if hasattr(t, "ShapeSignatureLength") and t.ShapeSignatureLength() > 0
                else shape
            )
            is_var = bool(t.IsVariable()) if hasattr(t, "IsVariable") else False
            if is_var:
                variable_tensors.append((sg_idx, t_idx, tname))
            if any(d < 0 for d in shape_sig):
                dynamic_tensors.append((sg_idx, t_idx, tname, shape_sig))

            buf_idx = int(t.Buffer())
            buf_bytes = read_buffer_bytes(model.Buffers(buf_idx)) if buf_idx < model.BuffersLength() else b""
            is_const = len(buf_bytes) > 0
            if is_const:
                total_const_bytes += len(buf_bytes)
            else:
                elems = 1
                for d in shape:
                    elems *= max(1, d)
                activation_bytes_sum += int(elems * DTYPE_BYTES.get(dtype, 4))

            q = t.Quantization()
            quant = None
            if q is not None and (q.ScaleLength() > 0 or q.ZeroPointLength() > 0):
                scales = [float(q.Scale(k)) for k in range(q.ScaleLength())]
                zps = [int(q.ZeroPoint(k)) for k in range(q.ZeroPointLength())]
                qdim = int(q.QuantizedDimension()) if hasattr(q, "QuantizedDimension") else 0
                quant = {"scales": scales, "zero_points": zps, "quantized_dimension": qdim}

            t_rec = {
                "index": t_idx, "name": tname, "dtype": dtype, "shape": shape,
                "shape_signature": shape_sig, "is_variable": is_var,
                "buffer_index": buf_idx, "const_bytes": len(buf_bytes), "quantization": quant,
            }

            if is_const:
                if buf_idx not in exported_buffers:
                    pad = (-len(weights_buf)) & 63
                    if pad:
                        weights_buf.extend(b"\x00" * pad)
                    off = len(weights_buf)
                    weights_buf.extend(buf_bytes)
                    exported_buffers[buf_idx] = (off, len(buf_bytes))
                off, blen = exported_buffers[buf_idx]
                t_rec["weights_bin_offset"] = off
                t_rec["weights_bin_size"] = blen

            tensors_info.append(t_rec)

        print(f"\n=== Subgraph {sg_idx}: {sg_name!r} | tensors={len(tensors_info)}, ops={sg.OperatorsLength()} ===")
        print(f"  Inputs ({len(sg_inputs)}):")
        for tid in sg_inputs:
            ti = tensors_info[tid]
            print(f"    [{tid:3d}] {ti['name']} | {ti['dtype']} shape={ti['shape']} sig={ti['shape_signature']} quant={_fmt_quant(ti['quantization'])}")
        print(f"  Outputs ({len(sg_outputs)}):")
        for tid in sg_outputs:
            ti = tensors_info[tid]
            print(f"    [{tid:3d}] {ti['name']} | {ti['dtype']} shape={ti['shape']} sig={ti['shape_signature']} quant={_fmt_quant(ti['quantization'])}")
        print(f"  Naive activation sum (unplanned upper bound): {activation_bytes_sum:,} bytes")

        ops_info = []
        print(f"  Operators (showing first {dump_ops}):")
        for op_idx in range(sg.OperatorsLength()):
            op = sg.Operators(op_idx)
            oc = opcodes[op.OpcodeIndex()]
            op_hist[oc["name"]] += 1
            in_ids = [int(op.Inputs(k)) for k in range(op.InputsLength())]
            out_ids = [int(op.Outputs(k)) for k in range(op.OutputsLength())]
            bopts = decode_builtin_options(schema_mod, op.BuiltinOptionsType(), op.BuiltinOptions(), opt_names)
            c_opt_len = op.CustomOptionsLength() if hasattr(op, "CustomOptionsLength") else 0
            ops_info.append({
                "index": op_idx, "op": oc["name"], "inputs": in_ids, "outputs": out_ids,
                "builtin_options": bopts, "custom_options_bytes": c_opt_len,
            })
            if op_idx < dump_ops:
                in_shapes = [tensors_info[i]["shape"] if i >= 0 else None for i in in_ids]
                out_shapes = [tensors_info[o]["shape"] if o >= 0 else None for o in out_ids]
                print(f"    #{op_idx:3d} {oc['name']:28s} in={in_ids}{in_shapes} -> out={out_ids}{out_shapes} opts={bopts}")

        subgraphs_json.append({
            "index": sg_idx, "name": sg_name, "inputs": sg_inputs, "outputs": sg_outputs,
            "tensors": tensors_info, "operators": ops_info,
        })

    control_flow = [op for op in op_hist if op in ("WHILE", "IF", "CALL_ONCE")]
    var_ops = [op for op in op_hist if "VARIABLE" in op or op == "VAR_HANDLE"]
    print("\n=== Phase 2 Pure-C Engine Audit ===")
    print(f"  Total constant weights: {total_const_bytes:,} bytes ({total_const_bytes / (1024*1024):.2f} MiB)")
    print(f"  Tensor dtypes used   : {dict(dtypes_used)}")
    print(f"  Unique op histogram  : {dict(op_hist.most_common())}")
    print(f"  CUSTOM / Flex ops    : {custom_ops if custom_ops else 'None (GREAT for Phase 2!)'}")
    print(f"  Control-flow ops     : {control_flow if control_flow else 'None'}")
    print(f"  Resource/State ops   : {var_ops if var_ops else 'None'} | Variable tensors: {len(variable_tensors)}")
    print(f"  Dynamic shape tensors: {len(dynamic_tensors)} {dynamic_tensors[:6]}")

    graph_doc = {
        "model_file": str(model_path), "version": int(model.Version()), "description": desc,
        "signature_defs": sig_defs, "operator_codes": opcodes, "subgraphs": subgraphs_json,
        "c_audit": {
            "total_const_bytes": total_const_bytes, "weights_bin_bytes": len(weights_buf),
            "op_histogram": dict(op_hist), "custom_ops": custom_ops,
            "control_flow_ops": control_flow, "variable_ops": var_ops,
            "has_dynamic_shapes": bool(dynamic_tensors),
        },
    }

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "weights.bin").write_bytes(weights_buf)
        (export_dir / "graph.json").write_text(json.dumps(graph_doc, indent=2), encoding="utf-8")
        print(f"\nExported Phase-2 artifacts to {export_dir}/ (graph.json + weights.bin [{len(weights_buf):,} bytes])")

    return graph_doc, bytes(weights_buf)


def _fmt_quant(q):
    if not q:
        return "none"
    s, z = q["scales"], q["zero_points"]
    return f"scale={s[:2] if len(s) > 2 else s}(n={len(s)}), zp={z[:2] if len(z) > 2 else z}(n={len(z)}), axis={q['quantized_dimension']}"


# ---------------------------------------------------------------------------
# Unified C11 mmap Pack Compiler (VPACK01)
# ---------------------------------------------------------------------------
def _rv(b: bytes, p: int):
    v = s = 0
    while p < len(b):
        x = b[p]; p += 1
        v |= (x & 0x7F) << s
        if not (x & 0x80):
            return v, p
        s += 7
    raise ValueError("Truncated varint")


def _pb(b: bytes):
    p, out = 0, []
    while p < len(b):
        t, p = _rv(b, p)
        fn, wt = t >> 3, t & 7
        if wt == 0: v, p = _rv(b, p)
        elif wt == 1: v = b[p:p + 8]; p += 8
        elif wt == 2: n, p = _rv(b, p); v = b[p:p + n]; p += n
        elif wt == 5: v = b[p:p + 4]; p += 4
        else: raise ValueError(f"Unsupported wire type {wt}")
        out.append((fn, wt, v))
    return out


def _pb_strings(b: bytes) -> list[str]:
    out = []
    try:
        for _fn, wt, val in _pb(b):
            if wt == 2:
                try:
                    s = val.decode("utf-8")
                    if s and all(32 <= ord(c) < 127 or c in "\n\t" for c in s):
                        out.append(s)
                except UnicodeDecodeError:
                    pass
                if len(val) >= 2:
                    out.extend(_pb_strings(val))
    except Exception:
        pass
    return out


def _fb_slots(buf: memoryview, tbl: int):
    voff = tbl - struct.unpack_from("<i", buf, tbl)[0]
    vsz, _ = struct.unpack_from("<HH", buf, voff)
    return struct.unpack_from(f"<{(vsz - 4) // 2}H", buf, voff + 4)


def _fb_uoff(buf: memoryview, tbl: int, slot: int) -> int | None:
    if slot == 0:
        return None
    pos = tbl + slot
    return pos + struct.unpack_from("<I", buf, pos)[0]


def _fb_str(buf: memoryview, str_off: int) -> str:
    n, = struct.unpack_from("<I", buf, str_off)
    return bytes(buf[str_off + 4:str_off + 4 + n]).decode("utf-8", errors="replace")


_OP_CODES = {
    "ADD": 0, "SUB": 1, "MUL": 2, "FULLY_CONNECTED": 3, "GATHER": 4,
    "CONCATENATION": 5, "TILE": 6, "SUM": 7, "SHAPE": 8, "SPLIT_V": 9,
    "CUSTOM:UNROLL_BROADCAST_IDX": 10, "CUSTOM:COARSE_CODING": 11,
    "CUSTOM:FUSED_SEQ_LSTM": 12, "UNIDIRECTIONAL_SEQUENCE_RNN": 13,
    "CUSTOM:MODIFY_AND_ROUND_DURATIONS": 14, "CUSTOM:DURATIONS_TO_IDX": 15,
    "SPLIT": 16, "RESHAPE": 17, "RANGE": 18, "CUSTOM:CUBIC_INTERPOLATE": 19,
}
_DT_CODES = {"FLOAT32": 0, "INT32": 1, "INT8": 2, "INT64": 3}


def _compile_vpack_graph(graph_doc: dict) -> bytes:
    sg = graph_doc["subgraphs"][0]
    ts, ops = sg["tensors"], sg["operators"]
    ins, outs = sg["inputs"], sg["outputs"]
    io_pool = []
    op_recs = bytearray()
    for op in ops:
        code = _OP_CODES.get(op["op"])
        if code is None:
            raise ValueError(f"Unsupported op for VPACK01: {op['op']}")
        in_start = len(io_pool)
        io_pool.extend(op["inputs"])
        out_start = len(io_pool)
        io_pool.extend(op["outputs"])
        bopts = op["builtin_options"]
        axis = int(bopts.get("Axis", 0))
        act = int(bopts.get("FusedActivationFunction", 0))
        kd = 1 if bopts.get("KeepDims", False) else 0
        aq = 1 if bopts.get("AsymmetricQuantizeInputs", False) else 0
        if op["op"] == "RESHAPE" and "NewShape" in bopts:
            ns = [int(x) for x in bopts["NewShape"]]
            kd = len(ns)
            aq = 1
            io_pool.extend(ns)
        op_recs.extend(struct.pack("<IHHiiBB2xII", code, len(op["inputs"]), len(op["outputs"]), axis, act, kd, aq, in_start, out_start))

    t_recs = bytearray()
    for t in ts:
        dt = _DT_CODES.get(t["dtype"], 0)
        shp = list(t["shape"])[:4]
        ndim = len(shp)
        shp4 = shp + [0] * (4 - ndim)
        is_var = 1 if t.get("is_variable") else 0
        q = t.get("quantization")
        has_q = 1 if q else 0
        qscale = float(q["scales"][0]) if q else 0.0
        woff = int(t.get("weights_bin_offset", 0))
        wsz = int(t.get("weights_bin_size", 0))
        t_recs.extend(struct.pack("<iBBBB4iQQf4x", dt, ndim, is_var, has_q, 0, *shp4, woff, wsz, qscale))

    hdr = struct.pack("<4I", len(ts), len(ops), len(ins), len(outs))
    in_b = struct.pack(f"<{len(ins)}i", *ins)
    out_b = struct.pack(f"<{len(outs)}i", *outs)
    pad_io = b"\x00" * ((-(len(in_b) + len(out_b))) & 7)
    pool_b = struct.pack(f"<{len(io_pool)}i", *io_pool)
    return hdr + in_b + out_b + pad_io + t_recs + op_recs + pool_b


def _discover_pipeline_resources(pack_dir: Path) -> tuple[dict[str, Path], float, int]:
    res: dict[str, Path] = {}
    trim_start, mute_sil = 0.015, 1
    p_cands = [p for p in sorted(pack_dir.glob("*.pipeline.pb")) if "backend" not in p.name]
    if (pack_dir / "pipeline.pb").exists():
        p_cands.append(pack_dir / "pipeline.pb")

    for pp in p_cands:
        for fn, wt, val in _pb(pp.read_bytes()):
            if fn == 1 and wt == 2:
                d = {k: v.decode("utf-8", "replace") for k, t, v in _pb(val) if t == 2 and k in (1, 2)}
                sp = next((v for k, t, v in _pb(val) if k == 3 and t == 2), b"")
                if d.get(2) == "SilenceModificationStream" and sp:
                    for _ek, et, ev in _pb(sp):
                        if et == 2:
                            for mk, mt, mv in _pb(ev):
                                if mk == 1 and mt == 2:
                                    op_id = next((rv for rk, rt, rv in _pb(mv) if rk == 1 and rt == 0), 0)
                                    dur = next((struct.unpack("<f", rv)[0] for rk, rt, rv in _pb(mv) if rk == 2 and rt == 5), trim_start)
                                    if op_id == 1:
                                        trim_start = dur
            elif fn == 3 and wt == 2:
                rn = next((v.decode("utf-8", "replace") for k, t, v in _pb(val) if k == 1 and t == 2), "")
                rp = next((v for k, t, v in _pb(val) if k == 3 and t == 2), b"")
                if not rp or not rn:
                    continue
                for s in _pb_strings(rp):
                    cand = pack_dir / s
                    if cand.is_file() and rn not in res:
                        res[rn] = cand
                if rn == "audio_manipulation_params":
                    for _ek, et, ev in _pb(rp):
                        if et == 2:
                            for ak, at, av in _pb(ev):
                                if ak == 5 and at == 0:
                                    mute_sil = 1 if av else 0
    return res, trim_start, mute_sil


def _resolve_chive_tmap(pack_dir: Path, graph_doc: dict) -> list[int]:
    sg = graph_doc["subgraphs"][0]
    bn = {t["name"]: t["index"] for t in sg["tensors"]}
    ins, outs = sg["inputs"], sg["outputs"]
    names = {}

    cp = pack_dir / "chive_model_fused.pb"
    if cp.exists():
        for fn, wt, val in _pb(cp.read_bytes()):
            if wt != 2:
                continue
            if fn == 12:
                for sf, swt, sv in _pb(val):
                    if sf == 1 and swt == 2:
                        nm = next((v.decode("utf-8", "replace") for k, t, v in _pb(sv) if k == 1 and t == 2), "")
                        if nm:
                            names["acoustic_out"] = nm
            elif fn == 13:
                for sf, swt, sv in _pb(val):
                    if sf == 2 and swt == 2:
                        nm = next((v.decode("utf-8", "replace") for k, t, v in _pb(sv) if k == 1 and t == 2), "")
                        if nm:
                            names["dur_sec_out"] = nm
            elif fn == 14:
                items = [sv for sf, swt, sv in _pb(val) if swt == 2]
                keys = [("w_start", "w_end"), ("s_start", "s_end"), ("p_start", "p_end")]
                for idx, sv in enumerate(items[:3]):
                    sub = {k: next((v.decode("utf-8", "replace") for sk, st, v in _pb(vbytes) if sk == 1 and st == 2), "")
                           for k, t, vbytes in _pb(sv) if t == 2 and k in (1, 2)}
                    if 1 in sub: names[keys[idx][0]] = sub[1]
                    if 2 in sub: names[keys[idx][1]] = sub[2]
            elif fn == 19:
                fmap = {2: "sentence", 3: "word", 4: "syllable", 5: "phoneme"}
                for sf, swt, sv in _pb(val):
                    if sf in fmap and swt == 2:
                        nm = next((v.decode("utf-8", "replace") for k, t, v in _pb(sv) if k == 1 and t == 2), "")
                        if nm:
                            names[fmap[sf]] = nm
            elif fn == 21:
                for sf, swt, sv in _pb(val):
                    if sf == 1 and swt == 2:
                        nm = next((v.decode("utf-8", "replace") for k, t, v in _pb(sv) if k == 1 and t == 2), "")
                        if nm:
                            names["style"] = nm
            elif fn == 22:
                for sf, swt, sv in _pb(val):
                    if swt == 2 and sf in (1, 2):
                        nm = next((v.decode("utf-8", "replace") for k, t, v in _pb(sv) if k == 1 and t == 2), "")
                        if nm:
                            names["dur_ovr" if sf == 1 else "dur_scl"] = nm

    dur_frames_tid = next(
        (op["outputs"][1] for op in sg["operators"]
         if op["op"] == "CUSTOM:MODIFY_AND_ROUND_DURATIONS" and len(op["outputs"]) > 1),
        95,
    )
    def g(k, fb):
        nm = names.get(k)
        return bn[nm] if (nm and nm in bn) else fb

    return [
        g("w_start", ins[0]), g("w_end", ins[1]),
        g("s_start", ins[2]), g("s_end", ins[3]),
        g("p_start", ins[4]), g("p_end", ins[5]),
        g("sentence", ins[6]), g("word", ins[7]), g("style", ins[8]),
        g("syllable", ins[9]), g("phoneme", ins[10]),
        g("dur_ovr", ins[11]), g("dur_scl", ins[12]),
        g("acoustic_out", outs[-1]),
        g("dur_sec_out", outs[0] if len(outs) > 1 else 94),
        dur_frames_tid,
    ]


def _detect_pack_lang(pack_dir: Path, res: dict[str, Path]) -> str:
    hp = res.get("lexicon") or next(iter(sorted(pack_dir.glob("*.hlex.bin"))), None)
    if hp and hp.exists():
        mv = memoryview(hp.read_bytes())
        if len(mv) >= 16 and bytes(mv[4:8]) == b"TTS0":
            root, = struct.unpack_from("<I", mv, 0)
            rs = _fb_slots(mv, root)
            if rs and rs[0]:
                lang = _fb_str(mv, _fb_uoff(mv, root, rs[0])).strip().lower()
                if lang:
                    return lang[:3]
    return pack_dir.name.split("-", 1)[0][:3].lower()


def _compile_vpack_meta(pack_dir: Path, graph_doc: dict) -> bytes:
    """Pre-compiles all pack config .pb/.textproto metadata into flat C-friendly binary tables."""
    sr, hop_sec, pf_beta, max_v, uv_db, drc_type = 24000, 0.005, 0.221581, 7000.0, -6.0, 2
    def_spk, speakers = "hol", []
    resources, trim_start, mute_sil = _discover_pipeline_resources(pack_dir)
    lang = _detect_pack_lang(pack_dir, resources)

    bpt = pack_dir / "backend_pipeline.textproto"
    if bpt.exists():
        txt = bpt.read_text(encoding="utf-8", errors="replace")
        if md := re.search(r"speaker\s+([A-Za-z0-9_-]+);\s*sample rate\s+(\d+)", txt):
            def_spk, sr = md.group(1), int(md.group(2))
        for sm in re.finditer(r"speakers\s*\{(.*?)\}", txt, re.S):
            blk = sm.group(1)
            sn, gn, og = re.search(r'speaker:\s*"([^"]+)"', blk), re.search(r'gender:\s*"([^"]+)"', blk), re.search(r"output_gain:\s*([0-9.eE+-]+)", blk)
            if sn:
                speakers.append((sn.group(1), 1 if (gn and gn.group(1) == "male") else 0, float(og.group(1)) if og else 1.0))

    fc_p = resources.get("acoustic_frame_config") or (pack_dir / "burdock_frame_config.pb")
    if fc_p.exists():
        for fn, wt, val in _pb(fc_p.read_bytes()):
            if fn == 1 and wt == 5: hop_sec, = struct.unpack("<f", val)
            elif fn == 2 and wt == 0: sr = int(val)

    ec_p = resources.get("engine_config") or next(iter(sorted(pack_dir.glob("engine_config_*.pb"))), None)
    if ec_p and ec_p.exists():
        for fn, wt, val in _pb(ec_p.read_bytes()):
            if fn == 5 and wt == 2:
                for sf, swt, sv in _pb(val):
                    if sf == 1 and swt == 2:
                        for vk, vt, vv in _pb(sv):
                            if vk == 1 and vt == 5: max_v, = struct.unpack("<f", vv)
                            elif vk == 5 and vt == 5: uv_db, = struct.unpack("<f", vv)
                            elif vk == 11 and vt == 5: pf_beta, = struct.unpack("<f", vv)
                            elif vk == 13 and vt == 0: drc_type = int(vv)

    tmap = _resolve_chive_tmap(pack_dir, graph_doc)
    def_spk_idx = next((i for i, s in enumerate(speakers) if s[0] == def_spk), 0)

    # Feature layout from burdock_model.params.pb
    f1, f2 = [], defaultdict(list)
    for fn, wt, val in _pb((pack_dir / "burdock_model.params.pb").read_bytes()):
        if fn == 1 and wt == 2:
            f1.append({k: v for k, _, v in _pb(val)})
        elif fn == 2 and wt == 2:
            fk, ent = None, {}
            for k, st, sv in _pb(val):
                if k == 1 and st == 2: fk = tuple((sk, sv2) for sk, _, sv2 in _pb(sv))
                elif st == 2: ent[k] = sv.decode("utf-8", "replace")
                elif st == 0: ent[k] = sv
            f2[fk].append(ent.get(3, ent.get(4)))

    str_pool = bytearray()
    def add_str(s: str) -> int:
        off = len(str_pool)
        str_pool.extend(s.encode("utf-8") + b"\x00")
        return off

    feat_slots = bytearray()
    fam_dims = {}
    for fam in (1, 3, 4, 5):
        col = 0
        f1b = defaultdict(list)
        for d in f1:
            if d.get(12) == fam and d.get(9, 0) == 0: f1b[d[13]].append(d.get(3, 0))
        for fid in sorted(f1b):
            for ctx in sorted(f1b[fid]):
                feat_slots.extend(struct.pack("<BBHH2xIi", fam, 0, fid, ctx, col, 0))
                col += 1
        f2c = defaultdict(list)
        for fk, vals in f2.items():
            kd = dict(fk)
            if kd.get(12) == fam: f2c[kd[13]].append((kd.get(3, kd.get(2, 0)), vals))
        for fid in sorted(f2c):
            for ctx, vals in sorted(f2c[fid], key=lambda x: x[0]):
                voff = add_str("\x01".join(str(x) for x in vals))
                feat_slots.extend(struct.pack("<BBHH2xII", fam, 1, fid, ctx, col, voff))
                col += len(vals)
        f1s = defaultdict(list)
        for d in f1:
            if d.get(12) == fam and d.get(9, 0) == 1: f1s[d[13]].append(d.get(3, 0))
        for fid in sorted(f1s):
            for ctx in sorted(f1s[fid]):
                feat_slots.extend(struct.pack("<BBHH2xIi", fam, 2, fid, ctx, col, 0))
                col += 1
        fam_dims[fam] = col

    # Phonology bitmasks & phoneme attributes
    ph_path = resources.get("phonology") or next(iter(sorted(pack_dir.glob("*_phonology.pb"))), pack_dir / "en_us_phonology.pb")
    phonemes, def_vow = {}, "eI"
    onsets, codas, ex_on, ex_co = [], [], [], []
    st_to_nuc, st_ranges_raw = defaultdict(set), []
    def_prim, prim_st, sec_st, red_st = 1, 101, 102, 100
    for fn, wt, val in _pb(ph_path.read_bytes()):
        if fn == 3 and wt == 2:
            d = {k: (v.decode("utf-8", "replace") if swt == 2 else v) for k, swt, v in _pb(val)}
            if 1 in d: phonemes[d[1]] = d
        elif fn == 6 and wt == 2: def_vow = val.decode("utf-8", "replace")
        elif fn in (7, 8, 9, 10) and wt == 2:
            sl = [sv.decode("utf-8", "replace").split() for _, _, sv in _pb(val)]
            (onsets if fn == 7 else codas if fn == 8 else ex_on if fn == 9 else ex_co).append(sl)
        elif fn == 18 and wt == 2:
            sid, ns = None, ""
            for k, _, sv in _pb(val):
                if k == 1: sid = sv
                elif k == 2: ns = sv.decode("utf-8", "replace")
            if sid is not None: st_to_nuc[sid].update(ns.split())
        elif fn == 22 and wt == 2:
            st_l, en_l = [], []
            for k, _, sv in _pb(val):
                if k == 1: st_l.append(sv.decode("utf-8", "replace"))
                elif k == 2: en_l.append(sv.decode("utf-8", "replace"))
            st_ranges_raw.append((st_l, en_l))
        elif fn == 29: def_prim = val
        elif fn == 31: prim_st = val
        elif fn == 35: sec_st = val

    ph_order = ["sil"] + sorted(k for k in phonemes if k != "sil")
    if len(ph_order) > 64:
        raise ValueError(f"Phoneme count {len(ph_order)} exceeds 64-bit VPACK01 bitmasks")
    ph_id_map = {s: i for i, s in enumerate(ph_order)}
    ph_recs = bytearray()
    for s in ph_order:
        d = phonemes.get(s, {})
        sb = s.encode("utf-8")[:7] + b"\x00" * (8 - min(7, len(s.encode("utf-8"))))
        flags = (
            (1 if d.get(10, 0) else 0)
            | ((1 if d.get(8, d.get(10, 0)) else 0) << 1)
            | ((1 if d.get(11, 0) else 0) << 2)
            | ((1 if d.get(7, 0) else 0) << 3)
            | ((1 if d.get(9, 0) else 0) << 4)
        )
        vals = [int(d.get(k, 0)) for k in (2, 4, 6, 5, 3)]
        ph_recs.extend(struct.pack("<8s6B", sb, flags, *vals))

    def mk_mask(names) -> int:
        m = 0
        for nm in names:
            if nm in ph_id_map:
                m |= (1 << ph_id_map[nm])
        return m

    vow_mask = mk_mask([p for p, d in phonemes.items() if d.get(10, 0)])
    nuc_mask = mk_mask(set().union(*st_to_nuc.values()) if st_to_nuc else [p for p, d in phonemes.items() if d.get(10, 0)])
    red_mask = mk_mask(st_to_nuc.get(red_st, {"@", "@`"}))
    unred_mask = mk_mask(st_to_nuc.get(prim_st, set()) | st_to_nuc.get(sec_st, set()))

    cl_recs = bytearray()
    def pack_clusters(kind: int, clist):
        for cl in clist:
            if len(cl) > 4:
                continue
            masks = [mk_mask(slot) for slot in cl] + [0] * (4 - len(cl))
            cl_recs.extend(struct.pack("<BB6x4Q", kind, len(cl), *masks))

    pack_clusters(0, onsets); pack_clusters(1, ex_on)
    pack_clusters(2, codas); pack_clusters(3, ex_co)

    sr_recs = bytearray()
    for grp_idx, (_st_l, en_l) in enumerate(reversed(st_ranges_raw)):
        for suf in en_l:
            sr_recs.extend(struct.pack("<II", grp_idx, add_str(suf)))

    spk_recs = bytearray()
    for sname, gen, ogain in speakers:
        sb = sname.encode("utf-8")[:15] + b"\x00" * (16 - min(15, len(sname.encode("utf-8"))))
        spk_recs.extend(struct.pack("<16sB3xf", sb, gen, ogain))

    # Build naturally 8B-aligned C meta header (208 bytes) + sections
    n_slots = len(feat_slots) // 16
    n_ph = len(ph_order)
    n_cl = len(cl_recs) // 40
    n_sr = len(sr_recs) // 8
    n_spk = len(speakers)
    off = 208
    spk_off = off; off += len(spk_recs)
    fsl_off = off; off += len(feat_slots)
    phr_off = off; off += len(ph_recs)
    pad_cl = (-off) & 7
    off += pad_cl
    clr_off = off; off += len(cl_recs)
    srr_off = off; off += len(sr_recs)
    str_off = off; off += len(str_pool)

    lang_b = lang.encode("ascii", "ignore")[:3].ljust(4, b"\x00")
    meta_hdr = struct.pack(
        "<4QI5f4i16i4i12I4B4s",
        vow_mask, nuc_mask, red_mask, unred_mask,
        sr, hop_sec, trim_start, pf_beta, max_v, uv_db,
        fam_dims[1], fam_dims[3], fam_dims[4], fam_dims[5],
        *tmap,
        def_prim, prim_st, sec_st, red_st,
        n_spk, spk_off, n_slots, fsl_off, n_ph, phr_off,
        n_cl, clr_off, n_sr, srr_off, len(str_pool), str_off,
        drc_type, mute_sil, def_spk_idx, ph_id_map.get(def_vow, 0),
        lang_b,
    )
    assert len(meta_hdr) == 208
    return meta_hdr + spk_recs + feat_slots + ph_recs + (b"\x00" * pad_cl) + cl_recs + sr_recs + str_pool


def export_vpack(pack_dir: Path, out_vpack: Path, graph_doc: dict, weights_bytes: bytes):
    res, _, _ = _discover_pipeline_resources(pack_dir)
    blobs: list[tuple[str, bytes]] = [
        ("weights", weights_bytes),
        ("graph", _compile_vpack_graph(graph_doc)),
        ("meta", _compile_vpack_meta(pack_dir, graph_doc)),
    ]
    asset_specs = [
        ("hlex", "lexicon", "*.hlex.bin"),
        ("hcm", "homograph_classifier_model_resource", "homographs_model_*.bin"),
        ("vsm", "variant_selection_model_data_resource", "variant_selection_model_*.bin"),
        ("sbm", "sentence_boundary_model_resource", "sb_model.bin"),
        ("g2p", "learned_fst_g2p_mapper", "g2p_*.fst"),
        ("affixes_far", "affix_word_splitter_grm", "affixes_*.far"),
        ("affixes_pb", "affix_word_splitter", "affixes_params_*.pb"),
        ("mapping_far", "homograph_mapping_grammar", "mapping_grammar_*.far"),
        ("roman_far", "classify_roman_numerals_grm_fst", "roman_numeral*.far"),
        ("roman_ctx", "roman_numeral_context_words", "roman_numeral_contexts.pb"),
        ("verbalize_far", "verbalize_grm_fst", "verbalize*.far"),
        ("pronounce_far", "compound_pronounce_grm_fst", "*_pronounce.far"),
        ("disambig_pb", "disambiguation_rules", "disambiguation_rules_*.pb"),
        ("rewrite_early_pb", "rewrite_early_algo", "regexp_rewrite_early.pb"),
        ("rewrite_pb", "rewrite_algo", "regexp_rewrite*.pb"),
        ("punct_pb", None, "punctuation.pb"),
        ("var_ovr_pb", "variant_overrides", "variant_overrides_*.pb"),
        ("tn_params_pb", "textnorm_params", "textnorm_params_*.pb"),
        ("morph", "analyze_morphology_saft_portable_algo", "*_morphology"),
        ("lettuce_fb", "lettuce_model_resource", "lettuce_model.fb"),
    ]
    for key, res_name, glob_pat in asset_specs:
        fp = res.get(res_name) if res_name else None
        if fp is None or not fp.is_file():
            cands = sorted(pack_dir.glob(glob_pat))
            fp = next((c for c in cands if c.is_file() and (key != "rewrite_pb" or "early" not in c.name)), None)
        if fp is not None and fp.is_file():
            blobs.append((key, fp.read_bytes()))

    hdr_size = 64
    toc_size = len(blobs) * 48
    cursor = (hdr_size + toc_size + 63) & ~63
    toc_buf = bytearray()
    payload = bytearray(cursor - (hdr_size + toc_size))
    for name, data in blobs:
        pad = (-cursor) & 63
        if pad:
            payload.extend(b"\x00" * pad)
            cursor += pad
        nb = name.encode("utf-8")[:31]
        toc_buf.extend(struct.pack("<32sQQ", nb + b"\x00" * (32 - len(nb)), cursor, len(data)))
        payload.extend(data)
        cursor += len(data)

    pad_end = (-cursor) & 63
    if pad_end:
        payload.extend(b"\x00" * pad_end)
        cursor += pad_end

    meta_entry = next((i for i, (n, _) in enumerate(blobs) if n == "meta"), 0)
    _, meta_off, meta_sz = struct.unpack_from("<32sQQ", toc_buf, meta_entry * 48)
    hdr = struct.pack("<8sIIQQQQ16x", b"VPACK01\x00", 1, len(blobs), cursor, hdr_size, meta_off, meta_sz)
    out_vpack.parent.mkdir(parents=True, exist_ok=True)
    out_vpack.write_bytes(hdr + toc_buf + payload)
    print(f"\nExported unified mmap pack: {out_vpack} ({cursor:,} bytes, {len(blobs)} 64B-aligned blobs)")


def run_runtime_test(model_path: Path, resize_specs: list[str]):
    Interpreter, backend_name = None, None
    for mod_path, cls_name in (
        ("ai_edge_litert.interpreter", "Interpreter"),
        ("tensorflow.lite", "Interpreter"),
        ("tflite_runtime.interpreter", "Interpreter"),
    ):
        try:
            Interpreter = getattr(importlib.import_module(mod_path), cls_name)
            backend_name = mod_path
            break
        except (ImportError, AttributeError):
            continue
    if Interpreter is None:
        print("\n[Runtime Test] Skipped: no TFLite interpreter package installed.")
        return
    if np is None:
        print("\n[Runtime Test] Skipped: numpy is required for dummy tensor test.")
        return

    print(f"\n=== TFLite Runtime Smoke Test ({backend_name}) ===")
    try:
        interp = Interpreter(model_path=str(model_path))
        for spec in resize_specs:
            idx_str, dims_str = spec.split(":", 1)
            interp.resize_tensor_input(int(idx_str), [int(x) for x in dims_str.split(",")])
        interp.allocate_tensors()
    except Exception as e:
        print(f"  [FAILED during load/allocate]: {type(e).__name__}: {e}")
        return

    for d in interp.get_input_details():
        interp.set_tensor(d["index"], np.zeros(d["shape"], dtype=d["dtype"]))
        print(f"  Fed zero input [{d['index']}] {d['name']}: shape={d['shape']} dtype={d['dtype']}")

    t0 = time.perf_counter()
    interp.invoke()
    print(f"  Invoke OK in {(time.perf_counter() - t0) * 1000.0:.2f} ms")
    for d in interp.get_output_details():
        out = interp.get_tensor(d["index"])
        print(f"  Output [{d['index']}] {d['name']}: shape={out.shape} dtype={out.dtype} min={out.min():.5g} max={out.max():.5g}")


def main():
    ap = argparse.ArgumentParser(description="Analyze a .tflite model and export Phase-2 C artifacts / VPACK01 mmap bundle.")
    ap.add_argument("model", type=Path, help="Path to .tflite model")
    ap.add_argument("--dump-ops", type=int, default=100, help="Max operators per subgraph to print")
    ap.add_argument("--export-dir", type=Path, default=None, help="Export graph.json and 64B-aligned weights.bin")
    ap.add_argument("--export-pack", nargs=2, metavar=("PACK_DIR", "OUT_VPACK"), default=None,
                    help="Compile pack dir + model into single 64B-aligned mmap .vpack")
    ap.add_argument("--run-test", action="store_true", help="Run TFLite Interpreter smoke test")
    ap.add_argument("--resize", action="append", default=[], help="Resize input tensor, e.g. --resize 0:1,80,100")
    args = ap.parse_args()

    graph_doc, weights_bytes = inspect_tflite(args.model, export_dir=args.export_dir, dump_ops=args.dump_ops)
    if args.export_pack is not None:
        export_vpack(Path(args.export_pack[0]), Path(args.export_pack[1]), graph_doc, weights_bytes)
    if args.run_test:
        run_runtime_test(args.model, args.resize)


if __name__ == "__main__":
    main()
