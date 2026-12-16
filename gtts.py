#!/usr/bin/env python3
r"""
gtts.py - Phase 0 Pure-Python/NumPy Reference Pipeline for burdock_valerian_model.

Includes native pure-Python decoding for:
  - en_us.hlex.bin (Hamlex MARISA + Elias-Fano + ShrunkArray + WordLabels/homographs)
  - homographs_model_en_us_embedded.bin (HCM0 MaxEnt disambiguation)
  - variant_selection_model_en_us_embedded.bin + variant_overrides_en_us.pb (VSM0)
  - g2p_m3_syls0_stress0_en-US.fst (SplitCompactor<Float16> OOV G2P + Phonotactic DFA)
  - MaxOnsetSyllabifier & DefaultStresser (en_us_phonology.pb)
  - burdock_valerian_model.tflite (84-op NumPy acoustic/prosody engine)
  - Vocaine-aligned 24 kHz MCEP/BAP/F0/VUV DSP vocoder

Usage:
    ./gtts.py en-us-x-multi out_burdock --text "good morning this is a test of the speech engine" --inspect-frames --out test_hlex.wav
    ./gtts.py en-us-x-multi out_burdock --text "the quick brown fox jumps over a lazy dog" --stdout | aplay -r24000 -fFLOAT_LE -c1
"""

import argparse
import bisect
import heapq
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import wave
from collections import defaultdict
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# Protobuf Wire & Hash Helpers
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes | memoryview, pos: int):
    val, shift = 0, 0
    while pos < len(buf):
        b = buf[pos]; pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint")


def parse_pb(buf: bytes | memoryview):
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


def safe_str(b: bytes | memoryview) -> str:
    try:
        return bytes(b).decode("utf-8")
    except UnicodeDecodeError:
        return bytes(b).hex()


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _rotr32(x: int, r: int) -> int:
    return ((x >> r) | (x << (32 - r))) & 0xFFFFFFFF


def xxh32(data: bytes, seed: int = 0) -> int:
    P1, P2, P3, P4, P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1
    n = len(data)
    p = 0
    if n >= 16:
        v1 = (seed + P1 + P2) & 0xFFFFFFFF
        v2 = (seed + P2) & 0xFFFFFFFF
        v3 = seed & 0xFFFFFFFF
        v4 = (seed - P1) & 0xFFFFFFFF
        limit = n - 16
        while p <= limit:
            l1, l2, l3, l4 = struct.unpack_from("<IIII", data, p)
            v1 = (_rotl32((v1 + l1 * P2) & 0xFFFFFFFF, 13) * P1) & 0xFFFFFFFF
            v2 = (_rotl32((v2 + l2 * P2) & 0xFFFFFFFF, 13) * P1) & 0xFFFFFFFF
            v3 = (_rotl32((v3 + l3 * P2) & 0xFFFFFFFF, 13) * P1) & 0xFFFFFFFF
            v4 = (_rotl32((v4 + l4 * P2) & 0xFFFFFFFF, 13) * P1) & 0xFFFFFFFF
            p += 16
        h32 = (_rotl32(v1, 1) + _rotl32(v2, 7) + _rotl32(v3, 12) + _rotl32(v4, 18)) & 0xFFFFFFFF
    else:
        h32 = (seed + P5) & 0xFFFFFFFF
    h32 = (h32 + n) & 0xFFFFFFFF
    while p + 4 <= n:
        lane, = struct.unpack_from("<I", data, p)
        h32 = (_rotl32((h32 + lane * P3) & 0xFFFFFFFF, 17) * P4) & 0xFFFFFFFF
        p += 4
    while p < n:
        h32 = (_rotl32((h32 + data[p] * P5) & 0xFFFFFFFF, 11) * P1) & 0xFFFFFFFF
        p += 1
    h32 ^= h32 >> 15
    h32 = (h32 * P2) & 0xFFFFFFFF
    h32 ^= h32 >> 13
    h32 = (h32 * P3) & 0xFFFFFFFF
    h32 ^= h32 >> 16
    return h32


def farmhash32(data: bytes) -> int:
    """Exact port of farmhash::farmhashmk::Hash32 (@0x6f2ff0)."""
    C1, C2 = 0xCC9E2D51, 0x1B873593

    def fmix(h: int) -> int:
        h = (h ^ (h >> 16)) & 0xFFFFFFFF
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h = (h ^ (h >> 13)) & 0xFFFFFFFF
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        return (h ^ (h >> 16)) & 0xFFFFFFFF

    def mur(a: int, h: int) -> int:
        a = (_rotl32((a * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        h = _rotl32(h ^ a, 13)
        return (h * 5 + 0xE6546B64) & 0xFFFFFFFF

    def fetch32(off: int) -> int:
        return struct.unpack_from("<I", data, off)[0]

    n = len(data)
    if n <= 4:
        b, c = 0, 9
        for byte in data:
            v = byte if byte < 128 else byte - 256
            b = (b * C1 + (v & 0xFFFFFFFF)) & 0xFFFFFFFF
            c ^= b
        return fmix(mur(b, mur(n, c)))
    if n <= 12:
        a = n
        b = (a * 5) & 0xFFFFFFFF
        c, d = 9, b
        a = (a + fetch32(0)) & 0xFFFFFFFF
        b = (b + fetch32(n - 4)) & 0xFFFFFFFF
        c = (c + fetch32((n >> 1) & 4)) & 0xFFFFFFFF
        return fmix(mur(c, mur(b, mur(a, d))))
    if n <= 24:
        mid = n >> 1
        a = fetch32(mid - 4)
        d = fetch32(mid)
        c = fetch32(n - 8)
        f = fetch32(n - 4)
        esi = (n + ((d * C1) & 0xFFFFFFFF)) & 0xFFFFFFFF
        eax = (_rotl32(a, 20) + f) & 0xFFFFFFFF
        r9d = (_rotl32((c * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        esi = (_rotl32(esi ^ r9d, 13) * 5 + eax + 0xE6546B64) & 0xFFFFFFFF
        eax = (_rotl32(eax, 29) + c) & 0xFFFFFFFF
        r9d = (_rotl32((fetch32(0) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        esi = (_rotl32(esi ^ r9d, 13) * 5 + eax + 0xE6546B64) & 0xFFFFFFFF
        eax = _rotl32((eax + f) & 0xFFFFFFFF, 20)
        edx = (_rotl32((fetch32(4) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        edx = (_rotl32(esi ^ edx, 13) * 5) & 0xFFFFFFFF
        eax = (eax + d + edx + 0xE6546B64) & 0xFFFFFFFF
        return fmix(eax)

    g0 = (n * C1) & 0xFFFFFFFF
    a0 = (_rotl32((fetch32(n - 4) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
    a1 = (_rotl32((fetch32(n - 8) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
    a2 = (_rotl32((fetch32(n - 16) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
    a3 = (_rotl32((fetch32(n - 12) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
    a4 = (_rotl32((fetch32(n - 20) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
    h = (_rotl32(n ^ a0, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    h = (_rotl32(h ^ a2, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    g = (_rotl32(g0 ^ a1, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    g = (_rotl32(g ^ a3, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    f = (_rotl32((g0 + a4) & 0xFFFFFFFF, 13) + 0x71) & 0xFFFFFFFF

    p = 0
    for _ in range((n - 1) // 20):
        b0 = fetch32(p)
        b1 = fetch32(p + 4)
        b2 = fetch32(p + 8)
        b3 = fetch32(p + 12)
        b4 = fetch32(p + 16)
        h = (h + b0) & 0xFFFFFFFF
        g = (g + b1) & 0xFFFFFFFF
        f = (f + b2) & 0xFFFFFFFF
        t3 = (_rotl32((b3 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        h = (_rotl32(h ^ t3, 13) * 5) & 0xFFFFFFFF
        t2 = (_rotl32((b2 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        t2 = (_rotl32(g ^ t2, 13) * 5) & 0xFFFFFFFF
        h = (h + b4 + 0xE6546B64) & 0xFFFFFFFF
        g = (b0 + t2 + 0xE6546B64) & 0xFFFFFFFF
        r10 = (b0 + t2) & 0xFFFFFFFF
        r11 = (b4 * C1 + b1) & 0xFFFFFFFF
        t4 = (_rotl32((r11 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        f = (_rotl32(f ^ t4, 13) * 5) & 0xFFFFFFFF
        t_ax = (b3 + r10 + 0xE6546B64) & 0xFFFFFFFF
        f = (f + t_ax + 0xE6546B64) & 0xFFFFFFFF
        g = (g + f) & 0xFFFFFFFF
        p += 20

    g = _rotl32(g, 21)
    eax = _rotl32((g * C1) & 0xFFFFFFFF, 15)
    f = _rotl32((_rotl32(f, 21) * C1) & 0xFFFFFFFF, 15)
    eax = ((eax * C1) + h) & 0xFFFFFFFF
    eax = (_rotl32(eax, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    eax = (_rotl32(eax, 15) + f) & 0xFFFFFFFF
    eax = (_rotl32((eax * C1) & 0xFFFFFFFF, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    return (_rotl32(eax, 15) * C1) & 0xFFFFFFFF


_XXH3_SECRET = bytes([
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
])


def xxh3_64_u32(data: bytes) -> int:
    """XXH3_64bits truncated to low 32 bits (for short keys <=16 bytes)."""
    M64 = 0xFFFFFFFFFFFFFFFF
    PRIME32_1 = 0x9E3779B1
    PRIME64_2 = 0xC2B2AE3D27D4EB4F
    PRIME64_3 = 0x165667B19E3779F9
    PRIME_MX1 = 0x165667919E3779F9
    PRIME_MX2 = 0x9FB21C651E98DF25

    def mul128_fold64(a: int, b: int) -> int:
        p = a * b
        return (p ^ (p >> 64)) & M64

    def av64(h: int) -> int:
        h ^= h >> 37
        h = (h * PRIME_MX1) & M64
        return (h ^ (h >> 32)) & M64

    def rrmxmx(h64: int, length: int) -> int:
        h64 ^= (((h64 << 49) | (h64 >> 15)) ^ ((h64 << 24) | (h64 >> 40))) & M64
        h64 = (h64 * PRIME_MX2) & M64
        h64 ^= ((h64 >> 35) + length) & M64
        h64 = (h64 * PRIME_MX2) & M64
        return (h64 ^ (h64 >> 28)) & M64

    n = len(data)
    if n == 0:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SECRET, 56)
        h = (k0 ^ k1) & M64
        h ^= h >> 33
        h = (h * PRIME64_2) & M64
        h ^= h >> 29
        h = (h * PRIME64_3) & M64
        return (h ^ (h >> 32)) & 0xFFFFFFFF
    if n <= 3:
        c1, c2, c3 = data[0], data[n >> 1], data[-1]
        combined = c1 | (c2 << 8) | (c3 << 16) | (n << 24)
        k0, k1 = struct.unpack_from("<II", _XXH3_SECRET, 0)
        bitflip = ((k0 ^ k1) & 0xFFFFFFFF)
        keyed = combined ^ bitflip
        h = keyed & M64
        h ^= h >> 33
        h = (h * PRIME64_2) & M64
        h ^= h >> 29
        h = (h * PRIME64_3) & M64
        return (h ^ (h >> 32)) & 0xFFFFFFFF
    if n <= 8:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SECRET, 8)
        i1, = struct.unpack_from("<I", data, 0)
        i2, = struct.unpack_from("<I", data, n - 4)
        bf = k0 ^ k1
        combined = i2 + (i1 << 32)
        keyed = (combined ^ bf) & M64
        keyed ^= ((keyed << 51) & M64) | (keyed >> 13)
        acc = (keyed * PRIME32_1) & M64
        acc = (acc + (n << 1)) & M64
        return rrmxmx(acc, n) & 0xFFFFFFFF
    if n <= 16:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SECRET, 24)
        k2, k3 = struct.unpack_from("<QQ", _XXH3_SECRET, 40)
        i_lo, = struct.unpack_from("<Q", data, 0)
        i_hi, = struct.unpack_from("<Q", data, n - 8)
        lo = (i_lo ^ (k0 ^ k1)) & M64
        hi = (i_hi ^ (k2 ^ k3)) & M64
        sw_lo = int.from_bytes(lo.to_bytes(8, "little"), "big")
        acc = (n + sw_lo + hi + mul128_fold64(lo, hi)) & M64
        return av64(acc) & 0xFFFFFFFF
    raise NotImplementedError("XXH3_64bits >16 bytes not yet implemented")


# ---------------------------------------------------------------------------
# BitVec, MARISA-Trie (TEXT_TAIL + BINARY_TAIL), Elias-Fano, ShrunkArray
# ---------------------------------------------------------------------------
class BitVec:
    def __init__(self, units, size: int, num_1s: int | None = None):
        self.units = units
        self.size = size
        self.pref1 = [0]
        acc = 0
        for u in units:
            acc += u.bit_count()
            self.pref1.append(acc)
        self.num_1s = acc if num_1s is None else num_1s

    def bit(self, i: int) -> int:
        return (self.units[i >> 6] >> (i & 63)) & 1

    def rank1(self, i: int) -> int:
        w, rem = i >> 6, i & 63
        res = self.pref1[w]
        if rem:
            res += (self.units[w] & ((1 << rem) - 1)).bit_count()
        return res

    def select1(self, k: int) -> int:
        w = bisect.bisect_right(self.pref1, k) - 1
        rem, u = k - self.pref1[w], self.units[w]
        for bp in range(64):
            if (u >> bp) & 1:
                if rem == 0:
                    return (w << 6) + bp
                rem -= 1
        raise IndexError(k)

    def select0(self, k: int) -> int:
        lo, hi = 0, len(self.pref1) - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if (mid << 6) - self.pref1[mid] <= k:
                lo = mid
            else:
                hi = mid
        rem = k - ((lo << 6) - self.pref1[lo])
        u = (~self.units[lo]) & 0xFFFFFFFFFFFFFFFF
        for bp in range(64):
            if (u >> bp) & 1:
                if rem == 0:
                    return (lo << 6) + bp
                rem -= 1
        raise IndexError(k)


class MarisaLevel:
    def __init__(self, buf: memoryview, off: int, has_header: bool = True):
        p = off + (16 if has_header else 0)
        if has_header and bytes(buf[off:off + 16]) != b"We love Marisa.\x00":
            raise ValueError("Invalid MARISA header")

        def read_vec(fmt_sz: int, fmt_ch: str | None = None):
            nonlocal p
            nb = struct.unpack_from("<Q", buf, p)[0]
            p += 8
            start = p
            p += nb + ((-nb) & 7)
            if fmt_ch:
                return struct.unpack_from(f"<{nb // fmt_sz}{fmt_ch}", buf, start)
            return buf[start:start + nb]

        def read_bv():
            nonlocal p
            units = read_vec(8, "Q")
            sz, n1 = struct.unpack_from("<II", buf, p)
            p += 8
            read_vec(12)  # RankIndex (12B)
            read_vec(4)   # select0
            read_vec(4)   # select1
            return BitVec(units, sz, n1)

        self.louds = read_bv()
        self.term = read_bv()
        self.link = read_bv()
        self.bases = read_vec(1)
        fv_units = read_vec(8, "Q")
        val_sz, mask, _ = struct.unpack_from("<IIQ", buf, p)
        p += 16
        self.fv_units, self.fv_vsz, self.fv_mask = fv_units, val_sz, mask
        self.tail_buf = read_vec(1)
        self.tail_end = read_bv()
        self.next_trie = None
        if self.link.num_1s != 0 and len(self.tail_buf) == 0:
            self.next_trie = MarisaLevel(buf, p, has_header=False)
            p = self.next_trie._end
        read_vec(12)  # Cache (12B)
        self.num_l1, self.cfg = struct.unpack_from("<II", buf, p)
        p += 8
        self._end = p

    def get_extra(self, link_idx: int) -> int:
        bp = link_idx * self.fv_vsz
        w, s = bp >> 6, bp & 63
        v = self.fv_units[w] >> s
        if s + self.fv_vsz > 64:
            v |= self.fv_units[w + 1] << (64 - s)
        return v & self.fv_mask

    def restore_from_node(self, node_id: int, out_bytes: bytearray, reverse_here: bool = True):
        while node_id != 0:
            if self.link.bit(node_id):
                lid = self.bases[node_id] | (self.get_extra(self.link.rank1(node_id)) << 8)
                if self.next_trie is not None:
                    sub = bytearray()
                    self.next_trie.restore_from_node(lid, sub, reverse_here=False)
                    out_bytes.extend(reversed(sub) if reverse_here else sub)
                else:
                    q, sub, tlen = lid, bytearray(), len(self.tail_buf)
                    while q < tlen:
                        b = self.tail_buf[q]
                        if self.tail_end.size == 0:
                            if b == 0:
                                break
                            sub.append(b)
                        else:
                            sub.append(b)
                            if self.tail_end.bit(q):
                                break
                        q += 1
                    out_bytes.extend(reversed(sub) if reverse_here else sub)
            else:
                out_bytes.append(self.bases[node_id])
            pos = self.louds.select1(node_id)
            node_id = (pos - node_id) - 1

    def key(self, key_id: int) -> bytes:
        nid = self.term.select1(key_id)
        rev = bytearray()
        self.restore_from_node(nid, rev, reverse_here=True)
        return bytes(reversed(rev))

    def _match_node(self, node_id: int, qbytes: bytes, qpos: int) -> tuple[bool, int]:
        if self.link.bit(node_id):
            lid = self.bases[node_id] | (self.get_extra(self.link.rank1(node_id)) << 8)
            if self.next_trie is not None:
                cur = lid
                while cur != 0:
                    ok, qpos = self.next_trie._match_node(cur, qbytes, qpos)
                    if not ok:
                        return False, qpos
                    pos = self.next_trie.louds.select1(cur)
                    cur = (pos - cur) - 1
                return True, qpos
            q, tlen = lid, len(self.tail_buf)
            while q < tlen:
                b = self.tail_buf[q]
                if self.tail_end.size == 0:
                    if b == 0:
                        break
                    if qpos >= len(qbytes) or qbytes[qpos] != b:
                        return False, qpos
                    qpos += 1
                else:
                    if qpos >= len(qbytes) or qbytes[qpos] != b:
                        return False, qpos
                    qpos += 1
                    if self.tail_end.bit(q):
                        break
                q += 1
            return True, qpos
        if qpos >= len(qbytes) or qbytes[qpos] != self.bases[node_id]:
            return False, qpos
        return True, qpos + 1

    def lookup(self, qbytes: bytes) -> int:
        nid, qp = 0, 0
        qlen = len(qbytes)
        while qp < qlen:
            cpos = self.louds.select0(nid) + 1
            found = False
            while cpos < self.louds.size and self.louds.bit(cpos):
                cid = cpos - nid - 1
                if not self.link.bit(cid):
                    if self.bases[cid] == qbytes[qp]:
                        nid, qp, found = cid, qp + 1, True
                        break
                else:
                    ok, nqp = self._match_node(cid, qbytes, qp)
                    if ok:
                        nid, qp, found = cid, nqp, True
                        break
                cpos += 1
            if not found:
                return -1
        return self.term.rank1(nid) if self.term.bit(nid) else -1


class EliasFanoDecoder:
    """Exact decoder matching elias_fano::Decoder (ver 1..3, low_bits >= 0)."""
    def __init__(self, buf: bytes | memoryview):
        p = 0
        self.ver, p = _read_varint(buf, p)
        self.flags, p = _read_varint(buf, p)
        self.size, p = _read_varint(buf, p)
        self.universe, p = _read_varint(buf, p)
        self.low_bits, p = _read_varint(buf, p)
        self.low_mask = (1 << self.low_bits) - 1

        hi_universe = self.universe >> self.low_bits
        n_high_bits = self.size + hi_universe + 1
        high_bytes = (n_high_bits + 7) // 8
        low_bytes = (self.size * self.low_bits + 7) // 8

        if self.ver == 1:
            hdr_len = (p + 3) & ~3
            s1_sz = ((self.size + 255) // 256) * 20 if (self.flags & 1) else 0
            s0_sz = ((hi_universe + 256) // 256) * 20 if (self.flags & 2) else 0
            high_off = hdr_len + s1_sz + s0_sz
            low_off = high_off + high_bytes
        else:
            high_off = p
            low_off = p + high_bytes

        hb = bytes(buf[high_off:high_off + high_bytes])
        pad = (-len(hb)) & 7
        if pad:
            hb += b"\x00" * pad
        units = struct.unpack_from(f"<{len(hb) // 8}Q", hb, 0)
        self.high_bv = BitVec(units, n_high_bits, self.size)
        self.low_data = bytes(buf[low_off:low_off + low_bytes]) + b"\x00" * 8

    def _low_at(self, idx: int) -> int:
        if self.low_bits == 0:
            return 0
        bp = idx * self.low_bits
        w = int.from_bytes(self.low_data[bp >> 3:(bp >> 3) + 8], "little")
        return (w >> (bp & 7)) & self.low_mask

    def get(self, idx: int) -> int:
        hi = self.high_bv.select1(idx) - idx
        return (hi << self.low_bits) | self._low_at(idx)

    def lower_bound(self, target: int) -> int:
        if target > self.universe:
            return self.size
        hi = target >> self.low_bits
        lo = target & self.low_mask
        start = 0 if hi == 0 else (self.high_bv.select0(hi - 1) - (hi - 1))
        end = self.high_bv.select0(hi) - hi
        if self.low_bits == 0:
            return start
        l, r = start, end
        while l < r:
            m = (l + r) >> 1
            if self._low_at(m) < lo:
                l = m + 1
            else:
                r = m
        return l


class ShrunkArrayReader:
    """Exact decoder matching ShrunkArray::Reader::Bind/Get/SharedGet (@0x1261270)."""
    def __init__(self, data_bytes: bytes | memoryview, hdr: tuple[int, int]):
        h0, h1 = hdr
        raw = bytes(data_bytes)
        pad = (-len(raw)) & 7
        if pad:
            raw += b"\x00" * pad
        self.words = struct.unpack_from(f"<{len(raw) // 8}Q", raw, 0) if raw else ()
        self.w = [h1 & 0x7F, (h1 >> 14) & 0x7F, (h1 >> 28) & 0x7F, h0 & 0x7F]
        sw3 = (h1 >> 42) & 0x7F
        self.sw = [(h1 >> 7) & 0x7F, (h1 >> 21) & 0x7F, (h1 >> 35) & 0x7F, sw3]
        sub_w1 = ((h1 >> 49) & 0x3F) + 1
        sub_w2 = ((h1 >> 55) & 0x3F) + 1
        sub_w3 = ((h0 >> 7) & 0x3F) + 1
        self.sw3_parts = (sw3, sub_w1, sub_w2, sub_w3)
        c0 = sw3
        c1 = c0 + (sub_w1 - 1) + 1
        c2 = c1 + (sub_w2 - 1) + 1
        c3 = c2 + (sub_w3 - 1) + 1
        self.sub3_cum = (c0, c1, c2, c3)
        self.sub3_total = c3
        self.is_shared = bool((h1 >> 63) & 1)
        off0 = h0 >> 13
        off1 = off0 - (self.sw[0] << self.w[0])
        off2 = off1 - (self.sw[1] << self.w[1])
        off3 = off2 - (self.sw[2] << self.w[2])
        self.off = (off0, off1, off2, off3)

    def _read_bits(self, bit_pos: int, width: int) -> int:
        if width <= 0:
            return 0
        w0 = bit_pos >> 6
        rem = bit_pos & 63
        val = self.words[w0] >> rem
        w1 = (bit_pos + width - 1) >> 6
        if w1 != w0:
            val |= self.words[w1] << (64 - rem)
        return val & ((1 << width) - 1)

    def get(self, idx: int) -> int:
        if not self.is_shared:
            val = self._read_bits(self.off[3] + idx * self.w[3], self.w[3])
            if self.sw[3] != 0:
                sub_tag = val & 3
                entry_idx = val >> 2
                sub_off = self.off[3] - (entry_idx * self.sub3_total + self.sub3_cum[sub_tag])
                return self._read_bits(sub_off, self.sw3_parts[sub_tag])
            return val

        blk = idx >> 7
        in_blk = idx & 0x7F
        bptr = (self.off[0] >> 6) + blk * 5
        half64 = in_blk >> 6
        half32 = (in_blk >> 5) & 1
        in32 = in_blk & 31
        tag_word = self.words[bptr + (in_blk >> 5) + half64]
        tag = (tag_word >> (in32 * 2)) & 3
        summary = self.words[bptr + 2]
        base_bit = (summary >> 13) + ((summary & 0x1FFF) if half64 else 0)
        if half32 == 0:
            s = 0
            for j in range(in32, 32):
                s += self.w[(tag_word >> (j * 2)) & 3]
            bit_pos = base_bit - s
        else:
            s = 0
            for j in range(0, in32):
                s += self.w[(tag_word >> (j * 2)) & 3]
            bit_pos = base_bit + s
        val = self._read_bits(bit_pos, self.w[tag])
        if self.sw[tag] != 0:
            if tag == 3:
                sub_tag = val & 3
                entry_idx = val >> 2
                sub_off = self.off[3] - (entry_idx * self.sub3_total + self.sub3_cum[sub_tag])
                return self._read_bits(sub_off, self.sw3_parts[sub_tag])
            d_off = self.off[tag] - (val + 1) * self.sw[tag]
            return self._read_bits(d_off, self.sw[tag])
        return val


# ---------------------------------------------------------------------------
# FlatBuffer Helpers & Hamlex Lexicon (en_us.hlex.bin)
# ---------------------------------------------------------------------------
def _fb_slots(buf: memoryview, tbl: int):
    voff = tbl - struct.unpack_from("<i", buf, tbl)[0]
    vsz, _ = struct.unpack_from("<HH", buf, voff)
    return struct.unpack_from(f"<{(vsz - 4) // 2}H", buf, voff + 4)


def _fb_uoff(buf: memoryview, tbl: int, slot: int) -> int | None:
    if slot == 0:
        return None
    pos = tbl + slot
    return pos + struct.unpack_from("<I", buf, pos)[0]


def _fb_vec(buf: memoryview, vec_off: int) -> memoryview:
    n = struct.unpack_from("<I", buf, vec_off)[0]
    return buf[vec_off + 4:vec_off + 4 + n]


def _fb_u8(buf: memoryview, tbl: int, slots, idx: int, default: int = 0) -> int:
    if idx >= len(slots) or slots[idx] == 0:
        return default
    return buf[tbl + slots[idx]]


def _fb_str(buf: memoryview, str_off: int) -> str:
    n, = struct.unpack_from("<I", buf, str_off)
    return bytes(buf[str_off + 4:str_off + 4 + n]).decode("utf-8", errors="replace")


class HamlexLexicon:
    def __init__(self, path: Path):
        self.raw = path.read_bytes()
        mv = memoryview(self.raw)
        root = struct.unpack_from("<I", mv, 0)[0]
        r_slots = _fb_slots(mv, root)

        # field 2: EntryListMap (Words trie, entries_data, ListOffsets)
        f2_tbl = _fb_uoff(mv, root, r_slots[2])
        f2_slots = _fb_slots(mv, f2_tbl)
        self.words_trie = MarisaLevel(mv, _fb_uoff(mv, f2_tbl, f2_slots[0]) + 4)
        self.entries_data = _fb_vec(mv, _fb_uoff(mv, f2_tbl, f2_slots[1]))
        ef_raw = _fb_vec(mv, _fb_uoff(mv, f2_tbl, f2_slots[2]))
        self.ef_offsets = EliasFanoDecoder(ef_raw)

        # field 3: PronunciationListDecoder (Prons trie, syms58, ShrunkArray)
        f3_tbl = _fb_uoff(mv, root, r_slots[3])
        f3_slots = _fb_slots(mv, f3_tbl)
        self.prons_trie = MarisaLevel(mv, _fb_uoff(mv, f3_tbl, f3_slots[0]) + 4)
        sym_tbl = _fb_uoff(mv, f3_tbl, f3_slots[1])
        sym_slots = _fb_slots(mv, sym_tbl)
        sym_offs_off = _fb_uoff(mv, sym_tbl, sym_slots[0])
        n_sym_offs = struct.unpack_from("<I", mv, sym_offs_off)[0]
        sym_offs = struct.unpack_from(f"<{n_sym_offs}H", mv, sym_offs_off + 4)
        sym_str = bytes(_fb_vec(mv, _fb_uoff(mv, sym_tbl, sym_slots[1])))
        self.syms = [sym_str[sym_offs[i]:sym_offs[i + 1]].decode("utf-8") for i in range(len(sym_offs) - 1)]
        assert len(self.syms) == 58

        sa_tbl = _fb_uoff(mv, f3_tbl, f3_slots[2])
        sa_slots = _fb_slots(mv, sa_tbl)
        sa_hdr = struct.unpack_from("<QQ", mv, sa_tbl + sa_slots[0])
        sa_data = _fb_vec(mv, _fb_uoff(mv, sa_tbl, sa_slots[1]))
        self.word_to_pron = ShrunkArrayReader(sa_data, sa_hdr)

        # field 5: WordLabels trie
        self.labels_trie = MarisaLevel(mv, _fb_uoff(mv, root, r_slots[5]) + 4)
        self.labels = [self.labels_trie.key(i).decode("utf-8") for i in range(self.labels_trie.term.num_1s)]

    def _entry_slice(self, idx: int) -> bytes:
        if idx + 1 >= self.ef_offsets.size:
            return b""
        s = self.ef_offsets.get(idx)
        e = self.ef_offsets.get(idx + 1)
        return bytes(self.entries_data[s:e])

    def _decode_entry_subs(self, idx: int, seen=None) -> list[dict]:
        if seen is None:
            seen = set()
        if idx in seen:
            return []
        seen.add(idx)
        sl = self._entry_slice(idx)
        if not sl:
            return []
        first, p0 = _read_varint(sl, 0)
        if p0 == len(sl):
            return self._decode_entry_subs(first, seen)
        pos, subs = 0, []
        while pos < len(sl):
            mask, pos = _read_varint(sl, pos)
            d = {"mask": mask}
            if mask & 1:
                r0, pos = _read_varint(sl, pos)
                r1, pos = _read_varint(sl, pos)
                d["ref"] = (r0, r1)
            if mask & 4:
                lids = []
                while pos < len(sl):
                    v, pos = _read_varint(sl, pos)
                    lid = v >> 1
                    if lid < len(self.labels):
                        lids.append(self.labels[lid])
                    if v & 1:
                        break
                d["labels"] = lids
            if mask & 8 and pos < len(sl):
                d["syntax"] = sl[pos]; pos += 1
            if mask & 16 and pos < len(sl):
                d["lang"] = sl[pos]; pos += 1
            if mask & 32:
                d["is_phrase"] = True
                subs.append(d)
                break
            subs.append(d)
        return subs

    def _parse_pron_bytes(self, raw_p: bytes) -> list[list[tuple[list[str], int]]]:
        lists_out = []
        for lst_bytes in raw_p.split(b"\x00"):
            variants_out = []
            for var_bytes in lst_bytes.split(b"\x01"):
                syls = []
                for syl_bytes in var_bytes.split(b"\x03"):
                    if not syl_bytes:
                        continue
                    phs, stress = [], 100
                    for x in syl_bytes:
                        idx = x - 3
                        if idx < 0 or idx >= len(self.syms):
                            continue
                        sym = self.syms[idx]
                        if sym == ".":
                            continue
                        if sym.endswith('"'):
                            stress = 101; sym = sym[:-1]
                        elif sym.endswith("%"):
                            if stress != 101:
                                stress = 102
                            sym = sym[:-1]
                        elif sym.endswith("-"):
                            sym = sym[:-1]
                        phs.append(sym)
                    if phs:
                        syls.append((phs, stress))
                if syls:
                    variants_out.append(syls)
            if variants_out:
                lists_out.append(variants_out)
        return lists_out

    def _get_word_lists(self, wid: int, subs: list[dict] | None = None):
        pid = self.word_to_pron.get(wid)
        if pid >= self.prons_trie.term.num_1s:
            if subs:
                for sub in subs:
                    if "ref" in sub:
                        pid = self.word_to_pron.get(sub["ref"][0])
                        if pid < self.prons_trie.term.num_1s:
                            break
            if pid >= self.prons_trie.term.num_1s:
                return None
        return self._parse_pron_bytes(self.prons_trie.key(pid))

    def lookup(self, word: str):
        wid = self.words_trie.lookup(word.encode("utf-8"))
        if wid < 0 and word != word.lower():
            wid = self.words_trie.lookup(word.lower().encode("utf-8"))
        if wid < 0:
            return None
        subs = self._decode_entry_subs(wid)
        lists = self._get_word_lists(wid, subs)
        if not lists:
            return None
        return {"wid": wid, "lists": lists, "subs": subs, "meta": subs[0] if subs else {}}

    def lookup_with_label(self, word: str, canonical_id: str | None = None):
        """Resolve homograph label (e.g. 'house_vrb', 'a_determiner', 'august') via WordLabels."""
        res = self.lookup(word)
        if res is None:
            return None
        if not canonical_id:
            return res["lists"][0], res["subs"][0] if res["subs"] else {}

        # Match HamlexLexicon::GetCanonicalWordIdImpl: try full id with empty label, then split from right on '_'
        candidates = [(canonical_id, "")]
        pos = canonical_id.rfind("_")
        while pos > 0:
            candidates.append((canonical_id[:pos], canonical_id[pos + 1:]))
            pos = canonical_id.rfind("_", 0, pos)

        subs = [s for s in res["subs"] if not s.get("is_phrase")]
        lists = res["lists"]

        for cand_spell, lbl in candidates:
            if cand_spell.lower() != word.lower():
                continue
            for idx, sub in enumerate(subs):
                sub_lbls = sub.get("labels", [])
                matched = (lbl == "" and not sub_lbls) or (lbl != "" and lbl in sub_lbls)
                if matched:
                    if sub.get("mask", 0) & 1 and "ref" in sub:
                        ref_wid, ref_idx = sub["ref"]
                        ref_lists = self._get_word_lists(ref_wid)
                        if ref_lists:
                            return ref_lists[min(ref_idx, len(ref_lists) - 1)], sub
                    if idx < len(lists):
                        return lists[idx], sub
            # Fallback if unlabeled candidate requested when first entry is labeled
            if lbl == "" and lists:
                return lists[0], subs[0] if subs else {}

        return lists[0], subs[0] if subs else {}


# ---------------------------------------------------------------------------
# MaxEntClassifier (ME00 / HCM0 / VSM0) + Homograph & Variant Selection
# ---------------------------------------------------------------------------
class FeatureIndexer:
    """Exact port of speech::tts::FeatureIndexer + mecari::FeatureIndexerData."""
    def __init__(self, mv: memoryview, tbl: int):
        slots = _fb_slots(mv, tbl)
        ef_vec = _fb_vec(mv, _fb_uoff(mv, tbl, slots[0]))
        self.ef = EliasFanoDecoder(ef_vec)
        # encoding_type: 1=float32[], 2=uint8[]+codebook, 3=uint16[]+codebook
        self.encoding_type = _fb_u8(mv, tbl, slots, 1, 1)
        self.hash_type = _fb_u8(mv, tbl, slots, 3, 0)
        wt_tbl = _fb_uoff(mv, tbl, slots[2])
        wt_slots = _fb_slots(mv, wt_tbl)
        w0_vec = _fb_uoff(mv, wt_tbl, wt_slots[0])
        n_w = struct.unpack_from("<I", mv, w0_vec)[0]
        self.weights = np.frombuffer(mv[w0_vec + 4:w0_vec + 4 + n_w * 4], dtype=np.float32)
        self.indices = None
        if self.encoding_type == 2 and len(wt_slots) > 1 and wt_slots[1]:
            i_vec = _fb_uoff(mv, wt_tbl, wt_slots[1])
            n_i = struct.unpack_from("<I", mv, i_vec)[0]
            self.indices = np.frombuffer(mv[i_vec + 4:i_vec + 4 + n_i], dtype=np.uint8)
        elif self.encoding_type == 3 and len(wt_slots) > 1 and wt_slots[1]:
            i_vec = _fb_uoff(mv, wt_tbl, wt_slots[1])
            n_i = struct.unpack_from("<I", mv, i_vec)[0]
            self.indices = np.frombuffer(mv[i_vec + 4:i_vec + 4 + n_i * 2], dtype=np.uint16)

    def _hash_u32(self, key: str) -> int:
        b = key.encode("utf-8")
        if self.hash_type == 1:
            return xxh32(b, 0)
        if self.hash_type == 2:
            return xxh3_64_u32(b)
        return farmhash32(b)

    def id_from_fingerprint(self, fp: int) -> int:
        pos = self.ef.lower_bound(fp)
        if pos < self.ef.size and self.ef.get(pos) == fp:
            return pos
        return -1

    def weight(self, fid: int) -> float:
        if self.indices is None:
            return float(self.weights[fid])
        return float(self.weights[int(self.indices[fid])])

    def dot_keys(self, keys: list[str]) -> float:
        acc = 0.0
        for k in keys:
            fid = self.id_from_fingerprint(self._hash_u32(k))
            if fid >= 0:
                acc += self.weight(fid)
        return acc


class MaxEntClassifier:
    """Exact port of speech::tts::MaxEntClassifier (ME00)."""
    def __init__(self, buf: bytes):
        self.raw = buf
        mv = memoryview(self.raw)
        idx = self.raw.find(b"ME00")
        if idx < 4:
            raise ValueError("Missing ME00 magic")
        me = mv[idx - 4:]
        root, = struct.unpack_from("<I", me, 0)
        slots = _fb_slots(me, root)
        trie_vec = _fb_uoff(me, root, slots[0])
        self.trie = MarisaLevel(me, trie_vec + 4)

        mvec = _fb_uoff(me, root, slots[1])
        cnt, = struct.unpack_from("<I", me, mvec)
        self._me = me
        self._mvec = mvec
        self._cnt = cnt
        self._models: dict[int, tuple[list[str], FeatureIndexer]] = {}

    def _get_model(self, mid: int):
        if mid not in self._models:
            off = self._mvec + 4 + mid * 4 + struct.unpack_from("<I", self._me, self._mvec + 4 + mid * 4)[0]
            slots = _fb_slots(self._me, off)
            cvec = _fb_uoff(self._me, off, slots[0])
            nc, = struct.unpack_from("<I", self._me, cvec)
            classes = [
                _fb_str(self._me, cvec + 4 + j * 4 + struct.unpack_from("<I", self._me, cvec + 4 + j * 4)[0])
                for j in range(nc)
            ]
            fi_off = _fb_uoff(self._me, off, slots[1])
            self._models[mid] = (classes, FeatureIndexer(self._me, fi_off))
        return self._models[mid]

    def has_key(self, key: str) -> bool:
        return self.trie.lookup(key.encode("utf-8")) >= 0

    def classify(self, key: str, features: list[list[tuple[str, str]]]) -> str | None:
        mid = self.trie.lookup(key.encode("utf-8"))
        if mid < 0:
            return None
        classes, fi = self._get_model(mid)
        nc = len(classes)
        if nc == 1:
            return classes[0]
        joined = ["_".join(f"{k}:{v}" for k, v in feat) for feat in features]
        if nc == 2:
            score = fi.dot_keys([""] + joined)
            return classes[0] if score > 0.0 else classes[1]
        best_c, best_s = 0, float("-inf")
        for c in range(nc):
            pref = f"{c}:"
            score = fi.dot_keys([pref] + [pref + j for j in joined])
            if score >= best_s:
                best_s, best_c = score, c
        return classes[best_c]


def _utf8_cap_type(s: str) -> str | None:
    """Matches GetCapitalizationFromUTF8String (@0x12b1230)."""
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return None
    if all(ch.isupper() for ch in letters):
        return "upper"
    if letters[0].isupper() and all(ch.islower() for ch in letters[1:]):
        return "first"
    if any(ch.isupper() for ch in letters):
        return "mixed"
    return None


class HomographClassifier:
    """Exact port of HCM0 (homographs_model_en_us_embedded.bin)."""
    def __init__(self, path: Path):
        raw = path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        r_slots = _fb_slots(mv, root)
        cfg_tbl = _fb_uoff(mv, root, r_slots[0])
        cfg_slots = _fb_slots(mv, cfg_tbl)
        self.default_lang = _fb_str(mv, _fb_uoff(mv, cfg_tbl, cfg_slots[0])) if (len(cfg_slots) > 0 and cfg_slots[0]) else ""
        self.use_context = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 1, 1))
        self.use_focus_cap = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 2, 1))
        self.use_focus_pos = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 3, 0))
        self.use_context_pos = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 4, 0))
        self.use_focus = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 5, 0))
        self.use_detected_lang = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 6, 0))
        self.me = MaxEntClassifier(raw)

    def resolve(self, tok_idx: int, raw_tokens: list[str], lower_tokens: list[str],
                pos_tags: list[str] | None = None) -> str | None:
        w = lower_tokens[tok_idx]
        if not self.me.has_key(w):
            return None

        def tok_at(i: int) -> str:
            return lower_tokens[i] if 0 <= i < len(lower_tokens) else ""

        def pos_at(i: int) -> str:
            return pos_tags[i] if (pos_tags and 0 <= i < len(pos_tags)) else ""

        feats: list[list[tuple[str, str]]] = []
        if self.use_focus:
            feats.append([("W", w)])
        if self.use_context:
            wl1, wl2 = tok_at(tok_idx - 1), tok_at(tok_idx - 2)
            wr1, wr2 = tok_at(tok_idx + 1), tok_at(tok_idx + 2)
            feats.extend([
                [("WL1", wl1)], [("WL2", wl2)], [("WL2", wl2), ("WL1", wl1)],
                [("WR1", wr1)], [("WR2", wr2)], [("WR1", wr1), ("WR2", wr2)],
                [("WL1", wl1), ("WR1", wr1)],
            ])
        if self.use_focus_cap:
            cap = _utf8_cap_type(raw_tokens[tok_idx])
            if cap is not None:
                feats.append([("C", cap)])
        if self.use_focus_pos:
            feats.append([("T", pos_at(tok_idx))])
        if self.use_context_pos:
            tl1, tl2 = pos_at(tok_idx - 1), pos_at(tok_idx - 2)
            tr1, tr2 = pos_at(tok_idx + 1), pos_at(tok_idx + 2)
            feats.extend([
                [("TL1", tl1)], [("TL2", tl2)], [("TL2", tl2), ("TL1", tl1)],
                [("TR1", tr1)], [("TR2", tr2)], [("TR1", tr1), ("TR2", tr2)],
                [("TL1", tl1), ("TR1", tr1)],
            ])
        return self.me.classify(w, feats)


class VariantSelector:
    """Exact port of VSM0 (variant_selection_model_en_us_embedded.bin) + variant_overrides_en_us.pb."""
    def __init__(self, vsm_path: Path, overrides_path: Path | None = None):
        raw = vsm_path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        r_slots = _fb_slots(mv, root)
        cfg_tbl = _fb_uoff(mv, root, r_slots[0])
        cfg_slots = _fb_slots(mv, cfg_tbl)
        self.use_pos_id = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 0, 0))
        self.use_syl_ctx = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 1, 1))
        self.use_syntax = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 2, 1))
        self.use_word_ctx = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 3, 0))
        self.use_s_start = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 4, 0))
        self.use_s_end = bool(_fb_u8(mv, cfg_tbl, cfg_slots, 5, 0))
        self.me = MaxEntClassifier(raw)
        self.overrides: dict[str, list[dict]] = defaultdict(list)
        if overrides_path and overrides_path.exists():
            for fn, wt, val in parse_pb(overrides_path.read_bytes()):
                if fn == 1 and wt == 2:
                    rule = {"next_word": None, "prev_word": None, "variant": 0, "unaccented": False}
                    for sf, swt, sv in parse_pb(val):
                        if sf == 1 and swt == 2:
                            rule["word"] = safe_str(sv)
                        elif sf == 2 and swt == 2:
                            for ef, ewt, ev in parse_pb(sv):
                                if ewt == 2:
                                    for rf, _, rv in parse_pb(ev):
                                        if rf == 1:
                                            vs = safe_str(rv)
                                            if "." in vs:
                                                rule["variant"] = int(vs.rsplit(".", 1)[1])
                        elif sf == 6 and swt == 2:
                            rule["next_word"] = safe_str(sv)
                        elif sf == 7 and swt == 2:
                            rule["prev_word"] = safe_str(sv)
                        elif sf == 18:
                            rule["unaccented"] = bool(sv)
                    if "word" in rule:
                        self.overrides[rule["word"]].append(rule)

    @staticmethod
    def _syl_str(phs: list[str], stress: int) -> str:
        out = []
        for p in phs:
            if stress == 101 and any(c in p for c in "{AEIOUVa"):
                out.append(p + '"')
            elif stress == 102 and any(c in p for c in "{AEIOUVa"):
                out.append(p + "%")
            else:
                out.append(p)
        return " ".join(out)

    def select(self, word_id: str, word_idx: int, all_words: list[tuple[str, list[tuple[list[str], int]]]],
               phonology: dict, syntax_tag: str = "") -> int | None:
        # Check deterministic overrides first (e.g. 'and' before 'or', 'or' after 'and')
        w_bare = word_id.split("_", 1)[0]
        prev_w = all_words[word_idx - 1][0] if word_idx > 0 else ""
        next_w = all_words[word_idx + 1][0] if word_idx + 1 < len(all_words) else ""
        for key in (word_id, w_bare):
            for rule in self.overrides.get(key, ()):
                if rule["next_word"] and rule["next_word"] != next_w:
                    continue
                if rule["prev_word"] and rule["prev_word"] != prev_w:
                    continue
                if rule["next_word"] or rule["prev_word"]:
                    return rule["variant"]

        query = word_id if self.me.has_key(word_id) else (w_bare if self.me.has_key(w_bare) else None)
        if query is None:
            return None

        # Flatten syllables to match VariantSelectionFeatureExtractor(@0xb65370)
        flat_syls = []
        word_first_syl = {}
        for wi, (_, syls) in enumerate(all_words):
            word_first_syl[wi] = len(flat_syls)
            for phs, st in syls:
                flat_syls.append((phs, st, wi))
        si = word_first_syl[word_idx]
        if si <= 0 or si >= len(flat_syls) - 1:
            return None

        syl_l_phs, syl_l_st, _ = flat_syls[si - 1]
        syl_r_phs, syl_r_st, _ = flat_syls[si + 1]
        ph_l = syl_l_phs[-1]
        ph_r = syl_r_phs[0]
        ph_l_vowel = bool(phonology.get(ph_l, {}).get(10, 0))
        ph_r_vowel = bool(phonology.get(ph_r, {}).get(10, 0))

        feats: list[list[tuple[str, str]]] = []
        s_l_str = self._syl_str(syl_l_phs, syl_l_st)
        s_r_str = self._syl_str(syl_r_phs, syl_r_st)
        if self.use_syl_ctx and len(syl_l_phs) >= 3:
            feats.append([("SYLLABLE-L1", s_l_str)])
            feats.append([("SYLLABLE-R1", s_r_str)])
        if self.use_syl_ctx and (len(syl_l_phs) >= 3 or len(syl_r_phs) >= 3):
            feats.append([("SYLLABLE-L1", s_l_str), ("SYLLABLE-R1", s_r_str)])

        if ph_l != "sil":
            feats.append([("PHONEME-L1", ph_l)])
        if ph_r != "sil":
            feats.append([("PHONEME-R1", ph_r)])
        if ph_l != "sil" and ph_r != "sil":
            feats.append([("PHONEME-L1", ph_l), ("PHONEME-R1", ph_r)])
        if ph_l != "sil":
            feats.append([("PHONEME-L1-VOWEL", "yes" if ph_l_vowel else "no")])
        if ph_r != "sil":
            feats.append([("PHONEME-R1-VOWEL", "yes" if ph_r_vowel else "no")])

        if si == 1 and self.use_s_start:
            feats.append([("S-START", "yes")])
        if si >= len(flat_syls) - 2 and self.use_s_end:
            feats.append([("S-END", "yes")])
        if self.use_syntax and syntax_tag:
            feats.append([("SYNTAX-TAG", syntax_tag)])
        if self.use_word_ctx:
            if si != 1:
                feats.append([("WORD-L1", prev_w)])
            if si < len(flat_syls) - 2:
                feats.append([("WORD-R1", next_w)])
            if si != 1 and si < len(flat_syls) - 2:
                feats.append([("WORD-L1", prev_w), ("WORD-R1", next_w)])

        cls = self.me.classify(query, feats)
        if cls and "." in cls:
            return int(cls.rsplit(".", 1)[1])
        return None


# ---------------------------------------------------------------------------
# OpenFST SplitCompactor<Float16> + Phonology + OOV G2P + Syllabifier + Stresser
# ---------------------------------------------------------------------------
class BitmapIndex:
    """Exact port of nlp_fst::BitmapIndex::Rank1 (@0xd6dbc0)."""
    def __init__(self, words: tuple[int, ...], num_bits: int):
        self.words = words
        self.num_bits = num_bits
        self.pref1 = [0]
        acc = 0
        for w in words:
            acc += w.bit_count()
            self.pref1.append(acc)

    def bit(self, i: int) -> int:
        return (self.words[i >> 6] >> (i & 63)) & 1

    def rank1(self, i: int) -> int:
        if i <= 0:
            return 0
        if i >= self.num_bits:
            return self.pref1[-1]
        w, rem = i >> 6, i & 63
        res = self.pref1[w]
        if rem:
            res += (self.words[w] & ((1 << rem) - 1)).bit_count()
        return res


class SplitCompactorFst:
    """Lazy reader for Google split_compactor_standard_flt16_weight_comp_tropical FSTs."""
    def __init__(self, buf: bytes | memoryview, base_offset: int = 0):
        self.mv = memoryview(buf)
        self.base_offset = base_offset
        p = 0
        magic, = struct.unpack_from("<I", self.mv, p); p += 4
        if magic != 0x7EB2FDD6:
            raise ValueError(f"Invalid FST magic: {magic:#x}")

        def rstr() -> str:
            nonlocal p
            n, = struct.unpack_from("<i", self.mv, p); p += 4
            s = bytes(self.mv[p:p + n]).decode("utf-8", errors="replace"); p += n
            return s

        def rsym() -> list[str]:
            nonlocal p
            smagic, = struct.unpack_from("<i", self.mv, p); p += 4
            assert smagic == 0x7EB2FB74
            _name = rstr()
            _avail, sz = struct.unpack_from("<qq", self.mv, p); p += 16
            syms: dict[int, str] = {}
            max_k = -1
            for _ in range(sz):
                s = rstr()
                k, = struct.unpack_from("<q", self.mv, p); p += 8
                syms[k] = s
                if k > max_k:
                    max_k = k
            arr = [""] * (max_k + 1)
            for k, s in syms.items():
                if k >= 0:
                    arr[k] = s
            return arr

        self.fsttype = rstr()
        self.arctype = rstr()
        ver, flags, props, self.start, self.numstates, self.numarcs = struct.unpack_from("<iiQqqq", self.mv, p)
        p += 40
        self.isymbols = rsym() if (flags & 1) else []
        self.osymbols = rsym() if (flags & 2) else []
        self.isym_to_id = {s: i for i, s in enumerate(self.isymbols)}
        self.osym_to_id = {s: i for i, s in enumerate(self.osymbols)}
        align16 = bool(flags & 4)

        def align(a: int = 16):
            nonlocal p
            gp = self.base_offset + p
            p = ((gp + a - 1) & ~(a - 1)) - self.base_offset

        def read_ef() -> EliasFanoDecoder:
            nonlocal p
            m, = struct.unpack_from("<Q", self.mv, p); p += 8
            assert m == 0x16D557F502EE3699
            v = self.mv[p]; p += 1
            assert v == 1
            blen, = struct.unpack_from("<Q", self.mv, p); p += 8
            align(16)
            ef = EliasFanoDecoder(self.mv[p:p + blen])
            p += blen
            return ef

        def read_shrunk(use_align: bool = False) -> ShrunkArrayReader:
            nonlocal p
            peek, = struct.unpack_from("<I", self.mv, p)
            if peek == 0x7EAF929D:
                p += 8  # magic (4B) + version (4B)
                dbytes, = struct.unpack_from("<Q", self.mv, p); p += 8
                hdr = struct.unpack_from("<QQ", self.mv, p); p += 16
                align(16)
            else:
                if use_align:
                    align(16)
                dbytes, = struct.unpack_from("<Q", self.mv, p); p += 8
                if use_align:
                    align(16)
                hdr = struct.unpack_from("<QQ", self.mv, p); p += 16
                align(16)
            reader = ShrunkArrayReader(self.mv[p:p + dbytes], hdr)
            p += dbytes
            return reader

        sc_magic, = struct.unpack_from("<Q", self.mv, p); p += 8
        assert sc_magic == 0x4796B2B78B0D308F
        assert self.mv[p] == 1; p += 1
        self.state_offsets = read_ef()

        arc_magic, = struct.unpack_from("<Q", self.mv, p); p += 8
        assert arc_magic == 0x9E5B8DF1C6648FB9
        assert self.mv[p] == 1; p += 1
        self.ilabel_sr = read_shrunk(align16)
        has_ol = bool(self.mv[p]); p += 1
        self.olabel_sr = read_shrunk(align16) if has_ol else None
        has_w = bool(self.mv[p]); p += 1
        self.weight_sr = read_shrunk(align16) if has_w else None
        has_ns = bool(self.mv[p]); p += 1
        self.ns_opt_sr = read_shrunk(align16) if has_ns else None

        bv_magic, = struct.unpack_from("<Q", self.mv, p); p += 8
        assert bv_magic == 0x4D8F865B47CA9D59
        assert self.mv[p] == 1; p += 1
        bv_nbits, bv_nwords = struct.unpack_from("<QQ", self.mv, p); p += 16
        bv_words = struct.unpack_from(f"<{bv_nwords}Q", self.mv, p); p += bv_nwords * 8
        self.arc_bitmap = BitmapIndex(bv_words, bv_nbits)

        self.nextstate_sr = read_shrunk(align16)

        fw_magic, = struct.unpack_from("<Q", self.mv, p); p += 8
        assert fw_magic == 0x98E81451B76657C4
        assert self.mv[p] == 1; p += 1
        self.final_states = read_ef()
        has_fw = bool(self.mv[p]); p += 1
        self.final_w_sr = read_shrunk(align16) if has_fw else None
        self._end_offset = p
        self._final_set = (
            {self.final_states.get(i): i for i in range(self.final_states.size)}
            if self.final_states.size <= 8192 else None
        )

        self._arc_cache: dict[int, list[tuple[int, int, float, int]]] = {}
        self._final_cache: dict[int, float] = {}

    @staticmethod
    def _bin16_to_float(u16: int) -> float:
        return float(np.frombuffer(struct.pack("<H", u16), dtype=np.float16)[0])

    def final_weight(self, state: int) -> float:
        w = self._final_cache.get(state)
        if w is not None:
            return w
        if self._final_set is not None:
            pos = self._final_set.get(state)
            w = (self._bin16_to_float(self.final_w_sr.get(pos)) if self.final_w_sr else 0.0) if pos is not None else float("inf")
        else:
            pos = self.final_states.lower_bound(state)
            if pos < self.final_states.size and self.final_states.get(pos) == state:
                w = self._bin16_to_float(self.final_w_sr.get(pos)) if self.final_w_sr else 0.0
            else:
                w = float("inf")
        self._final_cache[state] = w
        return w

    def arcs(self, state: int) -> list[tuple[int, int, float, int]]:
        cached = self._arc_cache.get(state)
        if cached is not None:
            return cached
        s = self.state_offsets.get(state)
        e = self.state_offsets.get(state + 1)
        out = []
        for a in range(s, e):
            il = self.ilabel_sr.get(a)
            ol = self.olabel_sr.get(a) if self.olabel_sr else il
            w = self._bin16_to_float(self.weight_sr.get(a)) if self.weight_sr else 0.0
            r1 = self.arc_bitmap.rank1(a)
            if self.arc_bitmap.bit(a):
                ns = r1 + 1
            else:
                ns = self.nextstate_sr.get(a - r1)
            out.append((il, ol, w, ns))
        self._arc_cache[state] = out
        return out


def read_stlist_far(path: Path) -> dict[str, SplitCompactorFst]:
    """Read an OpenFST STList .far archive containing SplitCompactor FSTs."""
    raw = path.read_bytes()
    mv = memoryview(raw)
    magic, ver = struct.unpack_from("<II", mv, 0)
    if magic != 0x7EB2F35C or ver != 1:
        raise ValueError(f"Unsupported FAR header in {path}: {magic:#x} v{ver}")
    n_entries, = struct.unpack_from("<Q", mv, len(raw) - 8)
    toc_off = len(raw) - 8 - n_entries * 8
    offsets = struct.unpack_from(f"<{n_entries}Q", mv, toc_off)
    out = {}
    for idx, off in enumerate(offsets):
        end = offsets[idx + 1] if idx + 1 < len(offsets) else toc_off
        kl, = struct.unpack_from("<i", mv, off)
        key = bytes(mv[off + 4:off + 4 + kl]).decode("utf-8")
        fst_off = off + 4 + kl
        out[key] = SplitCompactorFst(mv[fst_off:end], base_offset=fst_off)
    return out


class SentenceBoundarySplitter:
    """Exact port of SentenceBoundary2 / SBM0 (sb_model.bin)."""
    _INITIALISM_RE = re.compile(r"^(?:[A-Za-z]\.){2,}[A-Za-z]?$")
    _TERM_CHARS = frozenset(".!?\u2026\u3002\uff01\uff1f")
    _CLOSERS = frozenset('"' + "'" + ")]}\u201d\u2019\u00bb")
    _RSTRIP_CHARS = '.,!?;:' + '"' + "'" + ')]}\u2026\u201d\u2019'

    def __init__(self, path: Path):
        raw = path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        slots = _fb_slots(mv, root)
        cfg = _fb_uoff(mv, root, slots[0])
        cslots = _fb_slots(mv, cfg)
        self.window = struct.unpack_from("<I", mv, cfg + cslots[1])[0] if len(cslots) > 1 and cslots[1] else 40
        self.me = MaxEntClassifier(raw)

    @classmethod
    def _token_type(cls, tok: str) -> str:
        if not tok:
            return "nocase"
        if cls._INITIALISM_RE.match(tok):
            return "initialism"
        if tok.isdigit():
            return "number"
        alphas = [ch for ch in tok if ch.isalpha()]
        if not alphas:
            return "nocase"
        if all(ch.isupper() for ch in alphas):
            return "all_caps"
        if all(ch.islower() for ch in alphas):
            return "lowercase"
        if alphas[0].isupper() and all(ch.islower() for ch in alphas[1:]):
            return "titlecase"
        return "mixedcase"

    @staticmethod
    def _extract_left_tok(text: str, pos: int) -> str:
        i = pos - 1
        while i >= 0 and not text[i].isspace():
            i -= 1
        return text[i + 1:pos]

    @classmethod
    def _extract_right_tok(cls, text: str, pos: int) -> str:
        n = len(text)
        i = pos
        while i < n and text[i].isspace():
            i += 1
        j = i
        while j < n and not text[j].isspace():
            j += 1
        return text[i:j].rstrip(cls._RSTRIP_CHARS)

    def split(self, text: str) -> list[str]:
        s = text.strip()
        if not s:
            return []
        chunks = [c.strip() for c in re.split(r"(?:\r?\n){2,}", s) if c.strip()]
        out_sents: list[str] = []
        for chunk in chunks:
            n = len(chunk)
            splits = [0]
            i = 0
            while i < n:
                if chunk[i] in self._TERM_CHARS:
                    p_start = i
                    while i < n and chunk[i] in self._TERM_CHARS:
                        i += 1
                    p_end = i
                    while i < n and chunk[i] in self._CLOSERS:
                        i += 1
                    if i >= n:
                        break
                    if chunk[i].isspace():
                        punct_str = chunk[p_start:i]
                        punct_only = chunk[p_start:p_end]
                        punct_last = chunk[i - 1]
                        left_tok = self._extract_left_tok(chunk, p_start)
                        right_tok = self._extract_right_tok(chunk, i)
                        ltype = self._token_type(left_tok)
                        rtype = self._token_type(right_tok)
                        feats = [
                            [("punctuation", punct_only)],
                            [("punctuation_last", punct_last)],
                            [("left_context", left_tok)],
                            [("right_context", right_tok)],
                            [("left_context_type", ltype)],
                            [("right_context_type", rtype)],
                            [("left_context_type", ltype), ("right_context_type", rtype)],
                            [("left_context_type", ltype), ("punctuation", punct_only), ("right_context_type", rtype)],
                            [("left_context", left_tok), ("punctuation", punct_only), ("right_context_type", rtype)],
                        ]
                        if punct_str != punct_only:
                            feats.append([("punctuation", punct_str)])
                        if self.me.classify("model1", feats) == "sentence":
                            while i < n and chunk[i].isspace():
                                i += 1
                            if i < n:
                                splits.append(i)
                        continue
                i += 1
            splits.append(n)
            for a, b in zip(splits, splits[1:]):
                part = chunk[a:b].strip()
                if part:
                    out_sents.append(part)
        return out_sents or [s]


class AffixWordSplitter:
    """Exact port of AffixWordSplitterData + AffixComponentPronounce (affixes_en_us_android.far + affixes_params_en_us.pb)."""
    def __init__(self, far_path: Path, params_path: Path, hlex: HamlexLexicon, phonology: dict):
        self.fsts = read_stlist_far(far_path)
        self.hlex = hlex
        self.phonology = phonology
        self.rules: list[dict] = []
        for fnum, wt, val in parse_pb(params_path.read_bytes()):
            if fnum == 1 and wt == 2:
                r = {"affix": "", "pron": "", "is_suffix": True, "type": "", "req": False}
                for sf, swt, sv in parse_pb(val):
                    if sf == 1 and swt == 2:
                        r["affix"] = safe_str(sv)
                    elif sf == 2 and swt == 2:
                        r["pron"] = safe_str(sv)
                    elif sf == 3 and swt == 0:
                        r["is_suffix"] = (sv == 1)
                    elif sf == 4 and swt == 2:
                        r["type"] = safe_str(sv)
                    elif sf == 6 and swt == 0:
                        r["req"] = bool(sv)
                if r["affix"]:
                    self.rules.append(r)

    @staticmethod
    def _run_byte_fst(fst: SplitCompactorFst, text: str) -> list[str]:
        bs = text.encode("utf-8")
        stack = [(fst.start, 0, bytearray())]
        outs = set()
        seen = set()
        while stack:
            st, idx, buf = stack.pop()
            key = (st, idx, bytes(buf))
            if key in seen:
                continue
            seen.add(key)
            if idx == len(bs) and not math.isinf(fst.final_weight(st)):
                outs.add(bytes(buf).decode("utf-8", errors="replace"))
            for il, ol, _w, ns in fst.arcs(st):
                if il == 0:
                    nb = bytearray(buf)
                    if ol > 0:
                        nb.append(ol)
                    stack.append((ns, idx, nb))
                elif idx < len(bs) and il == bs[idx]:
                    nb = bytearray(buf)
                    if ol > 0:
                        nb.append(ol)
                    stack.append((ns, idx + 1, nb))
        return sorted(outs)

    def _syls_to_pron_str(self, syls: list[tuple[list[str], int]]) -> str:
        parts = []
        for phs, stress in syls:
            for p in phs:
                is_v = bool(self.phonology.get(p, {}).get(10, 0))
                if is_v and stress == 101:
                    parts.append(p + '"')
                elif is_v and stress == 102:
                    parts.append(p + "%")
                elif p in ("@", "@`") and stress == 100:
                    parts.append(p + "-")
                else:
                    parts.append(p)
        return " ".join(parts)

    def _append_affix_pron(self, base_syls: list[tuple[list[str], int]], affix_pron: str) -> list[tuple[list[str], int]]:
        out = [(list(phs), st) for phs, st in base_syls]
        if not affix_pron:
            return out
        for syl_chunk in affix_pron.split("."):
            toks = [t for t in syl_chunk.strip().split() if t]
            if not toks:
                continue
            phs, stress = [], 100
            for sym in toks:
                if sym.endswith('"'):
                    stress, sym = 101, sym[:-1]
                elif sym.endswith("%"):
                    if stress != 101:
                        stress = 102
                    sym = sym[:-1]
                elif sym.endswith("-"):
                    sym = sym[:-1]
                phs.append(sym)
            if affix_pron.lstrip().startswith("."):
                out.append((phs, stress))
            else:
                last_phs, last_st = out[-1]
                out[-1] = (last_phs + phs, last_st)
        return out

    def pronounce(self, word: str, depth: int = 0) -> tuple[list[tuple[list[str], int]], dict, str] | None:
        if depth > 1:
            return None
        for r in self.rules:
            sfx = r["affix"]
            if not r["is_suffix"] or not word.endswith(sfx) or len(word) <= len(sfx):
                continue
            raw_stem = word[:-len(sfx)]
            rtype = r["type"]
            sp_fst = self.fsts.get(f"{rtype}_SPELLING") if rtype else None
            cands = self._run_byte_fst(sp_fst, raw_stem) if sp_fst is not None else [raw_stem]
            if raw_stem not in cands:
                cands.append(raw_stem)
            for stem in cands:
                res = self.hlex.lookup(stem)
                if res is not None:
                    base_syls = res["lists"][0][0]
                    base_meta = res["meta"]
                    src_tag = f"affix({stem}+{sfx})"
                else:
                    sub = self.pronounce(stem, depth + 1)
                    if sub is None:
                        continue
                    base_syls, base_meta, sub_src = sub
                    src_tag = f"{sub_src}+{sfx}"
                pr_fst = self.fsts.get(f"{rtype}_PRON") if rtype else None
                if pr_fst is not None:
                    pstr = self._syls_to_pron_str(base_syls)
                    if not self._run_byte_fst(pr_fst, pstr):
                        continue
                return self._append_affix_pron(base_syls, r["pron"]), base_meta, src_tag
        return None


class PhonologySpec:
    """Parsed rules from en_us_phonology.pb for Syllabifier, Stresser, & Phonotactic DFA."""
    def __init__(self, path: Path):
        self.phonemes: dict[str, dict] = {}
        self.default_vowel = "eI"
        self.onsets: list[list[list[str]]] = []
        self.codas: list[list[list[str]]] = []
        self.extra_onsets: list[list[list[str]]] = []
        self.extra_codas: list[list[list[str]]] = []
        self.stress_to_nuclei: dict[int, set[str]] = defaultdict(set)
        self.stress_ranges_raw: list[tuple[list[str], list[str]]] = []
        self.default_primary_pos = 1
        self.primary_stress = 101
        self.secondary_stress = 102
        self.reduced_stress = 100

        for fnum, wt, val in parse_pb(path.read_bytes()):
            if fnum == 3 and wt == 2:
                d = {k: (safe_str(v) if swt == 2 else v) for k, swt, v in parse_pb(val)}
                if 1 in d:
                    self.phonemes[d[1]] = d
            elif fnum == 6 and wt == 2:
                self.default_vowel = safe_str(val)
            elif fnum in (7, 8, 9, 10) and wt == 2:
                slots = [safe_str(sv).split() for _, _, sv in parse_pb(val)]
                if fnum == 7:
                    self.onsets.append(slots)
                elif fnum == 8:
                    self.codas.append(slots)
                elif fnum == 9:
                    self.extra_onsets.append(slots)
                else:
                    self.extra_codas.append(slots)
            elif fnum == 18 and wt == 2:
                st_id, nuc_str = None, ""
                for k, _, sv in parse_pb(val):
                    if k == 1:
                        st_id = sv
                    elif k == 2:
                        nuc_str = safe_str(sv)
                if st_id is not None:
                    self.stress_to_nuclei[st_id].update(nuc_str.split())
            elif fnum == 22 and wt == 2:
                starts, ends = [], []
                for k, _, sv in parse_pb(val):
                    if k == 1:
                        starts.append(safe_str(sv))
                    elif k == 2:
                        ends.append(safe_str(sv))
                self.stress_ranges_raw.append((starts, ends))
            elif fnum == 29:
                self.default_primary_pos = val
            elif fnum == 31:
                self.primary_stress = val
            elif fnum == 35:
                self.secondary_stress = val

        self.vowels = {ph for ph, d in self.phonemes.items() if d.get(10, 0)}
        self.nuclei = set().union(*self.stress_to_nuclei.values()) if self.stress_to_nuclei else set(self.vowels)
        self.reduced_vowels = self.stress_to_nuclei.get(self.reduced_stress, {"@", "@`"})
        self.unreduced_vowels = (
            self.stress_to_nuclei.get(self.primary_stress, set())
            | self.stress_to_nuclei.get(self.secondary_stress, set())
        )
        self.stressable_vowels = self.unreduced_vowels - self.reduced_vowels
        # Reverse order aligns with DefaultStresser::PrimaryStressFromRanges (@0x9fa830)
        self.stress_ranges = list(reversed(self.stress_ranges_raw))

    @staticmethod
    def strip_stress(ph: str) -> tuple[str, int]:
        if ph.endswith('"'):
            return ph[:-1], 101
        if ph.endswith("%"):
            return ph[:-1], 102
        if ph.endswith("-"):
            return ph[:-1], 100
        return ph, -1

    def is_vowel(self, ph: str) -> bool:
        return self.strip_stress(ph)[0] in self.vowels

    def can_bear_stress(self, ph: str) -> bool:
        return self.strip_stress(ph)[0] in self.nuclei

    def _cluster_match(self, phones: list[str], rules: list[list[list[str]]],
                       extra_rules: list[list[list[str]]], allow_extra: bool) -> bool:
        if not phones:
            return True
        for cl in rules:
            if len(cl) == len(phones) and all(phones[i] in cl[i] for i in range(len(cl))):
                return True
        if allow_extra:
            for cl in extra_rules:
                if len(cl) == len(phones) and all(phones[i] in cl[i] for i in range(len(cl))):
                    return True
        return False

    def legal_onset(self, phones: list[str], allow_extra: bool = False) -> bool:
        return self._cluster_match(phones, self.onsets, self.extra_onsets, allow_extra)

    def legal_coda(self, phones: list[str], allow_extra: bool = False) -> bool:
        return self._cluster_match(phones, self.codas, self.extra_codas, allow_extra)


class MaxOnsetSyllabifier:
    """Exact port of speech::tts::MaxOnsetSyllabifier (@0xaf4670)."""
    def __init__(self, phono: PhonologySpec):
        self.phono = phono

    def syllabify(self, raw_phones: list[str], allow_extra: bool = True) -> list[tuple[list[str], int, int]] | None:
        if not raw_phones:
            return []
        syls_rev = []
        i = len(raw_phones) - 1
        while i >= 0:
            coda_rev = []
            while i >= 0:
                base, st = self.phono.strip_stress(raw_phones[i])
                if st != -1 or self.phono.is_vowel(base):
                    break
                if not self.phono.can_bear_stress(base):
                    coda_rev.append(base)
                    i -= 1
                    continue
                break
            if i < 0:
                return None
            if coda_rev and not self.phono.legal_coda(list(reversed(coda_rev)), allow_extra):
                return None
            nuc_base, nuc_st = self.phono.strip_stress(raw_phones[i])
            if nuc_st == -1 and not self.phono.is_vowel(nuc_base):
                return None
            i -= 1

            onset_rev = []
            best_onset_len = 0
            has_vowel_left = False
            j = i
            while j >= 0:
                b, st = self.phono.strip_stress(raw_phones[j])
                if self.phono.can_bear_stress(b):
                    has_vowel_left = True
                if st != -1 or self.phono.is_vowel(b):
                    break
                onset_rev.append(b)
                cand = list(reversed(onset_rev))
                if self.phono.legal_onset(cand, allow_extra):
                    best_onset_len = len(cand)
                j -= 1

            if not has_vowel_left:
                onset = [self.phono.strip_stress(x)[0] for x in raw_phones[:i + 1]]
                i = -1
            else:
                onset = [self.phono.strip_stress(x)[0] for x in raw_phones[i + 1 - best_onset_len:i + 1]]
                i -= best_onset_len

            coda = list(reversed(coda_rev))
            syls_rev.append((onset + [nuc_base] + coda, nuc_st, len(onset)))
        return list(reversed(syls_rev))

    def syllabify_or_legalize(self, phones: list[str]) -> list[tuple[list[str], int, int]]:
        res = self.syllabify(phones, allow_extra=True)
        if res is not None:
            return res
        legalized = [self.phono.default_vowel] + phones
        res = self.syllabify(legalized, allow_extra=True)
        if res is not None:
            return res
        return [(phones, 101, 0)]


class DefaultStresser:
    """Exact port of speech::tts::DefaultStresser (@0x9f7a10..0x9faf50)."""
    def __init__(self, phono: PhonologySpec):
        self.phono = phono

    def assign_stress(self, syls: list[tuple[list[str], int, int]]) -> list[tuple[list[str], int]]:
        if not syls:
            return []
        stresses = [st for _, st, _ in syls]
        nuclei = [phs[nuc_i] for phs, _, nuc_i in syls]
        n = len(syls)

        prim_idxs = [i for i, s in enumerate(stresses) if s == self.phono.primary_stress]
        if len(prim_idxs) > 1:
            for k in prim_idxs[1:]:
                stresses[k] = -1
            prim_idxs = prim_idxs[:1]

        chosen_primary: int | None = prim_idxs[0] if prim_idxs else None
        if chosen_primary is None:
            unreduced_idxs = {i for i, v in enumerate(nuclei) if v in self.phono.unreduced_vowels}
            pron_str = " ".join(p for phs, _, _ in syls for p in phs)
            for idx, (_starts, ends) in enumerate(self.phono.stress_ranges):
                target = n - 1 - idx
                if idx + 1 < n and target in unreduced_idxs:
                    if any(pron_str.endswith(suf) for suf in ends):
                        chosen_primary = target
                        break

            if chosen_primary is None:
                pos_cfg = self.phono.default_primary_pos
                if pos_cfg > 0:
                    start, step = 0, 1
                else:
                    start, step = max(0, n + pos_cfg), -1
                for k in range(n):
                    idx = (start + k * step) % n
                    if nuclei[idx] in self.phono.unreduced_vowels and nuclei[idx] in self.phono.stressable_vowels:
                        chosen_primary = idx
                        break

            if chosen_primary is None:
                for idx, v in enumerate(nuclei):
                    if stresses[idx] == -1 and v in self.phono.stressable_vowels:
                        chosen_primary = idx
                        break

            if chosen_primary is None:
                chosen_primary = 0

        out = []
        for i, (phs, st, _ni) in enumerate(syls):
            if st != -1:
                out.append((phs, st))
            elif i == chosen_primary:
                out.append((phs, self.phono.primary_stress))
            elif nuclei[i] in self.phono.reduced_vowels:
                out.append((phs, self.phono.reduced_stress))
            else:
                out.append((phs, self.phono.secondary_stress))
        return out


class G2pFstDecoder:
    """OOV G2P using g2p_m3_syls0_stress0_en-US.fst + PhonotacticGrammar DFA."""
    def __init__(self, fst_path: Path, phono: PhonologySpec):
        self.fst = SplitCompactorFst(fst_path.read_bytes())
        self.phono = phono
        self.syllabifier = MaxOnsetSyllabifier(phono)
        self.stresser = DefaultStresser(phono)
        self.dfa_trans, self.dfa_finals = self._build_phonotactic_dfa()

    def _build_phonotactic_dfa(self):
        nfa_eps = defaultdict(set)
        nfa_sym = defaultdict(lambda: defaultdict(set))
        nxt = [9]

        def new_state():
            s = nxt[0]; nxt[0] += 1; return s

        def add_clusters(clusters, s_from, s_to):
            for cl in clusters:
                cur = s_from
                for k, slot in enumerate(cl):
                    dst = s_to if k == len(cl) - 1 else new_state()
                    for ph in slot:
                        nfa_sym[cur][ph].add(dst)
                    cur = dst

        add_clusters(self.phono.onsets + self.phono.extra_onsets, 1, 2)
        add_clusters(self.phono.codas + self.phono.extra_codas, 6, 7)
        for nuc in self.phono.nuclei:
            nfa_sym[3][nuc].add(4)
        nfa_eps[0].update((1, 3, 8))
        nfa_eps[2].add(3)
        nfa_eps[4].update((6, 0, 8))
        nfa_eps[7].update((0, 8))

        def eps_closure(states):
            stack, vis = list(states), set(states)
            while stack:
                u = stack.pop()
                for v in nfa_eps[u]:
                    if v not in vis:
                        vis.add(v); stack.append(v)
            return frozenset(vis)

        start_set = eps_closure({0})
        state_map = {start_set: 0}
        dfa_trans: dict[int, dict[str, int]] = {}
        dfa_finals: set[int] = set()
        queue = [start_set]
        while queue:
            cur_set = queue.pop(0)
            cid = state_map[cur_set]
            if 8 in cur_set:
                dfa_finals.add(cid)
            sym_targets = defaultdict(set)
            for u in cur_set:
                for ph, dsts in nfa_sym[u].items():
                    sym_targets[ph].update(dsts)
            dfa_trans[cid] = {}
            for ph, dsts in sym_targets.items():
                nxt_set = eps_closure(dsts)
                if nxt_set not in state_map:
                    state_map[nxt_set] = len(state_map)
                    queue.append(nxt_set)
                dfa_trans[cid][ph] = state_map[nxt_set]
        return dfa_trans, dfa_finals

    def create_phonemes(self, word: str) -> list[str]:
        w = word.lower()
        in_ids = [self.fst.isym_to_id[ch] for ch in w if ch in self.fst.isym_to_id]
        if not in_ids:
            return []

        osym = self.fst.osymbols
        n_in = len(in_ids)
        pq: list[tuple[float, int, int, int, tuple[str, ...]]] = [(0.0, 0, self.fst.start, 0, ())]
        best: dict[tuple[int, int, int], float] = {(0, self.fst.start, 0): 0.0}

        while pq:
            cost, pos, fstate, dstate, phs = heapq.heappop(pq)
            if pos == n_in and dstate in self.dfa_finals:
                fw = self.fst.final_weight(fstate)
                if not math.isinf(fw):
                    tot = cost + fw
                    if not pq or tot <= pq[0][0] + 1e-6:
                        return list(phs)
                    heapq.heappush(pq, (tot, n_in + 1, -1, -1, phs))
                    continue
            if pos == n_in + 1:
                return list(phs)

            cur_best = best.get((pos, fstate, dstate), float("inf"))
            if cost > cur_best + 1e-9:
                continue

            for il, ol, w_arc, ns in self.fst.arcs(fstate):
                if il == 0:
                    npos = pos
                elif pos < n_in and il == in_ids[pos]:
                    npos = pos + 1
                else:
                    continue

                if ol == 0:
                    nds = dstate
                    nphs = phs
                else:
                    ph = osym[ol]
                    nds = self.dfa_trans[dstate].get(ph)
                    if nds is None:
                        continue
                    nphs = phs + (ph,)

                ncost = cost + w_arc
                key = (npos, ns, nds)
                if ncost < best.get(key, float("inf")) - 1e-9:
                    best[key] = ncost
                    heapq.heappush(pq, (ncost, npos, ns, nds, nphs))
        return []

    def pronounce(self, word: str) -> list[tuple[list[str], int]] | None:
        phs = self.create_phonemes(word)
        if not phs:
            return None
        syls = self.syllabifier.syllabify_or_legalize(phs)
        return self.stresser.assign_stress(syls)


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
        self.consts_i8 = {}
        self._load_constants()
        self.punct_norm_map = self._load_punct_pb()
        self.speakers = self._load_speakers()
        self.phonology_spec = PhonologySpec(pack_dir / "en_us_phonology.pb")
        self.phonology = self.phonology_spec.phonemes
        self.phonology.setdefault("sil", {1: "sil", 10: 0})
        self.param_spec = self._load_params_pb()

        hlex_path = pack_dir / "en_us.hlex.bin"
        self.hlex = HamlexLexicon(hlex_path) if hlex_path.exists() else None
        hcm_path = pack_dir / "homographs_model_en_us_embedded.bin"
        self.hcm = HomographClassifier(hcm_path) if hcm_path.exists() else None
        vsm_path = pack_dir / "variant_selection_model_en_us_embedded.bin"
        ovr_path = pack_dir / "variant_overrides_en_us.pb"
        self.vsm = VariantSelector(vsm_path, ovr_path) if vsm_path.exists() else None
        g2p_path = pack_dir / "g2p_m3_syls0_stress0_en-US.fst"
        self.g2p = G2pFstDecoder(g2p_path, self.phonology_spec) if g2p_path.exists() else None
        sb_path = pack_dir / "sb_model.bin"
        self.sbm = SentenceBoundarySplitter(sb_path) if sb_path.exists() else None
        af_far = pack_dir / "affixes_en_us_android.far"
        af_pb = pack_dir / "affixes_params_en_us.pb"
        self.affix = (
            AffixWordSplitter(af_far, af_pb, self.hlex, self.phonology)
            if (self.hlex is not None and af_far.exists() and af_pb.exists())
            else None
        )

    def _load_constants(self):
        dt_map = {"FLOAT32": np.float32, "INT32": np.int32, "INT8": np.int8, "INT64": np.int64}
        for t in self.tensors_meta:
            if t["const_bytes"] > 0:
                off = t["weights_bin_offset"]
                sz = t["weights_bin_size"]
                arr = np.frombuffer(self.wbytes[off:off + sz], dtype=dt_map[t["dtype"]]).reshape(t["shape"]).copy()
                if t["dtype"] == "INT8" and t["quantization"]:
                    qscale = np.float32(t["quantization"]["scales"][0])
                    if arr.ndim == 2:
                        self.consts_i8[t["index"]] = (
                            arr.copy(),
                            qscale,
                            arr.astype(np.int32).sum(axis=1),
                        )
                    arr = arr.astype(np.float32) * qscale
                self.consts[t["index"]] = arr
            elif t.get("is_variable"):
                shp = t["shape"] if t["shape"] else [1]
                self.consts[t["index"]] = np.zeros(shp, dtype=dt_map.get(t["dtype"], np.float32))

    def _load_punct_pb(self) -> dict[str, str]:
        pp = self.pack_dir / "punctuation.pb"
        if not pp.exists():
            return {}
        cmap = {}
        for fn, wt, val in parse_pb(pp.read_bytes()):
            if fn == 1 and wt == 2:
                k, v = None, ""
                for sf, swt, sv in parse_pb(val):
                    if sf == 1 and swt == 2:
                        k = bytes(sv).decode("utf-8", errors="replace")
                    elif sf == 2 and swt == 2:
                        v = bytes(sv).decode("utf-8", errors="replace")
                if k:
                    cmap[k] = v
        return cmap

    def _load_speakers(self):
        bpt = self.pack_dir / "backend_pipeline.textproto"
        gains = {}
        if bpt.exists():
            txt = bpt.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r'speaker:\s*"([^"]+)".*?output_gain:\s*([0-9.eE+-]+)', txt, re.S):
                gains[m.group(1)] = float(m.group(2))
        return gains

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


def _c_round_scalar(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def _c_round_arr(arr: np.ndarray) -> np.ndarray:
    return np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5))


def asymmetric_quantize_floats(x_2d: np.ndarray):
    """Exact match to tflite::tensor_utils::PortableAsymmetricQuantizeFloats (@0xffb970)."""
    B, K = x_2d.shape
    xq = np.zeros((B, K), dtype=np.int8)
    scales = np.empty(B, dtype=np.float32)
    zps = np.zeros(B, dtype=np.int32)
    for b in range(B):
        row = x_2d[b]
        rmin = float(min(0.0, float(row.min())))
        rmax = float(max(0.0, float(row.max())))
        if rmin == rmax:
            scales[b] = np.float32(1.0)
            zps[b] = 0
            continue
        qscale = (rmax - rmin) / 255.0
        inv_s = np.float32(1.0 / qscale)
        zp_min = -128.0 - rmin / qscale
        zp_max = 127.0 - rmax / qscale
        err_min = abs(-128.0) + abs(rmin / qscale)
        err_max = abs(127.0) + abs(rmax / qscale)
        zp_d = zp_min if err_min < err_max else zp_max
        zp = -128 if zp_d <= -128.0 else (127 if zp_d >= 127.0 else _c_round_scalar(zp_d))
        scales[b] = np.float32(qscale)
        zps[b] = zp
        q = _c_round_arr(row.astype(np.float32) * inv_s + np.float32(zp))
        xq[b] = np.clip(q, -128.0, 127.0).astype(np.int8)
    return xq, scales, zps


def hybrid_matmul(x: np.ndarray, w_f32: np.ndarray, w_i8_info, bias=None,
                  use_hybrid: bool = True) -> np.ndarray:
    orig_prefix = x.shape[:-1]
    K = x.shape[-1]
    x_2d = x.reshape(-1, K)
    if use_hybrid and w_i8_info is not None:
        w_i8, w_scale, row_sums = w_i8_info
        xq, x_scales, zps = asymmetric_quantize_floats(x_2d)
        acc = xq.astype(np.int32) @ w_i8.T.astype(np.int32)
        acc -= zps[:, None] * row_sums[None, :]
        eff_scales = (x_scales * np.float32(w_scale))[:, None]
        out = acc.astype(np.float32) * eff_scales
        if bias is not None:
            out = out + bias.reshape(1, -1)
    else:
        out = x_2d @ w_f32.T
        if bias is not None:
            out = out + bias.reshape(1, -1)
    return out.reshape(*orig_prefix, w_f32.shape[0]).astype(np.float32)


def op_fused_seq_lstm(x, w_i, bias, w_r, proj_w=None, gate_order="ifoc",
                      w_i_i8=None, w_r_i8=None, proj_i8=None, use_hybrid: bool = True):
    """Exact match to FUSED_SEQ_LSTM::Eval (@0x93b570) + HybridFullyConnected (@0x93d560)."""
    T = x.shape[0]
    C = bias.size // 4
    P = proj_w.shape[0] if proj_w is not None else w_r.shape[1]
    h = np.zeros((1, P), dtype=np.float32)
    c = np.zeros((1, C), dtype=np.float32)
    out = np.empty((T, 1, P), dtype=np.float32)

    x_proj = hybrid_matmul(x.reshape(T, x.shape[2]), w_i, w_i_i8, bias=bias, use_hybrid=use_hybrid)

    for t in range(T):
        r_proj = hybrid_matmul(h, w_r, w_r_i8, bias=None, use_hybrid=use_hybrid)
        gates = x_proj[t:t + 1] + r_proj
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
        h = hybrid_matmul(m, proj_w, proj_i8, bias=None, use_hybrid=use_hybrid) if proj_w is not None else m
        out[t] = h
    return out


def op_sequence_rnn(x, w_i, w_r, bias, h_init=None, act_id=0,
                    w_i_i8=None, w_r_i8=None, use_hybrid: bool = True):
    T = x.shape[0]
    H = bias.size
    h = np.array(h_init, dtype=np.float32).reshape(1, H) if h_init is not None else np.zeros((1, H), dtype=np.float32)
    out = np.empty((T, 1, H), dtype=np.float32)
    x_proj = hybrid_matmul(x.reshape(T, x.shape[2]), w_i, w_i_i8, bias=bias, use_hybrid=use_hybrid)
    for t in range(T):
        r_proj = hybrid_matmul(h, w_r, w_r_i8, bias=None, use_hybrid=use_hybrid)
        h = _apply_act(x_proj[t:t + 1] + r_proj, act_id)
        out[t] = h
    return out


def run_burdock_graph(model: BurdockModel, feed: dict[int, np.ndarray],
                      coarse_mode="cosine", coarse_radius=2.0, lstm_order="ifoc",
                      use_hybrid: bool = True,
                      return_tids=(90, 94, 95, 190)) -> dict[int, np.ndarray]:
    env = {k: v for k, v in model.consts.items()}
    env.update(feed)

    for op in model.sg["operators"]:
        name = op["op"]
        in_tids = op["inputs"]
        ins = [env.get(i) if i >= 0 else None for i in in_tids]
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
            w_i8 = model.consts_i8.get(in_tids[1]) if opts.get("AsymmetricQuantizeInputs") else None
            y = hybrid_matmul(x, w, w_i8, bias=b, use_hybrid=use_hybrid)
            env[outs_idx[0]] = _apply_act(y, opts.get("FusedActivationFunction", 0))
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
            w_i_i8 = model.consts_i8.get(in_tids[1])
            w_r_i8 = model.consts_i8.get(in_tids[3])
            proj_i8 = model.consts_i8.get(in_tids[4]) if len(in_tids) > 4 and in_tids[4] >= 0 else None
            env[outs_idx[0]] = op_fused_seq_lstm(
                ins[0], ins[1], ins[2], ins[3], ins[4], gate_order=lstm_order,
                w_i_i8=w_i_i8, w_r_i8=w_r_i8, proj_i8=proj_i8, use_hybrid=use_hybrid,
            )
        elif name == "UNIDIRECTIONAL_SEQUENCE_RNN":
            h_init = ins[4] if len(ins) > 4 else None
            aq = bool(opts.get("AsymmetricQuantizeInputs"))
            w_i_i8 = model.consts_i8.get(in_tids[1]) if aq else None
            w_r_i8 = model.consts_i8.get(in_tids[2]) if aq else None
            env[outs_idx[0]] = op_sequence_rnn(
                ins[0], ins[1], ins[2], ins[3], h_init=h_init,
                act_id=opts.get("FusedActivationFunction", 0),
                w_i_i8=w_i_i8, w_r_i8=w_r_i8, use_hybrid=use_hybrid,
            )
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
# Linguistic Frontend: Hamlex + HCM0 + VSM0 + G2P FST + Syllabifier + Stresser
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
}

SYNTAX_NAMES = (
    "UNSPECIFIED", "FUNCTION", "CONTENT", "NAME", "PLACE", "FOREIGN",
    "FIRST_NAME", "LAST_NAME", "FUNCTION_NR", "FUNCTION_AR",
    "FOREIGN_FUNCTION_AR", "SILENCE", "SPELLING_EXCEPTION", "LSEQ_EXCEPTION",
    "LETTER", "FOREIGN_LETTER", "NON_PHONOTACTIC",
)


def is_content_syntax(syn: int) -> bool:
    """Exact match to speech::tts::IsContent(unsigned int) (@0x1356a60)."""
    return syn >= 16 or bool((0x30FD >> syn) & 1)


def word_type_from_syntax(syn: int) -> str:
    """Exact match to WordTypeImpl(unsigned int) (@0x65fb60)."""
    if is_content_syntax(syn):
        return "CONTENT"
    return SYNTAX_NAMES[syn] if 0 <= syn < len(SYNTAX_NAMES) else "UNSPECIFIED"


def punctuation_name(tok: str) -> str:
    """Exact match to PunctuationName (@0x663740)."""
    if not tok:
        return "OTHER"
    if tok in ("...", "…"):
        return "ELLIPSIS"
    if tok in ("--", "---", "—"):
        return "EM_DASH"
    if tok == "PUNCT":
        return "PUNCT"
    return {
        ".": "PERIOD", ",": "COMMA", '"': "DOUBLEQUOTE", "'": "SINGLEQUOTE",
        "!": "EXCLAIMATIONMARK", ":": "COLON", ";": "SEMICOLON", "?": "QUESTIONMARK",
    }.get(tok, "OTHER")


FUNC_WORD_SYNTAX = {
    "a": 1, "an": 1, "the": 1, "of": 1, "in": 1, "on": 1, "to": 1,
    "for": 1, "with": 1, "at": 1, "by": 1, "from": 1, "is": 1, "are": 1,
    "was": 1, "were": 1, "be": 1, "and": 1, "or": 1, "but": 1,
    "this": 8, "that": 8, "these": 8, "those": 8,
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


def _pronounce_token(m: BurdockModel, tok: str, canonical_id: str | None = None,
                     use_g2p: bool = True, use_affix: bool = True) -> tuple[list[list[tuple[list[str], int]]], dict, str]:
    """Returns (variants_list, meta_dict, source_tag)."""
    if m.hlex is not None:
        if canonical_id:
            res_lbl = m.hlex.lookup_with_label(tok, canonical_id)
            if res_lbl is not None:
                return res_lbl[0], res_lbl[1], f"hlex({canonical_id})"
        res = m.hlex.lookup(tok)
        if res is not None:
            return res["lists"][0], res["meta"], "hlex"

    if use_affix and m.affix is not None:
        af = m.affix.pronounce(tok)
        if af is not None:
            return [af[0]], af[1], af[2]

    if use_g2p and m.g2p is not None:
        syls = m.g2p.pronounce(tok)
        if syls:
            return [syls], {}, "g2p_fst"

    if tok in MINI_DICT:
        return [[(ph, 101 if idx == 0 else 100) for idx, ph in enumerate(MINI_DICT[tok])]], {}, "mini_dict"

    if shutil.which("espeak-ng"):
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
        if phones:
            syls = m.g2p.stresser.assign_stress(m.g2p.syllabifier.syllabify_or_legalize(phones)) if m.g2p else [(phones, 101)]
            return [syls], {}, "espeak"

    return [], {}, "none"


def _append_possessive_s(syls: list[tuple[list[str], int]]) -> list[tuple[list[str], int]]:
    out = [list(s) for s in syls]
    last_phs, last_st = out[-1]
    last_ph = last_phs[-1]
    if last_ph in ("s", "z", "S", "Z", "tS", "dZ"):
        out.append((["@", "z"], 100))
    elif last_ph in ("p", "t", "k", "f", "T"):
        out[-1] = (last_phs + ["s"], last_st)
    else:
        out[-1] = (last_phs + ["z"], last_st)
    return [(p, s) for p, s in out]


def text_to_word_syllables(m: BurdockModel, text: str, xsampa: str | None = None,
                           use_g2p: bool = True, use_affix: bool = True, debug_log=None):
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
            words.append(("word", syls, {"syntax": 0}))
        return words

    # Apply punctuation.pb character normalization
    for k, v in m.punct_norm_map.items():
        text = text.replace(k, v)

    pieces = re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*|\.\.\.|---|--|[.,!?;:\"'\u2014\u2026]", text)
    raw_tokens, lower_tokens, trailing_puncts = [], [], []
    for pc in pieces:
        if re.match(r"^[a-zA-Z0-9]", pc):
            ltok = pc.lower()
            if "-" in ltok and (m.hlex is None or m.hlex.lookup(ltok) is None):
                parts = [(rp, lp) for rp, lp in zip(pc.split("-"), ltok.split("-")) if lp]
                for pi, (rp, lp) in enumerate(parts):
                    raw_tokens.append(rp)
                    lower_tokens.append(lp)
                    trailing_puncts.append(None)
            else:
                raw_tokens.append(pc)
                lower_tokens.append(ltok)
                trailing_puncts.append(None)
        elif trailing_puncts:
            trailing_puncts[-1] = pc

    # Pass 1: Homograph disambiguation (HCM0) + Lexicon / OOV G2P
    resolved = []
    for idx, (rtok, tok) in enumerate(zip(raw_tokens, lower_tokens)):
        canon_id = m.hcm.resolve(idx, raw_tokens, lower_tokens) if m.hcm is not None else None
        vars_list, meta, src = _pronounce_token(m, tok, canonical_id=canon_id, use_g2p=use_g2p, use_affix=use_affix)
        if not vars_list and tok.endswith("'s") and len(tok) > 2:
            base_vars, meta, src = _pronounce_token(m, tok[:-2], use_g2p=use_g2p, use_affix=use_affix)
            if base_vars:
                vars_list = [_append_possessive_s(base_vars[0])]
                src += "+'s"
        if not vars_list:
            raise ValueError(
                f"Word {tok!r} could not be pronounced via en_us.hlex.bin, g2p FST, or espeak-ng.\n"
                f"Pass --xsampa \"...\" for this token."
            )
        resolved.append((tok, vars_list, canon_id, meta, src))

    # Pass 2: Variant selection (VSM0 + variant_overrides + fallback rules)
    bare_words = [(tok, vars_list[0]) for tok, vars_list, _, _, _ in resolved]
    for idx, (tok, vars_list, canon_id, meta, src) in enumerate(resolved):
        chosen_idx = 0
        if len(vars_list) > 1:
            v_idx = None
            if m.vsm is not None:
                lbls = meta.get("labels", [])
                wid_hint = canon_id or (f"{tok}_{lbls[0]}" if lbls else tok)
                tmp_words = [("sil", [(["sil"], 100)])] + bare_words + [("sil", [(["sil"], 100)])]
                v_idx = m.vsm.select(wid_hint, idx + 1, tmp_words, m.phonology)
            if v_idx is not None and 0 <= v_idx < len(vars_list):
                chosen_idx = v_idx
            elif tok == "a" and len(vars_list) > 1:
                chosen_idx = 1
            elif tok == "the" and len(vars_list) > 1:
                nxt_ph = resolved[idx + 1][1][0][0][0][0] if idx + 1 < len(resolved) else ""
                nxt_is_vowel = bool(m.phonology.get(nxt_ph, {}).get(10, 0))
                chosen_idx = 0 if nxt_is_vowel else 1
            bare_words[idx] = (tok, vars_list[chosen_idx])

        if debug_log is not None:
            vinfo = f" var={chosen_idx}/{len(vars_list)}" if len(vars_list) > 1 else ""
            syn_id = meta.get("syntax", FUNC_WORD_SYNTAX.get(tok, 0))
            print(f"  [frontend] {raw_tokens[idx]!r:16s} src={src:18s}{vinfo} syn={word_type_from_syntax(syn_id)} -> {bare_words[idx][1]}", file=debug_log)

    # Assemble word sequence with interior pause silences on comma/colon/semicolon/em-dash
    out_words = []
    for idx, (tok, syls) in enumerate(bare_words):
        meta = dict(resolved[idx][3])
        if "syntax" not in meta:
            meta["syntax"] = FUNC_WORD_SYNTAX.get(tok, 0)
        tp = trailing_puncts[idx]
        if idx == len(bare_words) - 1 and tp is not None:
            meta["end_punct"] = punctuation_name(tp)
        out_words.append((tok, syls, meta))
        if idx < len(bare_words) - 1 and tp is not None:
            pname = punctuation_name(tp)
            if pname in ("COMMA", "SEMICOLON", "COLON", "EM_DASH"):
                out_words.append(("sil", [(["sil"], 100)], {"syntax": 11, "punct": pname}))
    return out_words


def build_feature_feeds(m: BurdockModel, words_syls, speaker: str = "hol",
                        dur_scale: float = 1.0, end_sil_sec: float = 0.35):
    norm_words = []
    for item in words_syls:
        if len(item) == 3:
            norm_words.append(item)
        else:
            norm_words.append((item[0], item[1], {"syntax": FUNC_WORD_SYNTAX.get(item[0], 0)}))

    end_punct = norm_words[-1][2].get("end_punct", "OTHER") if norm_words else "OTHER"
    all_words = (
        [("sil", [(["sil"], 100)], {"syntax": 11, "punct": "OTHER"})]
        + norm_words
        + [("sil", [(["sil"], 100)], {"syntax": 11, "punct": end_punct})]
    )

    syl_starts, syl_ends = [], []
    ph_starts, ph_ends = [], []
    flat_syls = []
    flat_phones = []

    for wi, (wtext, syls, _wmeta) in enumerate(all_words):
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

    # 1. Sentence [1, 1, 147]
    sent_x = np.zeros((1, 1, 147), dtype=np.float32)
    spk_gender = "male" if speaker in ("jmp", "tme", "iod", "iof", "iol", "iom", "tpd") else "female"
    if spk_gender in genders:
        sent_x[0, 0, genders.index(spk_gender)] = 1.0
    if speaker in speakers:
        sent_x[0, 0, 2 + speakers.index(speaker)] = 1.0
    n_phrases = 1 + sum(1 for w in norm_words if w[0] == "sil")
    sent_x[0, 0, 146] = float(_sigmoid(float(n_phrases)))

    # 2. Word [W, 1, 105] (exact WordFeature semantics from 0x65e660)
    word_x = np.zeros((W, 1, 105), dtype=np.float32)
    w_sil_id = puncts.index("WORD_IS_SIL")
    w_none_id = puncts.index("none")
    w_other_id = puncts.index("OTHER")
    is_sil_w = [wtext == "sil" for wtext, _, _ in all_words]
    w_syntaxes = [wmeta.get("syntax", 0) for _, _, wmeta in all_words]
    w_types = [word_type_from_syntax(syn) for syn in w_syntaxes]

    def _prec_punct(wj: int) -> int:
        if is_sil_w[wj]:
            return w_sil_id
        if wj - 1 >= 0 and is_sil_w[wj - 1]:
            pn = all_words[wj - 1][2].get("punct", "OTHER")
            return puncts.index(pn) if pn in puncts else w_other_id
        return w_none_id

    def _succ_punct(wj: int) -> int:
        if is_sil_w[wj]:
            return w_sil_id
        if wj + 1 < W and is_sil_w[wj + 1]:
            pn = all_words[wj + 1][2].get("punct", "OTHER")
            return puncts.index(pn) if pn in puncts else w_other_id
        return w_none_id

    for wi in range(W):
        for c, wj in enumerate((wi, wi + 1, wi + 2)):
            if 0 <= wj < W:
                word_x[wi, 0, 1 + c * 13 + _prec_punct(wj)] = 1.0
                word_x[wi, 0, 40 + c * 13 + _succ_punct(wj)] = 1.0
                pos_tag = w_types[wj]
                if not is_sil_w[wj] and pos_tag in word_pos:
                    word_x[wi, 0, 79 + c * 5 + word_pos.index(pos_tag)] = 1.0

        n_syl0 = len(all_words[wi][1])
        n_syl1 = len(all_words[wi + 1][1]) if wi + 1 < W else 0
        n_syl2 = len(all_words[wi + 2][1]) if wi + 2 < W else 0
        if is_sil_w[wi]:
            sil_before = sum(1 for k in range(1, wi) if is_sil_w[k])
            sil_after = sum(1 for k in range(wi + 1, W - 1) if is_sil_w[k])
            scalars = [0, sil_before, 0, 0, sil_after, 0, n_syl0, n_syl1, n_syl2, 0, 0]
        else:
            c_before = w_before = 0
            for k in range(wi - 1, 0, -1):
                if is_sil_w[k]:
                    break
                w_before += 1
                if w_types[k] == "CONTENT":
                    c_before += 1
            c_after = w_after = 0
            for k in range(wi + 1, W - 1):
                if is_sil_w[k]:
                    break
                w_after += 1
                if w_types[k] == "CONTENT":
                    c_after += 1
            sil_before = sum(1 for k in range(1, wi) if is_sil_w[k])
            sil_after = sum(1 for k in range(wi + 1, W - 1) if is_sil_w[k])
            next_c = 0
            for k in range(wi + 1, W - 1):
                if is_sil_w[k]:
                    break
                if w_types[k] == "CONTENT":
                    next_c = k - wi
                    break
            prev_c = 0
            for k in range(wi - 1, 0, -1):
                if is_sil_w[k]:
                    break
                if w_types[k] == "CONTENT":
                    prev_c = wi - k
                    break
            scalars = [c_before, sil_before, w_before, c_after, sil_after, w_after,
                       n_syl0, n_syl1, n_syl2, next_c, prev_c]
        word_x[wi, 0, 94:105] = _sigmoid(np.array(scalars, dtype=np.float32))

    # 3. Syllable [S, 1, 68] (phrase-scoped scalars matching SyllableFeature @0x65ddc0)
    syl_x = np.zeros((S, 1, 68), dtype=np.float32)
    syl_is_sil = [flat_syls[s][0] == ["sil"] for s in range(S)]
    syl_is_stressed = [flat_syls[s][1] == 101 and not syl_is_sil[s] for s in range(S)]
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

        if syl_is_sil[si]:
            rest = [0, 0, 0, 0, 0, 0, 0, 0]
        else:
            st_before = s_before = 0
            nxt_st = prv_st = 0
            for j in range(si - 1, 0, -1):
                if syl_is_sil[j]:
                    break
                s_before += 1
                if syl_is_stressed[j]:
                    st_before += 1
                    if prv_st == 0:
                        prv_st = si - j
            st_after = s_after = 0
            for j in range(si + 1, S - 1):
                if syl_is_sil[j]:
                    break
                s_after += 1
                if syl_is_stressed[j]:
                    st_after += 1
                    if nxt_st == 0:
                        nxt_st = j - si
            rest = [st_before, s_before, pos_w, st_after, s_after, n_sw - 1 - pos_w, nxt_st, prv_st]
        syl_x[si, 0, 60:68] = _sigmoid(np.array(rest, dtype=np.float32))

    # 4. Phoneme [P, 1, 223]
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
                           sr: int = 24000, file=sys.stdout):
    n_fft = 1024
    half = n_fft // 2 + 1
    freqs_hz = np.linspace(0.0, sr * 0.5, half)
    w_tilde = math.pi * np.log1p(freqs_hz / 700.0) / math.log1p((sr * 0.5) / 700.0)
    m_idx = np.arange(40, dtype=np.float64)[None, :]
    basis = np.exp(-1j * w_tilde[:, None] * m_idx)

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
# Vocaine-Aligned Harmonic + Aperiodic MCEP Vocoder (24 kHz, Mel Warp)
# ---------------------------------------------------------------------------
class AdaptiveDynamicRangeCompression:
    """Exact port of speech::patts::AdaptiveDynamicRangeCompression (@0x695df0..0x696050)."""
    def __init__(self, target_gain: float, sr: float = 24000.0):
        knee_db = float(np.interp(target_gain, [1.0, 2.0, 3.0, 4.0, 5.0], [-8.0, -8.0, -8.5, -9.0, -10.0]))
        self.thresh = math.log(32767.0) + (math.log(10.0) / 20.0) * knee_db
        self.attack = math.exp(-1.0 / (0.001 * sr))
        self.release = math.exp(-1.0 / (0.015 * sr))
        self.slope = -6.0 / 7.0
        self.env = 0.0
        self.gain = 1.0

    def process(self, buf: np.ndarray) -> np.ndarray:
        out = np.empty_like(buf)
        env, gain = self.env, self.gain
        atk, rel, thr, slp = self.attack, self.release, self.thresh, self.slope
        for idx, x in enumerate(buf):
            ax = max(abs(float(x)), 0.032767)
            over = max(math.log(ax) - thr, 0.0)
            target = slp * over
            coef = atk if env < target else rel
            env_new = coef * env + (1.0 - coef) * target
            gain *= math.exp(env_new - env)
            env = env_new
            y = float(x) * gain
            out[idx] = -32767.0 if y < -32767.0 else (32767.0 if y > 32767.0 else y)
        self.env, self.gain = env, gain
        return out


def vocode_mcep_bap(frames: np.ndarray, sr: int = 24000, hop_sec: float = 0.005,
                    output_gain: float = 1.0, trim_start_sec: float = 0.015,
                    pf_beta: float = 0.221581, max_voiced_hz: float = 7000.0,
                    bap_scale: float = 1.0, vuv_thresh: float = 0.0,
                    unvoiced_db: float = -6.0, use_drc: bool = True,
                    mute_silences: bool = True, normalize: bool = True,
                    return_raw: bool = False) -> np.ndarray:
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

    band_centers_hz = np.array([250.0, 850.0, 1700.0, 2850.0, 4350.0, 6350.0, 9500.0])

    voiced = vuv > vuv_thresh
    f0_arr = np.where(voiced, np.clip(np.exp(log_f0), 55.0, 480.0), 0.0)
    unvoiced_mult = 10.0 ** (unvoiced_db / 20.0)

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

        if not voiced[t]:
            mag *= unvoiced_mult
        if mute_silences and not voiced[t] and c[0] < 3.6:
            mag *= 0.05

        ap_spec = np.interp(freqs_hz, band_centers_hz, bap[t])
        ap_spec = np.where(freqs_hz > max_voiced_hz, 1.0, ap_spec)
        if not voiced[t]:
            ap_spec[:] = 1.0

        xn = noise_buf[s0:s0 + seg_len] * win
        Xn = np.fft.rfft(xn, n=n_fft)
        y_noise = np.fft.irfft(mag * ap_spec * Xn, n=n_fft)[:seg_len] * win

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
    if return_raw:
        return y.astype(np.float32)
    if use_drc:
        y = AdaptiveDynamicRangeCompression(output_gain, float(sr)).process(y)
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
    ap.add_argument("--no-hybrid-quant", action="store_true", help="Disable Hybrid INT8 input quantization (use pure FP32)")
    ap.add_argument("--no-drc", action="store_true", help="Disable AdaptiveDynamicRangeCompression")
    ap.add_argument("--no-normalize", action="store_true", help="Disable peak normalization (output 16-bit Vocaine scale)")
    ap.add_argument("--no-mute-silences", action="store_true")
    ap.add_argument("--no-sb-split", action="store_true", help="Disable SBM0 multi-sentence boundary splitting")
    ap.add_argument("--no-affix", action="store_true", help="Disable affixes_en_us_android.far morphological suffix rules")
    ap.add_argument("--no-g2p", action="store_true", help="Disable native G2P FST for OOV words")
    ap.add_argument("--debug-frontend", action="store_true", help="Print homograph/variant/OOV frontend trace")
    ap.add_argument("--inspect-frames", action="store_true", help="Print frame table to stderr/log")
    ap.add_argument("--stdout", action="store_true", help="Write raw FLOAT_LE 24kHz mono PCM to stdout")
    ap.add_argument("--out", type=Path, default=Path("phase0_out.wav"))
    args = ap.parse_args()

    log = sys.stderr if args.stdout else sys.stdout

    model = BurdockModel(args.pack_dir, args.burdock_dir)
    gain = model.speakers.get(args.speaker, 1.0)

    if args.xsampa or args.no_sb_split or model.sbm is None:
        sentences = [args.text]
    else:
        sentences = model.sbm.split(args.text)
        if args.debug_frontend and len(sentences) > 1:
            print(f"[SBM0] split into {len(sentences)} sentences: {sentences}", file=log)

    raw_chunks = []
    for s_idx, sent_txt in enumerate(sentences):
        if len(sentences) > 1 and args.debug_frontend:
            print(f"[sentence {s_idx + 1}/{len(sentences)}] {sent_txt!r}", file=log)
        words_syls = text_to_word_syllables(
            model, sent_txt, xsampa=args.xsampa,
            use_g2p=not args.no_g2p, use_affix=not args.no_affix,
            debug_log=log if args.debug_frontend else None,
        )
        phone_names, feed = build_feature_feeds(model, words_syls, speaker=args.speaker, dur_scale=args.dur_scale)
        outs = run_burdock_graph(model, feed, coarse_mode=args.coarse_mode,
                                 coarse_radius=args.coarse_radius, lstm_order=args.lstm_order,
                                 use_hybrid=not args.no_hybrid_quant)
        durs = outs[94].ravel()
        phone_frames = outs[95].ravel()
        frames = outs[190][:, 0, :]

        print(f"Utterance phonemes: {phone_names}", file=log)
        print(f"Rounded durations (s): {np.round(durs, 3).tolist()} (total={durs.sum():.3f}s)", file=log)
        if args.inspect_frames:
            inspect_predicted_frames(frames, phone_names, phone_frames, file=log)

        chunk = vocode_mcep_bap(
            frames, sr=24000, hop_sec=0.005, output_gain=gain,
            pf_beta=args.pf_beta, bap_scale=args.bap_scale, vuv_thresh=args.vuv_thresh,
            use_drc=False, mute_silences=not args.no_mute_silences,
            normalize=False, return_raw=True,
        )
        raw_chunks.append(chunk)
        if s_idx + 1 < len(sentences):
            raw_chunks.append(np.zeros(int(24000 * 0.20), dtype=np.float32))

    y = np.concatenate(raw_chunks) if len(raw_chunks) > 1 else raw_chunks[0]
    if not args.no_drc:
        y = AdaptiveDynamicRangeCompression(gain, 24000.0).process(y.astype(np.float64)).astype(np.float32)
    if not args.no_normalize and np.max(np.abs(y)) > 0:
        wav = (y / np.max(np.abs(y)) * 0.85).astype(np.float32)
    else:
        wav = np.clip(y / 32768.0, -1.0, 1.0).astype(np.float32)

    if args.stdout:
        sys.stdout.buffer.write(wav.astype("<f4").tobytes())
        sys.stdout.buffer.flush()
    else:
        write_wav(args.out, wav, sr=24000)
        print(f"Wrote {args.out} ({len(wav)/24000:.2f}s, 24kHz mono PCM)", file=log)


if __name__ == "__main__":
    main()
