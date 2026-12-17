#!/usr/bin/env python3
r"""
gtts.py - Pure-Python/NumPy Reference Pipeline for multi-language embedded Burdock TTS packs.

Supports both 16-op (en-us, es-es, hi-in) and 20-op (nl-nl, fr-fr, ja-jp)
burdock_valerian_model.tflite graphs, including SPLIT, RESHAPE, RANGE, and
CUSTOM:CUBIC_INTERPOLATE (Eigen 1D SplineFitting::Interpolate), plus English &
Dutch semiotic normalization, prefix/suffix affixes, and optional SAFT/HCM0.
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
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint")


def parse_pb(buf: bytes | memoryview):
    pos, end, out = 0, len(buf), []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 1:
            v = buf[pos:pos + 8]
            pos += 8
        elif wt == 2:
            n, pos = _read_varint(buf, pos)
            v = buf[pos:pos + n]
            pos += n
        elif wt == 5:
            v = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wt}")
        out.append((fn, wt, v))
    return out


def pb_strings(buf: bytes | memoryview) -> list[str]:
    out = []
    try:
        for _fn, wt, val in parse_pb(buf):
            if wt == 2:
                try:
                    s = bytes(val).decode("utf-8")
                    if s and all(32 <= ord(c) < 127 or c in "\n\t" for c in s):
                        out.append(s)
                except UnicodeDecodeError:
                    pass
                if len(val) >= 2:
                    out.extend(pb_strings(val))
    except Exception:
        pass
    return out


def parse_pb_groups(buf: bytes | memoryview, pos: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    out = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            out.append((fn, wt, v))
        elif wt == 1:
            v = buf[pos:pos + 8]
            pos += 8
            out.append((fn, wt, v))
        elif wt == 2:
            n, pos = _read_varint(buf, pos)
            v = buf[pos:pos + n]
            pos += n
            out.append((fn, wt, v))
        elif wt == 3:
            sub, pos = parse_pb_groups(buf, pos, end)
            out.append((fn, wt, sub))
        elif wt == 4:
            return out, pos
        elif wt == 5:
            v = buf[pos:pos + 4]
            pos += 4
            out.append((fn, wt, v))
        else:
            raise ValueError(f"Unsupported wire type {wt}")
    return out, pos


def safe_str(b: bytes | memoryview) -> str:
    try:
        return bytes(b).decode("utf-8")
    except UnicodeDecodeError:
        return bytes(b).hex()


def _rotl32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def xxh32(data: bytes, seed: int = 0) -> int:
    P1, P2, P3, P4, P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1
    n, p = len(data), 0
    if n >= 16:
        v1 = (seed + P1 + P2) & 0xFFFFFFFF
        v2 = (seed + P2) & 0xFFFFFFFF
        v3 = seed & 0xFFFFFFFF
        v4 = (seed - P1) & 0xFFFFFFFF
        while p <= n - 16:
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
    return (h32 ^ (h32 >> 16)) & 0xFFFFFFFF


def farmhash32(data: bytes) -> int:
    C1, C2 = 0xCC9E2D51, 0x1B873593

    def fmix(h: int) -> int:
        h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return (h ^ (h >> 16)) & 0xFFFFFFFF

    def mur(a: int, h: int) -> int:
        a = (_rotl32((a * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        return (_rotl32(h ^ a, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF

    def f32(off: int) -> int:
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
        a, b = n, (n * 5) & 0xFFFFFFFF
        return fmix(mur((b + f32((n >> 1) & 4)) & 0xFFFFFFFF, mur((b + f32(n - 4)) & 0xFFFFFFFF, mur((a + f32(0)) & 0xFFFFFFFF, b))))
    if n <= 24:
        mid = n >> 1
        a, d, c, f = f32(mid - 4), f32(mid), f32(n - 8), f32(n - 4)
        esi = (n + ((d * C1) & 0xFFFFFFFF)) & 0xFFFFFFFF
        eax = (_rotl32(a, 20) + f) & 0xFFFFFFFF
        r9 = (_rotl32((c * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        esi = (_rotl32(esi ^ r9, 13) * 5 + eax + 0xE6546B64) & 0xFFFFFFFF
        eax = (_rotl32(eax, 29) + c) & 0xFFFFFFFF
        r9 = (_rotl32((f32(0) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        esi = (_rotl32(esi ^ r9, 13) * 5 + eax + 0xE6546B64) & 0xFFFFFFFF
        eax = _rotl32((eax + f) & 0xFFFFFFFF, 20)
        edx = (_rotl32(esi ^ ((_rotl32((f32(4) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF), 13) * 5) & 0xFFFFFFFF
        return fmix((eax + d + edx + 0xE6546B64) & 0xFFFFFFFF)

    g0 = (n * C1) & 0xFFFFFFFF
    a0, a1, a2, a3, a4 = [(_rotl32((f32(n - off) * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF for off in (4, 8, 16, 12, 20)]
    h = (_rotl32(((_rotl32(n ^ a0, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF) ^ a2, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    g = (_rotl32(((_rotl32(g0 ^ a1, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF) ^ a3, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    f = (_rotl32((g0 + a4) & 0xFFFFFFFF, 13) + 0x71) & 0xFFFFFFFF
    p = 0
    for _ in range((n - 1) // 20):
        b0, b1, b2, b3, b4 = struct.unpack_from("<5I", data, p)
        h = (h + b0) & 0xFFFFFFFF
        g = (g + b1) & 0xFFFFFFFF
        f = (f + b2) & 0xFFFFFFFF
        t3 = (_rotl32((b3 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        h = (_rotl32(h ^ t3, 13) * 5 + b4 + 0xE6546B64) & 0xFFFFFFFF
        t2 = (_rotl32(g ^ ((_rotl32((b2 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF), 13) * 5) & 0xFFFFFFFF
        g = (b0 + t2 + 0xE6546B64) & 0xFFFFFFFF
        r11 = (b4 * C1 + b1) & 0xFFFFFFFF
        t4 = (_rotl32((r11 * C1) & 0xFFFFFFFF, 15) * C2) & 0xFFFFFFFF
        f = (_rotl32(f ^ t4, 13) * 5 + ((b3 + b0 + t2 + 0xE6546B64) & 0xFFFFFFFF) + 0xE6546B64) & 0xFFFFFFFF
        g = (g + f) & 0xFFFFFFFF
        p += 20
    eax = ((_rotl32((_rotl32(g, 21) * C1) & 0xFFFFFFFF, 15) * C1) + h) & 0xFFFFFFFF
    eax = (_rotl32(eax, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    eax = (_rotl32(eax, 15) + _rotl32((_rotl32(f, 21) * C1) & 0xFFFFFFFF, 15)) & 0xFFFFFFFF
    eax = (_rotl32((eax * C1) & 0xFFFFFFFF, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    return (_rotl32(eax, 15) * C1) & 0xFFFFFFFF


_XXH3_SEC = bytes([
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
])


def xxh3_64_u32(data: bytes) -> int:
    M64, P32_1, P64_2, P64_3 = 0xFFFFFFFFFFFFFFFF, 0x9E3779B1, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
    MX1, MX2 = 0x165667919E3779F9, 0x9FB21C651E98DF25
    n = len(data)
    if n == 0:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SEC, 48)
        h = (k0 ^ k1) & M64
        h = ((h ^ (h >> 33)) * P64_2) & M64
        h = ((h ^ (h >> 29)) * P64_3) & M64
        return (h ^ (h >> 32)) & 0xFFFFFFFF
    if n <= 3:
        k0, k1 = struct.unpack_from("<II", _XXH3_SEC, 0)
        comb = data[0] | (data[n >> 1] << 8) | (data[-1] << 16) | (n << 24)
        h = (comb ^ ((k0 ^ k1) & 0xFFFFFFFF)) & M64
        h = ((h ^ (h >> 33)) * P64_2) & M64
        h = ((h ^ (h >> 29)) * P64_3) & M64
        return (h ^ (h >> 32)) & 0xFFFFFFFF
    if n <= 8:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SEC, 8)
        i1, = struct.unpack_from("<I", data, 0)
        i2, = struct.unpack_from("<I", data, n - 4)
        keyed = ((i2 + (i1 << 32)) ^ (k0 ^ k1)) & M64
        keyed ^= ((keyed << 51) & M64) | (keyed >> 13)
        acc = ((keyed * P32_1) + (n << 1)) & M64
        acc ^= (((acc << 49) | (acc >> 15)) ^ ((acc << 24) | (acc >> 40))) & M64
        acc = (acc * MX2) & M64
        acc = ((acc ^ ((acc >> 35) + n)) * MX2) & M64
        return (acc ^ (acc >> 28)) & 0xFFFFFFFF
    if n <= 16:
        k0, k1 = struct.unpack_from("<QQ", _XXH3_SEC, 24)
        k2, k3 = struct.unpack_from("<QQ", _XXH3_SEC, 40)
        lo = (struct.unpack_from("<Q", data, 0)[0] ^ (k0 ^ k1)) & M64
        hi = (struct.unpack_from("<Q", data, n - 8)[0] ^ (k2 ^ k3)) & M64
        p = lo * hi
        acc = (n + int.from_bytes(lo.to_bytes(8, "little"), "big") + hi + ((p ^ (p >> 64)) & M64)) & M64
        acc = ((acc ^ (acc >> 37)) * MX1) & M64
        return (acc ^ (acc >> 32)) & 0xFFFFFFFF
    raise NotImplementedError("XXH3_64bits >16 bytes")


def saft_hash32(data: bytes, seed: int = 0) -> int:
    M, n, p = 0x5BD1E995, len(data), 0
    h = (seed ^ n) & 0xFFFFFFFF
    while p + 4 <= n:
        k = (struct.unpack_from("<I", data, p)[0] * M) & 0xFFFFFFFF
        k = ((k ^ (k >> 24)) * M) & 0xFFFFFFFF
        h = ((h * M) & 0xFFFFFFFF) ^ k
        p += 4
    rem = n - p
    if rem >= 3:
        h ^= data[p + 2] << 16
    if rem >= 2:
        h ^= data[p + 1] << 8
    if rem >= 1:
        h = ((h ^ data[p]) * M) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * M) & 0xFFFFFFFF
    return (h ^ (h >> 15)) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# BitVec, MARISA-Trie, Elias-Fano, ShrunkArray, SplitCompactorFst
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

        def read_vec(fsz: int, fch: str | None = None):
            nonlocal p
            nb = struct.unpack_from("<Q", buf, p)[0]
            p += 8
            st = p
            p += nb + ((-nb) & 7)
            return struct.unpack_from(f"<{nb // fsz}{fch}", buf, st) if fch else buf[st:st + nb]

        def read_bv():
            nonlocal p
            u = read_vec(8, "Q")
            sz, n1 = struct.unpack_from("<II", buf, p)
            p += 8
            read_vec(12)
            read_vec(4)
            read_vec(4)
            return BitVec(u, sz, n1)

        self.louds = read_bv()
        self.term = read_bv()
        self.link = read_bv()
        self.bases = read_vec(1)
        self.fv_units = read_vec(8, "Q")
        self.fv_vsz, self.fv_mask, _ = struct.unpack_from("<IIQ", buf, p)
        p += 16
        self.tail_buf = read_vec(1)
        self.tail_end = read_bv()
        self.next_trie = None
        if self.link.num_1s != 0 and len(self.tail_buf) == 0:
            self.next_trie = MarisaLevel(buf, p, has_header=False)
            p = self.next_trie._end
        read_vec(12)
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

    def restore_from_node(self, nid: int, out_bytes: bytearray, rev: bool = True):
        while nid != 0:
            if self.link.bit(nid):
                lid = self.bases[nid] | (self.get_extra(self.link.rank1(nid)) << 8)
                sub = bytearray()
                if self.next_trie is not None:
                    self.next_trie.restore_from_node(lid, sub, rev=False)
                else:
                    q, tlen = lid, len(self.tail_buf)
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
                out_bytes.extend(reversed(sub) if rev else sub)
            else:
                out_bytes.append(self.bases[nid])
            nid = (self.louds.select1(nid) - nid) - 1

    def key(self, key_id: int) -> bytes:
        rev = bytearray()
        self.restore_from_node(self.term.select1(key_id), rev, rev=True)
        return bytes(reversed(rev))

    def _match_node(self, nid: int, qb: bytes, qp: int) -> tuple[bool, int]:
        if self.link.bit(nid):
            lid = self.bases[nid] | (self.get_extra(self.link.rank1(nid)) << 8)
            if self.next_trie is not None:
                cur = lid
                while cur != 0:
                    ok, qp = self.next_trie._match_node(cur, qb, qp)
                    if not ok:
                        return False, qp
                    cur = (self.next_trie.louds.select1(cur) - cur) - 1
                return True, qp
            q, tlen = lid, len(self.tail_buf)
            while q < tlen:
                b = self.tail_buf[q]
                if self.tail_end.size == 0:
                    if b == 0:
                        break
                    if qp >= len(qb) or qb[qp] != b:
                        return False, qp
                    qp += 1
                else:
                    if qp >= len(qb) or qb[qp] != b:
                        return False, qp
                    qp += 1
                    if self.tail_end.bit(q):
                        break
                q += 1
            return True, qp
        if qp >= len(qb) or qb[qp] != self.bases[nid]:
            return False, qp
        return True, qp + 1

    def lookup(self, qb: bytes) -> int:
        nid, qp, ql = 0, 0, len(qb)
        while qp < ql:
            cpos, found = self.louds.select0(nid) + 1, False
            while cpos < self.louds.size and self.louds.bit(cpos):
                cid = cpos - nid - 1
                if not self.link.bit(cid):
                    if self.bases[cid] == qb[qp]:
                        nid, qp, found = cid, qp + 1, True
                        break
                else:
                    ok, nqp = self._match_node(cid, qb, qp)
                    if ok:
                        nid, qp, found = cid, nqp, True
                        break
                cpos += 1
            if not found:
                return -1
        return self.term.rank1(nid) if self.term.bit(nid) else -1


class EliasFanoDecoder:
    def __init__(self, buf: bytes | memoryview):
        p = 0
        self.ver, p = _read_varint(buf, p)
        self.flags, p = _read_varint(buf, p)
        self.size, p = _read_varint(buf, p)
        self.universe, p = _read_varint(buf, p)
        self.low_bits, p = _read_varint(buf, p)
        self.low_mask = (1 << self.low_bits) - 1
        hi_u = self.universe >> self.low_bits
        n_hi = self.size + hi_u + 1
        hi_bytes = (n_hi + 7) // 8
        lo_bytes = (self.size * self.low_bits + 7) // 8
        if self.ver == 1:
            hdr_len = (p + 3) & ~3
            s1 = ((self.size + 255) // 256) * 20 if (self.flags & 1) else 0
            s0 = ((hi_u + 256) // 256) * 20 if (self.flags & 2) else 0
            high_off = hdr_len + s1 + s0
        else:
            high_off = p
        low_off = high_off + hi_bytes
        hb = bytes(buf[high_off:high_off + hi_bytes])
        if (-len(hb)) & 7:
            hb += b"\x00" * ((-len(hb)) & 7)
        self.high_bv = BitVec(struct.unpack_from(f"<{len(hb) // 8}Q", hb, 0), n_hi, self.size)
        self.low_data = bytes(buf[low_off:low_off + lo_bytes]) + b"\x00" * 8

    def _low_at(self, idx: int) -> int:
        if self.low_bits == 0:
            return 0
        bp = idx * self.low_bits
        w = int.from_bytes(self.low_data[bp >> 3:(bp >> 3) + 8], "little")
        return (w >> (bp & 7)) & self.low_mask

    def get(self, idx: int) -> int:
        return ((self.high_bv.select1(idx) - idx) << self.low_bits) | self._low_at(idx)

    def lower_bound(self, target: int) -> int:
        if target > self.universe:
            return self.size
        hi, lo = target >> self.low_bits, target & self.low_mask
        l = 0 if hi == 0 else (self.high_bv.select0(hi - 1) - (hi - 1))
        r = self.high_bv.select0(hi) - hi
        if self.low_bits == 0:
            return l
        while l < r:
            m = (l + r) >> 1
            if self._low_at(m) < lo:
                l = m + 1
            else:
                r = m
        return l


class ShrunkArrayReader:
    def __init__(self, data_bytes: bytes | memoryview, hdr: tuple[int, int]):
        h0, h1 = hdr
        raw = bytes(data_bytes)
        if (-len(raw)) & 7:
            raw += b"\x00" * ((-len(raw)) & 7)
        self.words = struct.unpack_from(f"<{len(raw) // 8}Q", raw, 0) if raw else ()
        self.w = [h1 & 0x7F, (h1 >> 14) & 0x7F, (h1 >> 28) & 0x7F, h0 & 0x7F]
        sw3 = (h1 >> 42) & 0x7F
        self.sw = [(h1 >> 7) & 0x7F, (h1 >> 21) & 0x7F, (h1 >> 35) & 0x7F, sw3]
        sub_w1 = ((h1 >> 49) & 0x3F) + 1
        sub_w2 = ((h1 >> 55) & 0x3F) + 1
        sub_w3 = ((h0 >> 7) & 0x3F) + 1
        self.sw3_parts = (sw3, sub_w1, sub_w2, sub_w3)
        c0 = sw3
        c1 = c0 + sub_w1
        c2 = c1 + sub_w2
        c3 = c2 + sub_w3
        self.sub3_cum = (c0, c1, c2, c3)
        self.sub3_total = c3
        self.is_shared = bool((h1 >> 63) & 1)
        off0 = h0 >> 13
        off1 = off0 - (self.sw[0] << self.w[0])
        off2 = off1 - (self.sw[1] << self.w[1])
        off3 = off2 - (self.sw[2] << self.w[2])
        self.off = (off0, off1, off2, off3)

    def _read_bits(self, bp: int, width: int) -> int:
        if width <= 0:
            return 0
        w0, rem = bp >> 6, bp & 63
        val = self.words[w0] >> rem
        if ((bp + width - 1) >> 6) != w0:
            val |= self.words[w0 + 1] << (64 - rem)
        return val & ((1 << width) - 1)

    def get(self, idx: int) -> int:
        if not self.is_shared:
            val = self._read_bits(self.off[3] + idx * self.w[3], self.w[3])
            if self.sw[3] != 0:
                st, ei = val & 3, val >> 2
                return self._read_bits(self.off[3] - (ei * self.sub3_total + self.sub3_cum[st]), self.sw3_parts[st])
            return val
        blk, in_blk = idx >> 7, idx & 0x7F
        bptr = (self.off[0] >> 6) + blk * 5
        h64, h32, in32 = in_blk >> 6, (in_blk >> 5) & 1, in_blk & 31
        tw = self.words[bptr + (in_blk >> 5) + h64]
        tag = (tw >> (in32 * 2)) & 3
        summary = self.words[bptr + 2]
        base_bit = (summary >> 13) + ((summary & 0x1FFF) if h64 else 0)
        if h32 == 0:
            bit_pos = base_bit - sum(self.w[(tw >> (j * 2)) & 3] for j in range(in32, 32))
        else:
            bit_pos = base_bit + sum(self.w[(tw >> (j * 2)) & 3] for j in range(0, in32))
        val = self._read_bits(bit_pos, self.w[tag])
        if self.sw[tag] != 0:
            if tag == 3:
                st, ei = val & 3, val >> 2
                return self._read_bits(self.off[3] - (ei * self.sub3_total + self.sub3_cum[st]), self.sw3_parts[st])
            return self._read_bits(self.off[tag] - (val + 1) * self.sw[tag], self.sw[tag])
        return val


class BitmapIndex:
    def __init__(self, words: tuple[int, ...], num_bits: int):
        self.words, self.num_bits, self.pref1 = words, num_bits, [0]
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
        return self.pref1[w] + ((self.words[w] & ((1 << rem) - 1)).bit_count() if rem else 0)


class SplitCompactorFst:
    def __init__(self, buf: bytes | memoryview, base_offset: int = 0):
        self.mv, self.base_offset, p = memoryview(buf), base_offset, 0
        magic, = struct.unpack_from("<I", self.mv, p)
        p += 4
        if magic != 0x7EB2FDD6:
            raise ValueError(f"Invalid FST magic: {magic:#x}")

        def rstr() -> str:
            nonlocal p
            n, = struct.unpack_from("<i", self.mv, p)
            p += 4
            s = bytes(self.mv[p:p + n]).decode("utf-8", "replace")
            p += n
            return s

        def rsym() -> list[str]:
            nonlocal p
            assert struct.unpack_from("<i", self.mv, p)[0] == 0x7EB2FB74
            p += 4
            _ = rstr()
            _av, sz = struct.unpack_from("<qq", self.mv, p)
            p += 16
            syms, max_k = {}, -1
            for _ in range(sz):
                s = rstr()
                k, = struct.unpack_from("<q", self.mv, p)
                p += 8
                syms[k] = s
                if k > max_k:
                    max_k = k
            arr = [""] * (max_k + 1)
            for k, s in syms.items():
                if k >= 0:
                    arr[k] = s
            return arr

        self.fsttype, self.arctype = rstr(), rstr()
        _v, flags, _pr, self.start, self.numstates, self.numarcs = struct.unpack_from("<iiQqqq", self.mv, p)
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
            assert struct.unpack_from("<Q", self.mv, p)[0] == 0x16D557F502EE3699
            p += 8
            assert self.mv[p] == 1
            p += 1
            blen, = struct.unpack_from("<Q", self.mv, p)
            p += 8
            align(16)
            ef = EliasFanoDecoder(self.mv[p:p + blen])
            p += blen
            return ef

        def read_shrunk(use_align: bool = False) -> ShrunkArrayReader:
            nonlocal p
            if struct.unpack_from("<I", self.mv, p)[0] == 0x7EAF929D:
                p += 8
                dbytes, = struct.unpack_from("<Q", self.mv, p)
                p += 8
                hdr = struct.unpack_from("<QQ", self.mv, p)
                p += 16
                align(16)
            else:
                if use_align:
                    align(16)
                dbytes, = struct.unpack_from("<Q", self.mv, p)
                p += 8
                if use_align:
                    align(16)
                hdr = struct.unpack_from("<QQ", self.mv, p)
                p += 16
                align(16)
            rd = ShrunkArrayReader(self.mv[p:p + dbytes], hdr)
            p += dbytes
            return rd

        assert struct.unpack_from("<Q", self.mv, p)[0] == 0x4796B2B78B0D308F
        p += 8
        assert self.mv[p] == 1
        p += 1
        self.state_offsets = read_ef()

        assert struct.unpack_from("<Q", self.mv, p)[0] == 0x9E5B8DF1C6648FB9
        p += 8
        assert self.mv[p] == 1
        p += 1
        self.ilabel_sr = read_shrunk(align16)
        has_ol = bool(self.mv[p])
        p += 1
        self.olabel_sr = read_shrunk(align16) if has_ol else None
        has_w = bool(self.mv[p])
        p += 1
        self.weight_sr = read_shrunk(align16) if has_w else None
        has_ns = bool(self.mv[p])
        p += 1
        self.ns_opt_sr = read_shrunk(align16) if has_ns else None

        assert struct.unpack_from("<Q", self.mv, p)[0] == 0x4D8F865B47CA9D59
        p += 8
        assert self.mv[p] == 1
        p += 1
        bv_nb, bv_nw = struct.unpack_from("<QQ", self.mv, p)
        p += 16
        self.arc_bitmap = BitmapIndex(struct.unpack_from(f"<{bv_nw}Q", self.mv, p), bv_nb)
        p += bv_nw * 8
        self.nextstate_sr = read_shrunk(align16)

        assert struct.unpack_from("<Q", self.mv, p)[0] == 0x98E81451B76657C4
        p += 8
        assert self.mv[p] == 1
        p += 1
        self.final_states = read_ef()
        has_fw = bool(self.mv[p])
        p += 1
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
        return struct.unpack("<e", struct.pack("<H", u16))[0]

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
        s, e = self.state_offsets.get(state), self.state_offsets.get(state + 1)
        out = []
        for a in range(s, e):
            il = self.ilabel_sr.get(a)
            ol = self.olabel_sr.get(a) if self.olabel_sr else il
            w = self._bin16_to_float(self.weight_sr.get(a)) if self.weight_sr else 0.0
            r1 = self.arc_bitmap.rank1(a)
            ns = (r1 + 1) if self.arc_bitmap.bit(a) else self.nextstate_sr.get(a - r1)
            out.append((il, ol, w, ns))
        self._arc_cache[state] = out
        return out


def read_stlist_far(path: Path, skip_vector: bool = False) -> dict[str, SplitCompactorFst]:
    raw = path.read_bytes()
    mv = memoryview(raw)
    magic, ver = struct.unpack_from("<II", mv, 0)
    if magic != 0x7EB2F35C or ver != 1:
        raise ValueError(f"Unsupported FAR in {path}: {magic:#x} v{ver}")
    n_ent, = struct.unpack_from("<Q", mv, len(raw) - 8)
    toc = len(raw) - 8 - n_ent * 8
    offs = struct.unpack_from(f"<{n_ent}Q", mv, toc)
    out = {}
    for idx, off in enumerate(offs):
        end = offs[idx + 1] if idx + 1 < n_ent else toc
        kl, = struct.unpack_from("<i", mv, off)
        key = bytes(mv[off + 4:off + 4 + kl]).decode("utf-8")
        foff = off + 4 + kl
        n1, = struct.unpack_from("<i", mv, foff + 4)
        ftype = bytes(mv[foff + 8:foff + 8 + n1]).decode("utf-8", "replace")
        if skip_vector and "split_compactor" not in ftype:
            continue
        if ftype == "grm_split_compact_ilabel_lookahead":
            p = foff + 8 + n1
            n2, = struct.unpack_from("<i", mv, p)
            inner_off = p + 4 + n2 + 44
            out[key] = SplitCompactorFst(mv[inner_off:end], base_offset=inner_off)
        elif "split_compactor" in ftype:
            out[key] = SplitCompactorFst(mv[foff:end], base_offset=foff)
    return out


def fst_compose_shortest(fst: SplitCompactorFst, inp_bytes: bytes, max_pops: int = 30000) -> str | None:
    n = len(inp_bytes)
    pq: list[tuple[float, int, int, bytearray]] = [(0.0, 0, fst.start, bytearray())]
    best: dict[tuple[int, int], float] = {(0, fst.start): 0.0}
    pops = 0
    while pq and pops < max_pops:
        pops += 1
        cost, pos, st, obuf = heapq.heappop(pq)
        if pos == n:
            fw = fst.final_weight(st)
            if not math.isinf(fw):
                tot = cost + fw
                if not pq or tot <= pq[0][0] + 1e-6:
                    return bytes(obuf).decode("utf-8", errors="replace")
                heapq.heappush(pq, (tot, n + 1, -1, obuf))
                continue
        if pos == n + 1:
            return bytes(obuf).decode("utf-8", errors="replace")
        if cost > best.get((pos, st), float("inf")) + 1e-9:
            continue
        b_cur = inp_bytes[pos] if pos < n else -1
        for il, ol, w, ns in fst.arcs(st):
            if il == 0:
                npos = pos
            elif il == b_cur:
                npos = pos + 1
            else:
                continue
            nc = cost + w
            key = (npos, ns)
            if nc < best.get(key, float("inf")) - 1e-9:
                best[key] = nc
                nob = bytearray(obuf)
                if 0 < ol < 256:
                    nob.append(ol)
                heapq.heappush(pq, (nc, npos, ns, nob))
    return None


# ---------------------------------------------------------------------------
# FlatBuffer Helpers, Hamlex, & MaxEnt Classifiers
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
    return buf[vec_off + 4:vec_off + 4 + struct.unpack_from("<I", buf, vec_off)[0]]


def _fb_u8(buf: memoryview, tbl: int, slots, idx: int, default: int = 0) -> int:
    return buf[tbl + slots[idx]] if (idx < len(slots) and slots[idx] != 0) else default


def _fb_str(buf: memoryview, str_off: int) -> str:
    n, = struct.unpack_from("<I", buf, str_off)
    return bytes(buf[str_off + 4:str_off + 4 + n]).decode("utf-8", errors="replace")


class HamlexLexicon:
    def __init__(self, path: Path):
        self.raw = path.read_bytes()
        mv = memoryview(self.raw)
        root, = struct.unpack_from("<I", mv, 0)
        rs = _fb_slots(mv, root)
        self.lang = _fb_str(mv, _fb_uoff(mv, root, rs[0])).lower() if rs and rs[0] else "en"
        f2 = _fb_uoff(mv, root, rs[2])
        f2s = _fb_slots(mv, f2)
        self.words_trie = MarisaLevel(mv, _fb_uoff(mv, f2, f2s[0]) + 4)
        self.entries_data = _fb_vec(mv, _fb_uoff(mv, f2, f2s[1]))
        self.ef_offsets = EliasFanoDecoder(_fb_vec(mv, _fb_uoff(mv, f2, f2s[2])))
        f3 = _fb_uoff(mv, root, rs[3])
        f3s = _fb_slots(mv, f3)
        self.prons_trie = MarisaLevel(mv, _fb_uoff(mv, f3, f3s[0]) + 4)
        sym_tbl = _fb_uoff(mv, f3, f3s[1])
        syms_s = _fb_slots(mv, sym_tbl)
        so_off = _fb_uoff(mv, sym_tbl, syms_s[0])
        n_so = struct.unpack_from("<I", mv, so_off)[0]
        soffs = struct.unpack_from(f"<{n_so}H", mv, so_off + 4)
        sbuf = bytes(_fb_vec(mv, _fb_uoff(mv, sym_tbl, syms_s[1])))
        self.syms = [sbuf[soffs[i]:soffs[i + 1]].decode("utf-8") for i in range(len(soffs) - 1)]
        sa_tbl = _fb_uoff(mv, f3, f3s[2])
        sas = _fb_slots(mv, sa_tbl)
        self.word_to_pron = ShrunkArrayReader(
            _fb_vec(mv, _fb_uoff(mv, sa_tbl, sas[1])),
            struct.unpack_from("<QQ", mv, sa_tbl + sas[0]),
        )
        self.labels_trie = MarisaLevel(mv, _fb_uoff(mv, root, rs[5]) + 4)
        self.labels = [self.labels_trie.key(i).decode("utf-8") for i in range(self.labels_trie.term.num_1s)]

    def _entry_slice(self, idx: int) -> bytes:
        if idx + 1 >= self.ef_offsets.size:
            return b""
        return bytes(self.entries_data[self.ef_offsets.get(idx):self.ef_offsets.get(idx + 1)])

    def _decode_entry_subs(self, idx: int, seen=None) -> list[dict]:
        seen = set() if seen is None else seen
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
                d["syntax"] = sl[pos]
                pos += 1
            if mask & 16 and pos < len(sl):
                d["lang"] = sl[pos]
                pos += 1
            if mask & 32:
                d["is_phrase"] = True
                subs.append(d)
                break
            subs.append(d)
        return subs

    def _parse_pron_bytes(self, raw_p: bytes) -> list[list[tuple[list[str], int]]]:
        lists_out = []
        for lst_b in raw_p.split(b"\x00"):
            vars_out = []
            for var_b in lst_b.split(b"\x01"):
                syls = []
                for syl_b in var_b.split(b"\x03"):
                    if not syl_b:
                        continue
                    phs, st = [], 100
                    for x in syl_b:
                        idx = x - 3
                        if idx < 0 or idx >= len(self.syms):
                            continue
                        sym = self.syms[idx]
                        if sym == ".":
                            continue
                        if sym.endswith('"'):
                            st = 101
                            sym = sym[:-1]
                        elif sym.endswith("%"):
                            if st != 101:
                                st = 102
                            sym = sym[:-1]
                        elif sym.endswith("-"):
                            sym = sym[:-1]
                        phs.append(sym)
                    if phs:
                        syls.append((phs, st))
                if syls:
                    vars_out.append(syls)
            if vars_out:
                lists_out.append(vars_out)
        return lists_out

    def _get_word_lists(self, wid: int, subs: list[dict] | None = None):
        pid = self.word_to_pron.get(wid)
        if pid >= self.prons_trie.term.num_1s and subs:
            for s in subs:
                if "ref" in s:
                    pid = self.word_to_pron.get(s["ref"][0])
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
        res = self.lookup(word)
        if res is None:
            return None
        if not canonical_id:
            return res["lists"][0], res["subs"][0] if res["subs"] else {}
        cands = [(canonical_id, "")]
        pos = canonical_id.rfind("_")
        while pos > 0:
            cands.append((canonical_id[:pos], canonical_id[pos + 1:]))
            pos = canonical_id.rfind("_", 0, pos)
        subs = [s for s in res["subs"] if not s.get("is_phrase")]
        lists = res["lists"]
        for cand_sp, lbl in cands:
            if cand_sp.lower() != word.lower():
                continue
            for idx, sub in enumerate(subs):
                slbls = sub.get("labels", [])
                if (lbl == "" and not slbls) or (lbl != "" and lbl in slbls):
                    if sub.get("mask", 0) & 1 and "ref" in sub:
                        r_lists = self._get_word_lists(sub["ref"][0])
                        if r_lists:
                            return r_lists[min(sub["ref"][1], len(r_lists) - 1)], sub
                    if idx < len(lists):
                        return lists[idx], sub
            if lbl == "" and lists:
                return lists[0], subs[0] if subs else {}
        return lists[0], subs[0] if subs else {}


class FeatureIndexer:
    def __init__(self, mv: memoryview, tbl: int):
        slots = _fb_slots(mv, tbl)
        self.ef = EliasFanoDecoder(_fb_vec(mv, _fb_uoff(mv, tbl, slots[0])))
        self.encoding_type = _fb_u8(mv, tbl, slots, 1, 1)
        self.hash_type = _fb_u8(mv, tbl, slots, 3, 0)
        wt = _fb_uoff(mv, tbl, slots[2])
        wts = _fb_slots(mv, wt)
        w0 = _fb_uoff(mv, wt, wts[0])
        n_w = struct.unpack_from("<I", mv, w0)[0]
        self.weights = np.frombuffer(mv[w0 + 4:w0 + 4 + n_w * 4], dtype=np.float32)
        self.indices = None
        if self.encoding_type in (2, 3) and len(wts) > 1 and wts[1]:
            iv = _fb_uoff(mv, wt, wts[1])
            ni = struct.unpack_from("<I", mv, iv)[0]
            dt, bpe = (np.uint8, 1) if self.encoding_type == 2 else (np.uint16, 2)
            self.indices = np.frombuffer(mv[iv + 4:iv + 4 + ni * bpe], dtype=dt)

    def _hash_u32(self, key: str) -> int:
        b = key.encode("utf-8")
        if self.hash_type == 1:
            return xxh32(b, 0)
        if self.hash_type == 2:
            return xxh3_64_u32(b)
        return farmhash32(b)

    def id_from_fingerprint(self, fp: int) -> int:
        pos = self.ef.lower_bound(fp)
        return pos if (pos < self.ef.size and self.ef.get(pos) == fp) else -1

    def dot_keys(self, keys: list[str]) -> float:
        acc = 0.0
        for k in keys:
            fid = self.id_from_fingerprint(self._hash_u32(k))
            if fid >= 0:
                acc += float(self.weights[fid] if self.indices is None else self.weights[int(self.indices[fid])])
        return acc


class MaxEntClassifier:
    def __init__(self, buf: bytes):
        self.raw = buf
        mv = memoryview(self.raw)
        idx = self.raw.find(b"ME00")
        if idx < 4:
            raise ValueError("Missing ME00")
        me = mv[idx - 4:]
        root, = struct.unpack_from("<I", me, 0)
        slots = _fb_slots(me, root)
        self.trie = MarisaLevel(me, _fb_uoff(me, root, slots[0]) + 4)
        self._me = me
        self._mvec = _fb_uoff(me, root, slots[1])
        self._cnt, = struct.unpack_from("<I", me, self._mvec)
        self._models = {}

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
            self._models[mid] = (classes, FeatureIndexer(self._me, _fb_uoff(self._me, off, slots[1])))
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
            return classes[0] if fi.dot_keys([""] + joined) > 0.0 else classes[1]
        best_c, best_s = 0, float("-inf")
        for c in range(nc):
            pref = f"{c}:"
            s = fi.dot_keys([pref] + [pref + j for j in joined])
            if s >= best_s:
                best_s, best_c = s, c
        return classes[best_c]


def _utf8_cap_type(s: str) -> str | None:
    lt = [c for c in s if c.isalpha()]
    if not lt:
        return None
    if all(c.isupper() for c in lt):
        return "upper"
    if lt[0].isupper() and all(c.islower() for c in lt[1:]):
        return "first"
    return "mixed" if any(c.isupper() for c in lt) else None


class HomographClassifier:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        cfg = _fb_uoff(mv, root, _fb_slots(mv, root)[0])
        cs = _fb_slots(mv, cfg)
        self.use_ctx = bool(_fb_u8(mv, cfg, cs, 1, 1))
        self.use_cap = bool(_fb_u8(mv, cfg, cs, 2, 1))
        self.use_pos = bool(_fb_u8(mv, cfg, cs, 3, 0))
        self.use_cpos = bool(_fb_u8(mv, cfg, cs, 4, 0))
        self.use_foc = bool(_fb_u8(mv, cfg, cs, 5, 0))
        self.me = MaxEntClassifier(raw)

    def resolve(self, idx: int, rtoks: list[str], ltoks: list[str], pos_tags: list[str] | None = None) -> str | None:
        w = ltoks[idx]
        if not self.me.has_key(w):
            return None

        def ta(i: int) -> str:
            return ltoks[i] if 0 <= i < len(ltoks) else ""

        def pa(i: int) -> str:
            return pos_tags[i] if (pos_tags and 0 <= i < len(pos_tags)) else ""

        feats = [[("W", w)]] if self.use_foc else []
        if self.use_ctx:
            wl1, wl2, wr1, wr2 = ta(idx - 1), ta(idx - 2), ta(idx + 1), ta(idx + 2)
            feats.extend([
                [("WL1", wl1)], [("WL2", wl2)], [("WL2", wl2), ("WL1", wl1)],
                [("WR1", wr1)], [("WR2", wr2)], [("WR1", wr1), ("WR2", wr2)],
                [("WL1", wl1), ("WR1", wr1)],
            ])
        if self.use_cap:
            cap = _utf8_cap_type(rtoks[idx])
            if cap is not None:
                feats.append([("C", cap)])
        if self.use_pos:
            feats.append([("T", pa(idx))])
        if self.use_cpos:
            tl1, tl2, tr1, tr2 = pa(idx - 1), pa(idx - 2), pa(idx + 1), pa(idx + 2)
            feats.extend([
                [("TL1", tl1)], [("TL2", tl2)], [("TL2", tl2), ("TL1", tl1)],
                [("TR1", tr1)], [("TR2", tr2)], [("TR1", tr1), ("TR2", tr2)],
                [("TL1", tl1), ("TR1", tr1)],
            ])
        return self.me.classify(w, feats)


class VariantSelector:
    def __init__(self, vsm_path: Path, ovr_path: Path | None = None):
        raw = vsm_path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        cfg = _fb_uoff(mv, root, _fb_slots(mv, root)[0])
        cs = _fb_slots(mv, cfg)
        self.use_syl = bool(_fb_u8(mv, cfg, cs, 1, 1))
        self.use_syn = bool(_fb_u8(mv, cfg, cs, 2, 1))
        self.use_wctx = bool(_fb_u8(mv, cfg, cs, 3, 0))
        self.use_s0 = bool(_fb_u8(mv, cfg, cs, 4, 0))
        self.use_s1 = bool(_fb_u8(mv, cfg, cs, 5, 0))
        self.me = MaxEntClassifier(raw)
        self.overrides = defaultdict(list)
        if ovr_path and ovr_path.exists() and ovr_path.stat().st_size > 0:
            for fn, wt, val in parse_pb(ovr_path.read_bytes()):
                if fn == 1 and wt == 2:
                    r = {"next_word": None, "prev_word": None, "variant": 0}
                    for sf, swt, sv in parse_pb(val):
                        if sf == 1 and swt == 2:
                            r["word"] = safe_str(sv)
                        elif sf == 2 and swt == 2:
                            for _ef, ewt, ev in parse_pb(sv):
                                if ewt == 2:
                                    for rf, _, rv in parse_pb(ev):
                                        if rf == 1 and "." in (vs := safe_str(rv)):
                                            r["variant"] = int(vs.rsplit(".", 1)[1])
                        elif sf == 6 and swt == 2:
                            r["next_word"] = safe_str(sv)
                        elif sf == 7 and swt == 2:
                            r["prev_word"] = safe_str(sv)
                    if "word" in r:
                        self.overrides[r["word"]].append(r)

    @staticmethod
    def _syl_str(phs: list[str], st: int) -> str:
        return " ".join(
            (p + '"' if st == 101 else p + "%") if (st in (101, 102) and any(c in p for c in "{AEIOUVa29")) else p
            for p in phs
        )

    def select(self, word_id: str, word_idx: int, all_words, phonology: dict, syntax_tag: str = "") -> int | None:
        wb = word_id.split("_", 1)[0]
        pw = all_words[word_idx - 1][0] if word_idx > 0 else ""
        nw = all_words[word_idx + 1][0] if word_idx + 1 < len(all_words) else ""
        for k in (word_id, wb):
            for r in self.overrides.get(k, ()):
                if (not r["next_word"] or r["next_word"] == nw) and (not r["prev_word"] or r["prev_word"] == pw):
                    if r["next_word"] or r["prev_word"]:
                        return r["variant"]
        q = word_id if self.me.has_key(word_id) else (wb if self.me.has_key(wb) else None)
        if q is None:
            return None
        flat_syls, wfirst = [], {}
        for wi, (_, syls) in enumerate(all_words):
            wfirst[wi] = len(flat_syls)
            for phs, st in syls:
                flat_syls.append((phs, st, wi))
        si = wfirst[word_idx]
        if si <= 0 or si >= len(flat_syls) - 1:
            return None
        sl_p, sl_s, _ = flat_syls[si - 1]
        sr_p, sr_s, _ = flat_syls[si + 1]
        ph_l, ph_r = sl_p[-1], sr_p[0]
        feats = []
        sl_str, sr_str = self._syl_str(sl_p, sl_s), self._syl_str(sr_p, sr_s)
        if self.use_syl and len(sl_p) >= 3:
            feats.extend([[("SYLLABLE-L1", sl_str)], [("SYLLABLE-R1", sr_str)]])
        if self.use_syl and (len(sl_p) >= 3 or len(sr_p) >= 3):
            feats.append([("SYLLABLE-L1", sl_str), ("SYLLABLE-R1", sr_str)])
        if ph_l != "sil":
            feats.extend([
                [("PHONEME-L1", ph_l)],
                [("PHONEME-L1-VOWEL", "yes" if phonology.get(ph_l, {}).get(10, 0) else "no")],
            ])
        if ph_r != "sil":
            feats.extend([
                [("PHONEME-R1", ph_r)],
                [("PHONEME-R1-VOWEL", "yes" if phonology.get(ph_r, {}).get(10, 0) else "no")],
            ])
        if ph_l != "sil" and ph_r != "sil":
            feats.append([("PHONEME-L1", ph_l), ("PHONEME-R1", ph_r)])
        if si == 1 and self.use_s0:
            feats.append([("S-START", "yes")])
        if si >= len(flat_syls) - 2 and self.use_s1:
            feats.append([("S-END", "yes")])
        if self.use_syn and syntax_tag:
            feats.append([("SYNTAX-TAG", syntax_tag)])
        if self.use_wctx:
            if si != 1:
                feats.append([("WORD-L1", pw)])
            if si < len(flat_syls) - 2:
                feats.append([("WORD-R1", nw)])
            if si != 1 and si < len(flat_syls) - 2:
                feats.append([("WORD-L1", pw), ("WORD-R1", nw)])
        cls = self.me.classify(q, feats)
        return int(cls.rsplit(".", 1)[1]) if (cls and "." in cls) else None


# ---------------------------------------------------------------------------
# Stage C: SAFT Portable Morphology Tagger & Non-Geo AmbiguityClassifier
# ---------------------------------------------------------------------------
class SaftMorphTagger:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        mv = memoryview(raw)
        sig = b"Memory image $5%1#o3-1x32"
        if not raw.startswith(sig):
            raise ValueError(f"Invalid SAFT MemoryImage in {path}")
        p = len(sig)
        hl, = struct.unpack_from("<I", mv, p)
        p += 4
        hdr_pb = parse_pb(mv[p:p + hl])
        p += hl
        dl, = struct.unpack_from("<I", mv, p)
        p += 4
        ds_pb = parse_pb(mv[p:p + dl])
        p += dl

        align, b_sizes = 16, []
        for fn, wt, val in hdr_pb:
            if fn == 3 and wt == 0:
                align = val
            elif fn == 4 and wt == 2:
                b_sizes.append(next((sv for sf, _, sv in parse_pb(val) if sf == 1), 0))
        bnames = {}
        for fn, wt, val in ds_pb:
            if fn == 1 and wt == 2:
                bn = next((bytes(sv).decode("utf-8", "replace") for sf, st, sv in parse_pb(val) if sf == 1 and st == 2), "")
                bid = next((ssv for sf, st, sv in parse_pb(val) if sf == 2 and st == 2 for ssf, _, ssv in parse_pb(sv) if ssf == 2), 0)
                bnames[bid] = bn
        blobs = {}
        for i, sz in enumerate(b_sizes):
            p = (p + align - 1) & ~(align - 1)
            blobs[bnames.get(i, f"b{i}")] = mv[p:p + sz]
            p += sz

        b0 = bytes(blobs["in-mem-model::morph-label-set"])
        self.labels = []
        for m in re.finditer(rb"\n\x03POS\x12", b0):
            q = m.end()
            pos_t = b0[q + 1:q + 1 + b0[q]].decode("utf-8", "replace")
            q2 = b0.find(b"\n\x04fPOS\x12", q, q + 40)
            fpos_t = b0[q2 + 8:q2 + 8 + b0[q2 + 7]].decode("utf-8", "replace") if q2 >= 0 else ""
            self.labels.append((pos_t, fpos_t))

        nmv, np_pos = blobs["in-mem-model::morpher-network"], 0
        self.emb_tables, self.hidden_w, self.hidden_b = [], [], []
        self.softmax_w, self.softmax_b = None, None
        while np_pos < len(nmv):
            tag, np_pos = _read_varint(nmv, np_pos)
            fn, wt = tag >> 3, tag & 7
            if wt == 0:
                _, np_pos = _read_varint(nmv, np_pos)
            elif wt == 1:
                np_pos += 8
            elif wt == 5:
                np_pos += 4
            elif wt == 2:
                n, np_pos = _read_varint(nmv, np_pos)
                smv = nmv[np_pos:np_pos + n]
                np_pos += n
                if fn in (1, 2, 3, 4, 5):
                    mat = self._decode_matrix(smv)
                    if fn == 1:
                        self.emb_tables.append(mat)
                    elif fn == 2:
                        self.hidden_w.append(mat)
                    elif fn == 3:
                        self.hidden_b.append(mat.ravel())
                    elif fn == 4:
                        self.softmax_w = mat
                    elif fn == 5:
                        self.softmax_b = mat.ravel()
            else:
                break

        ts_items, _ = parse_pb_groups(blobs["TASK-SPEC-#@"])
        self.task_params = {}
        for _, wt, val in ts_items:
            if wt == 3:
                d = {k: bytes(v).decode("utf-8", "replace") for k, t, v in val if t == 2}
                if 4 in d and 5 in d:
                    self.task_params[d[4]] = d[5]
        self.emb_names = self.task_params.get("brain_morph_embedding_names", "").split(";")
        self.total_concat_dim = self.hidden_w[0].shape[0] if self.hidden_w else 1172

    @staticmethod
    def _decode_matrix(mv: memoryview) -> np.ndarray:
        rows = cols = qt = 0
        rb = sb = b""
        for sf, st, sv in parse_pb(mv):
            if sf == 1 and st == 0:
                rows = sv
            elif sf == 2 and st == 0:
                cols = sv
            elif sf in (3, 7) and st == 2:
                rb = bytes(sv)
            elif sf == 4 and st == 0:
                qt = sv
            elif sf == 8 and st == 2:
                sb = bytes(sv)
        if qt == 1 and sb:
            q = np.frombuffer(rb, dtype=np.uint8).reshape(rows, cols).astype(np.float32) - 128.0
            bf16 = np.frombuffer(sb, dtype=np.uint16).astype(np.uint32) << 16
            return (q * bf16.view(np.float32).reshape(rows, 1)).astype(np.float32)
        return np.frombuffer(rb, dtype=np.float32).reshape(rows, cols).copy()

    @staticmethod
    def _cap_cat(tok: str, idx: int) -> int:
        al = [c for c in tok if c.isalpha()]
        if not al:
            return 4
        if all(c.islower() for c in al) and not any(c.isupper() for c in al):
            return 0
        if all(c.isupper() for c in al) and not any(c.islower() for c in al):
            return 1
        return 3 if idx == 0 else 2

    @staticmethod
    def _ngrams(tok: str, n: int, dim: int) -> list[int]:
        b = ("^" + tok + "$").encode("utf-8")
        if len(b) < n:
            return [saft_hash32(b, 0xBEEF) % dim]
        return [saft_hash32(b[i:i + n], 0xBEEF) % dim for i in range(len(b) - n + 1)]

    def _emb(self, tid: int, ids: list[int]) -> np.ndarray:
        t = self.emb_tables[tid]
        return t[ids[0]] if len(ids) == 1 else t[ids].sum(axis=0)

    def tag(self, tokens: list[str]) -> list[tuple[str, str]]:
        if not tokens:
            return []
        nt = len(tokens)
        ti = {name: i for i, name in enumerate(self.emb_names)}
        t_bi, t_cap, t_hw = ti.get("bigrams", 0), ti.get("cap", 1), ti.get("hashed-words32", 2)
        t_oth, t_q4, t_t3, t_wc = ti.get("other-mobile", 3), ti.get("quadgrams-4k", 4), ti.get("trigrams-2k", 5), ti.get("word-chars", 6)
        hw_z = np.zeros(self.emb_tables[t_hw].shape[1], dtype=np.float32)
        wc_z = np.zeros(self.emb_tables[t_wc].shape[1], dtype=np.float32)
        cpos = (0, 1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8, -9)
        X = np.zeros((nt, self.total_concat_dim), dtype=np.float32)
        for i, cur in enumerate(tokens):
            parts = []
            for o in (0, -1, -2, -3, -4, 1, 2, 3):
                j = i + o
                parts.append(self._emb(t_bi, self._ngrams(tokens[j], 2, 500) if 0 <= j < nt else [500]))
            for o in (0, -1, 1):
                j = i + o
                parts.append(self.emb_tables[t_cap][self._cap_cat(tokens[j], j) if 0 <= j < nt else 5])
            for o in (0, -1, -2, -3, -4, 1, 2, 3):
                j = i + o
                if 0 <= j < nt:
                    parts.append(self.emb_tables[t_hw][saft_hash32(tokens[j].encode(), 0xBEEF) % 10000])
                else:
                    parts.append(hw_z)
            qc = 1 if cur in ('"', "``", "\u201c") else (2 if cur in ("''", "\u201d") else (3 if cur in ("'", "`", "\u2018", "\u2019") else 0))
            cats = (
                1 if any("0" <= ch <= "9" for ch in cur) else 0,
                1 if any(ch in "-\u2010\u2013\u2014" for ch in cur) else 0,
                1 if (cur and all(not ch.isalnum() for ch in cur)) else 0,
                qc,
            )
            for c in cats:
                parts.append(self.emb_tables[t_oth][c])
            for o in (0, -1, -2, -3, -4, 1, 2, 3):
                j = i + o
                parts.append(self._emb(t_q4, self._ngrams(tokens[j], 4, 4000) if 0 <= j < nt else [4000]))
            for o in (0, -1, -2, -3, -4, 1, 2, 3):
                j = i + o
                parts.append(self._emb(t_t3, self._ngrams(tokens[j], 3, 2000) if 0 <= j < nt else [2000]))
            for o in (0, -1, 1, -2, 2, -3, 3):
                j = i + o
                if 0 <= j < nt:
                    cs = list(tokens[j])
                    nc = len(cs)
                    for cp in cpos:
                        ci = cp if cp >= 0 else nc + cp
                        if 0 <= ci < nc:
                            parts.append(self.emb_tables[t_wc][saft_hash32(cs[ci].encode(), 0xBEEF) % 256])
                        else:
                            parts.append(wc_z)
                else:
                    parts.extend([wc_z] * 18)
            X[i] = np.concatenate(parts)
        h = X
        for w, b in zip(self.hidden_w, self.hidden_b):
            h = np.maximum(0.0, h @ w + b)
        preds = np.argmax(h @ self.softmax_w + self.softmax_b, axis=1)
        return [self.labels[int(p)] if int(p) < len(self.labels) else ("X", "NN") for p in preds]


_FUNC_FPOS = frozenset({"DT", "IN", "CC", "TO", "PRP", "PRP$", "WDT", "WP", "WP$", "EX", "PDT", "MD", "RP", "POS"})


def fpos_to_syntax(fpos: str) -> int:
    if fpos in ("WDT", "WP", "WP$", "DT", "EX"):
        return 8
    if fpos in _FUNC_FPOS:
        return 1
    return 2


class DisambiguationClassifier:
    def __init__(self, rules_path: Path, mapping_far_path: Path | None = None):
        self.rules = defaultdict(list)
        self.mapping_fsts = read_stlist_far(mapping_far_path, skip_vector=True) if (mapping_far_path and mapping_far_path.exists()) else {}
        for fn, wt, val in parse_pb(rules_path.read_bytes()):
            if fn != 1 or wt != 2:
                continue
            r = {
                "keys": [], "target": None, "default": False, "subphrases": [],
                "next_words": [], "prev_words": [], "adj_words": [],
                "next_sem": [], "prev_sem": [], "sent_init": False, "sent_final": False,
                "case_names": [], "prev_nnp": False, "next_nnp": False, "is_nnp": False,
                "pos_cats": [], "pos_tags": [], "re_name": [], "re_semi": [], "is_geo": False,
            }
            for rf, rwt, rv in parse_pb(val):
                if rf == 1 and rwt == 2:
                    r["keys"].append(safe_str(rv))
                elif rf == 2 and rwt == 2:
                    for _ef, ewt, ev in parse_pb(rv):
                        if ewt == 2:
                            for sf, swt, sv in parse_pb(ev):
                                if sf == 1 and swt == 2:
                                    r["target"] = ("grammar", safe_str(sv))
                                elif sf == 2 and swt == 2:
                                    r["target"] = ("word_id", safe_str(sv))
                elif rf == 4 and rwt == 0:
                    r["default"] = bool(rv)
                elif rf == 5 and rwt == 2:
                    for sf, swt, sv in parse_pb(rv):
                        if sf == 1 and swt == 2:
                            r["subphrases"].append(safe_str(sv).lower().split())
                elif rf == 6 and rwt == 2:
                    r["next_words"].append(safe_str(rv))
                elif rf == 7 and rwt == 2:
                    r["prev_words"].append(safe_str(rv))
                elif rf == 8 and rwt == 2:
                    r["adj_words"].append(safe_str(rv))
                elif rf == 9 and rwt == 2:
                    r["next_sem"].append(safe_str(rv))
                elif rf == 10 and rwt == 2:
                    r["prev_sem"].append(safe_str(rv))
                elif rf == 13 and rwt == 0:
                    r["sent_init"] = bool(rv)
                elif rf == 14 and rwt == 0:
                    r["sent_final"] = bool(rv)
                elif rf == 16 and rwt == 2:
                    r["case_names"].append(safe_str(rv))
                elif rf == 17 and rwt == 0:
                    r["prev_nnp"] = bool(rv)
                elif rf == 18 and rwt == 0:
                    r["next_nnp"] = bool(rv)
                elif rf == 19 and rwt == 2:
                    r["pos_cats"].append(safe_str(rv))
                elif rf in (20, 21):
                    r["is_geo"] = True
                elif rf == 25 and rwt == 2:
                    r["re_name"].append(safe_str(rv))
                elif rf == 26 and rwt == 2:
                    r["re_semi"].append(safe_str(rv))
                elif rf == 27 and rwt == 0:
                    r["is_nnp"] = bool(rv)
                elif rf == 29 and rwt == 2:
                    r["pos_tags"].append(safe_str(rv))
            if not r["is_geo"] and r["target"] is not None:
                for k in r["keys"]:
                    self.rules[k.lower()].append(r)

    @staticmethod
    def _match_regex(pat: str, utt_str: str, focus_tok: str) -> bool:
        fl = re.IGNORECASE if "(?i:)" in pat else 0
        p = re.sub(r"<[^>]+>", re.escape(focus_tok), pat.replace("(?i:)", "")).replace(r"\z", r"\Z")
        try:
            return re.search(p, utt_str, fl) is not None
        except re.error:
            return False

    def resolve(self, idx: int, rtoks: list[str], ltoks: list[str], sem_cls: list[str],
                saft_tags: list[tuple[str, str]], hcm) -> tuple[str, str] | None:
        key = ltoks[idx]
        cands = self.rules.get(key, [])
        if cands:
            pw = ltoks[idx - 1] if idx > 0 else ""
            nw = ltoks[idx + 1] if idx + 1 < len(ltoks) else ""
            ps = sem_cls[idx - 1] if idx > 0 else ""
            ns = sem_cls[idx + 1] if idx + 1 < len(sem_cls) else ""
            pcat, fpos = saft_tags[idx] if idx < len(saft_tags) else ("", "")
            p_nnp = idx > 0 and saft_tags[idx - 1][1] in ("NNP", "NNPS")
            n_nnp = idx + 1 < len(saft_tags) and saft_tags[idx + 1][1] in ("NNP", "NNPS")
            ul, ur = " ".join(ltoks), " ".join(rtoks)
            for r in cands:
                for phr in r["subphrases"]:
                    pl = len(phr)
                    for s in range(max(0, idx - pl + 1), min(len(ltoks) - pl + 1, idx + 1)):
                        if ltoks[s:s + pl] == phr:
                            return r["target"]
            for r in cands:
                if (ns and ns in r["next_sem"]) or (ps and ps in r["prev_sem"]):
                    return r["target"]
            for r in cands:
                if (nw and nw in r["next_words"]) or (pw and pw in r["prev_words"]):
                    return r["target"]
                if r["adj_words"] and (pw in r["adj_words"] or nw in r["adj_words"]):
                    return r["target"]
            for r in cands:
                if (r["sent_init"] and idx == 0) or (r["sent_final"] and idx == len(ltoks) - 1):
                    return r["target"]
            for r in cands:
                if (r["prev_nnp"] and p_nnp) or (r["next_nnp"] and n_nnp):
                    return r["target"]
            for r in cands:
                if rtoks[idx] in r["case_names"]:
                    return r["target"]
            for r in cands:
                if pcat and pcat in r["pos_cats"]:
                    return r["target"]
            for r in cands:
                if fpos and fpos in r["pos_tags"]:
                    return r["target"]
            for r in cands:
                if any(self._match_regex(pat, ul, key) for pat in r["re_name"]):
                    return r["target"]
                if any(self._match_regex(pat, ur, rtoks[idx]) for pat in r["re_semi"]):
                    return r["target"]
            for r in cands:
                if r["is_nnp"] and fpos in ("NNP", "NNPS"):
                    return r["target"]
        if hcm is not None:
            ml = hcm.resolve(idx, rtoks, ltoks, pos_tags=[t[1] for t in saft_tags])
            if ml is not None:
                return ("word_id", ml)
        return next((r["target"] for r in cands if r["default"]), None)


# ---------------------------------------------------------------------------
# Stage D: RegexpRewriter, RomanNumeralClassifier, LettuceModel, Verbalizer
# ---------------------------------------------------------------------------
def _posix_re(pat: str) -> str:
    return (
        pat.replace("[[:alpha:]]", "[A-Za-z\u00C0-\u024F]")
        .replace("[[:^alpha:]]", "[^A-Za-z\u00C0-\u024F]")
        .replace("[[:word:]]", "[A-Za-z0-9_\u00C0-\u024F]")
        .replace("[[:digit:]]", "[0-9]")
        .replace("[[:digit]]", "[0-9]")
        .replace("[[:upper:]]", "[A-Z\u00C0-\u00DE]")
        .replace("[[:lower:]]", "[a-z\u00DF-\u024F]")
        .replace("[[:punct:]]", r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""")
        .replace(r"\pL", "[A-Za-z\u00C0-\u024F]")
        .replace(r"\PL", "[^A-Za-z\u00C0-\u024F]")
        .replace(r"\pN", "[0-9]")
        .replace(r"\pP", r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~\u2014\u2026]""")
        .replace(r"\z", r"\Z")
    )


class RegexpRewriter:
    def __init__(self, pb_paths: list[Path], punct_map: dict[str, str]):
        self.punct_map = punct_map
        self.maps, self.helpers, self.skip_pats, self.rules = {}, {}, [], []
        for pb_path in pb_paths:
            if not (pb_path and pb_path.exists()):
                continue
            for fn, wt, val in parse_pb(pb_path.read_bytes()):
                if fn == 2 and wt == 2:
                    mname, pairs = "", {}
                    for k, t, v in parse_pb(val):
                        if k == 1 and t == 2:
                            mname = safe_str(v)
                        elif k == 2 and t == 2:
                            d = {sk: safe_str(sv) for sk, st, sv in parse_pb(v) if st == 2}
                            if 1 in d and 2 in d:
                                pairs[d[1]] = d[2]
                    if mname:
                        self.maps[mname] = pairs
                elif fn == 3 and wt == 2:
                    d = {k: safe_str(v) for k, t, v in parse_pb(val) if t == 2}
                    if 7 in d and 2 in d:
                        try:
                            self.helpers[d[7]] = (re.compile(_posix_re(d[2])), d.get(4, ""))
                        except re.error:
                            pass
                elif fn == 4 and wt == 2:
                    for k, t, v in parse_pb(val):
                        if k == 1 and t == 2:
                            for sk, st, sv in parse_pb(v):
                                if sk == 2 and st == 2:
                                    d = {rk: safe_str(rv) for rk, rt, rv in parse_pb(sv) if rt == 2}
                                    try:
                                        pat_s = f"(?:{_posix_re(d.get(1, ''))})({_posix_re(d.get(2, ''))})(?:{_posix_re(d.get(3, ''))})"
                                        self.skip_pats.append(re.compile(pat_s))
                                    except re.error:
                                        pass
                        elif k == 2 and t == 2:
                            d, mrefs, has_r = {}, [], False
                            for rk, rt, rv in parse_pb(v):
                                if rt == 2 and rk in (1, 2, 3, 4):
                                    d[rk] = safe_str(rv)
                                    if rk == 4:
                                        has_r = True
                                elif rk == 6 and rt == 2:
                                    mrefs.extend(safe_str(mv) for _mk, mt, mv in parse_pb(rv) if mt == 2)
                            try:
                                pat = re.compile(f"({_posix_re(d.get(1, ''))})({_posix_re(d.get(2, ''))})({_posix_re(d.get(3, ''))})")
                                self.rules.append({"re": pat, "repl": d[4] if has_r else None, "maps": mrefs})
                            except re.error:
                                pass

    def rewrite(self, text: str) -> str:
        for k, v in self.punct_map.items():
            text = text.replace(k, v)
        if not self.rules:
            return text
        prot = [(m.start(), m.end()) for sp in self.skip_pats for m in sp.finditer(text)]
        for r in self.rules:
            if not r["re"].search(text):
                continue

            def _sub(m: re.Match, _r=r) -> str:
                if any(ps <= m.start(2) and m.end(2) <= pe for ps, pe in prot):
                    return m.group(0)
                rep = _r["repl"] if _r["repl"] is not None else m.group(2)
                if _r["repl"] is None:
                    for mn in _r["maps"]:
                        if mn in self.helpers:
                            rep = self.helpers[mn][0].sub(self.helpers[mn][1], rep)
                        elif mn in self.maps:
                            rep = self.maps[mn].get(rep, rep)
                return m.group(1) + rep + m.group(3)

            text = r["re"].sub(_sub, text)
            if prot:
                prot = [(m.start(), m.end()) for sp in self.skip_pats for m in sp.finditer(text)]
        return text


class RomanNumeralClassifier:
    _ROM_RE = re.compile(r"^[IVXLCDM]+$")
    _CARD_PREV = frozenset({
        "chapter", "part", "act", "scene", "book", "phase", "tier", "type", "level",
        "war", "grade", "henry", "king", "queen", "pope", "louis", "george", "charles",
        "edward", "john", "paul", "peter", "james", "world",
        "hoofdstuk", "deel", "akte", "wereldoorlog", "koning", "koningin", "paus", "willem",
    })
    _ORD_PREV = frozenset({
        "king", "queen", "prince", "princess", "emperor", "pope", "henry", "louis",
        "george", "charles", "edward", "elizabeth", "john", "paul", "benedict",
        "francis", "gregory", "leo", "pius", "koning", "koningin", "prins", "prinses",
        "keizer", "paus", "willem", "hendrik", "karel", "lodewijk", "beatrix", "juliana",
    })

    def __init__(self, far_path: Path | None, ctx_path: Path | None):
        self.fsts = read_stlist_far(far_path, skip_vector=True) if (far_path and far_path.exists()) else {}
        self.roman_fst = self.fsts.get("ROMAN_NUMERAL")
        self.prev_ctx, self.next_ctx = {}, {}
        if ctx_path and ctx_path.exists():
            for fn, wt, val in parse_pb(ctx_path.read_bytes()):
                if fn == 1 and wt == 2:
                    ws, rt, ph = [], 1, 0
                    for sf, swt, sv in parse_pb(val):
                        if sf in (1, 9) and swt == 2:
                            ws.append(safe_str(sv).lower())
                        elif sf == 2 and swt == 0:
                            rt = sv
                        elif sf == 5 and swt == 0:
                            ph = sv
                    for w in ws:
                        (self.next_ctx if ph == 2 else self.prev_ctx)[w] = rt

    def classify_and_decode(self, tok: str, prev_t: str, next_t: str) -> tuple[str, int] | None:
        if not self._ROM_RE.match(tok) or len(tok) > 12 or self.roman_fst is None:
            return None
        pl, nl = prev_t.lower(), next_t.lower()
        rt = self.prev_ctx.get(pl) or self.next_ctx.get(nl)
        if tok == "I" and pl not in self._CARD_PREV:
            return None
        if len(tok) == 1 and tok in ("V", "X", "L", "C", "D", "M") and rt is None:
            return None
        res = fst_compose_shortest(self.roman_fst, tok.encode("ascii"))
        if not (res and res.isdigit()):
            return None
        val = int(res)
        if not (0 < val <= 3999):
            return None
        return ("ordinal", val) if (rt == 2 or pl in self._ORD_PREV) else ("cardinal", val)


class LettuceModel:
    def __init__(self, fb_path: Path | None, params_path: Path | None):
        self.weights = np.empty(0, dtype=np.float32)
        self.ef = None
        self.extractor_configs, self.grammar_params = [], {}
        if fb_path and fb_path.exists():
            mv = memoryview(fb_path.read_bytes())
            root, = struct.unpack_from("<I", mv, 0)
            rs = _fb_slots(mv, root)
            t0 = _fb_uoff(mv, root, rs[0])
            s0 = _fb_slots(mv, t0)
            fi_v = _fb_uoff(mv, t0, s0[0])
            self.ef = EliasFanoDecoder(mv[fi_v + 4:fi_v + 4 + struct.unpack_from("<I", mv, fi_v)[0]])
            wt = _fb_uoff(mv, t0, s0[2])
            self.weights = np.frombuffer(mv[wt + 4:wt + 4 + struct.unpack_from("<I", mv, wt)[0] * 4], dtype=np.float32)
            t1_v = _fb_uoff(mv, root, rs[1])
            t1b = mv[t1_v + 4:t1_v + 4 + struct.unpack_from("<I", mv, t1_v)[0]]
            r1, = struct.unpack_from("<I", t1b, 0)
            s1 = _fb_slots(t1b, r1)
            if len(s1) > 1 and s1[1]:
                vec = _fb_uoff(t1b, r1, s1[1])
                cnt, = struct.unpack_from("<I", t1b, vec)
                for j in range(cnt):
                    eo = vec + 4 + j * 4 + struct.unpack_from("<I", t1b, vec + 4 + j * 4)[0]
                    es = _fb_slots(t1b, eo)
                    if es and es[0]:
                        self.extractor_configs.append(_fb_str(t1b, _fb_uoff(t1b, eo, es[0])))
        if params_path and params_path.exists():
            for fn, wt, val in parse_pb(params_path.read_bytes()):
                if fn == 1 and wt == 2:
                    gn = next((safe_str(sv) for sf, swt, sv in parse_pb(val) if sf == 1 and swt == 2), "")
                    if gn:
                        self.grammar_params[gn] = {"raw_bytes": len(val)}


_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD1 = [
    "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
    "seventeenth", "eighteenth", "nineteenth",
]
_ORDT = ["", "", "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth"]
_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]
_MONTHS = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december",
}
_MONTH_ABBR = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12, "january": 1, "february": 2,
    "march": 3, "april": 4, "june": 6, "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
    "januari": 1, "februari": 2, "maart": 3, "mei": 5, "juni": 6, "juli": 7,
    "augustus": 8, "oktober": 10, "mrt": 3, "okt": 10,
}

# Dutch tables
_ONES_NL = [
    "nul", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen",
    "tien", "elf", "twaalf", "dertien", "veertien", "vijftien", "zestien",
    "zeventien", "achttien", "negentien",
]
_TENS_NL = ["", "", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig"]
_SCALES_NL = [(10**12, "biljoen"), (10**9, "miljard"), (10**6, "miljoen"), (10**3, "duizend")]
_MONTHS_NL = {
    1: "januari", 2: "februari", 3: "maart", 4: "april", 5: "mei", 6: "juni",
    7: "juli", 8: "augustus", 9: "september", 10: "oktober", 11: "november", 12: "december",
}
_CURR = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "US$": ("dollar", "dollars", "cent", "cents"),
    "\u20ac": ("euro", "euros", "cent", "cents"),
    "\u00a3": ("pound", "pounds", "penny", "pence"),
    "\u00a5": ("yen", "yen", "sen", "sen"),
}
_CURR_NL = {
    "$": ("dollar", "dollar", "cent", "cent"),
    "US$": ("dollar", "dollar", "cent", "cent"),
    "\u20ac": ("euro", "euro", "cent", "cent"),
    "\u00a3": ("pond", "pond", "penny", "pence"),
    "\u00a5": ("yen", "yen", "sen", "sen"),
}
_UNITS = {
    "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"), "mg": ("milligram", "milligrams"),
    "km": ("kilometer", "kilometers"), "m": ("meter", "meters"), "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"), "mi": ("mile", "miles"), "yd": ("yard", "yards"),
    "ft": ("foot", "feet"), "in": ("inch", "inches"), "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"), "l": ("liter", "liters"),
    "ml": ("milliliter", "milliliters"), "hz": ("hertz", "hertz"), "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"), "ghz": ("gigahertz", "gigahertz"),
    "ms": ("millisecond", "milliseconds"), "s": ("second", "seconds"), "sec": ("second", "seconds"),
    "min": ("minute", "minutes"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
    "mph": ("mile per hour", "miles per hour"), "km/h": ("kilometer per hour", "kilometers per hour"),
    "kb": ("kilobyte", "kilobytes"), "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"), "tb": ("terabyte", "terabytes"),
    "\u00b0f": ("degree fahrenheit", "degrees fahrenheit"),
    "\u00b0c": ("degree celsius", "degrees celsius"),
    "\u00b0": ("degree", "degrees"), "%": ("percent", "percent"),
}
_UNITS_NL = {
    "kg": ("kilogram", "kilogram"), "g": ("gram", "gram"), "mg": ("milligram", "milligram"),
    "km": ("kilometer", "kilometer"), "m": ("meter", "meter"), "cm": ("centimeter", "centimeter"),
    "mm": ("millimeter", "millimeter"), "l": ("liter", "liter"), "ml": ("milliliter", "milliliter"),
    "hz": ("hertz", "hertz"), "khz": ("kilohertz", "kilohertz"), "mhz": ("megahertz", "megahertz"),
    "ghz": ("gigahertz", "gigahertz"), "ms": ("milliseconde", "milliseconden"),
    "s": ("seconde", "seconden"), "sec": ("seconde", "seconden"),
    "min": ("minuut", "minuten"), "uur": ("uur", "uur"),
    "km/h": ("kilometer per uur", "kilometer per uur"), "km/u": ("kilometer per uur", "kilometer per uur"),
    "kb": ("kilobyte", "kilobyte"), "mb": ("megabyte", "megabyte"),
    "gb": ("gigabyte", "gigabyte"), "tb": ("terabyte", "terabyte"),
    "\u00b0f": ("graad fahrenheit", "graden fahrenheit"),
    "\u00b0c": ("graad celsius", "graden celsius"),
    "\u00b0": ("graad", "graden"), "%": ("procent", "procent"),
}
_ABBREVS = {
    "dr.": ["doctor"], "mr.": ["mister"], "mrs.": ["missus"], "ms.": ["miz"],
    "prof.": ["professor"], "sr.": ["senior"], "jr.": ["junior"], "ave.": ["avenue"],
    "blvd.": ["boulevard"], "rd.": ["road"], "inc.": ["incorporated"], "ltd.": ["limited"],
    "corp.": ["corporation"], "vs.": ["versus"], "etc.": ["et", "cetera"],
    "approx.": ["approximately"], "dept.": ["department"], "gov.": ["governor"],
    "pres.": ["president"], "sen.": ["senator"], "rep.": ["representative"],
    "gen.": ["general"], "col.": ["colonel"], "lt.": ["lieutenant"],
    "sgt.": ["sergeant"], "capt.": ["captain"], "fig.": ["figure"],
    "vol.": ["volume"], "no.": ["number"], "e.g.": ["for", "example"],
    "i.e.": ["that", "is"], "a.m.": ["a_letter", "m_letter"],
    "p.m.": ["p_letter", "m_letter"], "am": ["a_letter", "m_letter"], "pm": ["p_letter", "m_letter"],
}
_ABBREVS_NL = {
    "dr.": ["dokter"], "mr.": ["meester"], "prof.": ["professor"], "ir.": ["ingenieur"],
    "ing.": ["ingenieur"], "drs.": ["doctorandus"], "ds.": ["dominee"],
    "nr.": ["nummer"], "no.": ["nummer"], "bv.": ["bijvoorbeeld"], "bijv.": ["bijvoorbeeld"],
    "enz.": ["enzovoort"], "ca.": ["circa"], "o.a.": ["onder", "andere"],
    "m.n.": ["met", "name"], "d.w.z.": ["dat", "wil", "zeggen"],
    "m.b.v.": ["met", "behulp", "van"], "a.u.b.": ["alstublieft"],
    "vs.": ["versus"], "fig.": ["figuur"], "blz.": ["bladzijde"], "pag.": ["pagina"],
}


def _int_to_words(n: int) -> list[str]:
    if n < 0:
        return ["minus"] + _int_to_words(-n)
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        q, r = divmod(n, 10)
        return [_TENS[q]] if r == 0 else [_TENS[q], _ONES[r]]
    if n < 1000:
        q, r = divmod(n, 100)
        return [_ONES[q], "hundred"] + (_int_to_words(r) if r else [])
    for val, name in _SCALES:
        if n >= val:
            q, r = divmod(n, val)
            return _int_to_words(q) + [name] + (_int_to_words(r) if r else [])
    return [_ONES[int(c)] for c in str(n)]


def _int_to_words_nl(n: int) -> list[str]:
    if n < 0:
        return ["min"] + _int_to_words_nl(-n)
    if n == 1:
        return ["een_number"]
    if n < 20:
        return [_ONES_NL[n]]
    if n < 100:
        q, r = divmod(n, 10)
        if r == 0:
            return [_TENS_NL[q]]
        join = "\u00ebn" if r in (2, 3) else "en"
        return [f"{_ONES_NL[r]}{join}{_TENS_NL[q]}"]
    if n < 1000:
        q, r = divmod(n, 100)
        head = ["honderd"] if q == 1 else [_ONES_NL[q], "honderd"]
        return head + (_int_to_words_nl(r) if r else [])
    for val, name in _SCALES_NL:
        if n >= val:
            q, r = divmod(n, val)
            head = [name] if (val == 1000 and q == 1) else (_int_to_words_nl(q) + [name])
            return head + (_int_to_words_nl(r) if r else [])
    return [_ONES_NL[int(c)] for c in str(n)]


def _int_to_ordinal(n: int) -> list[str]:
    if n < 20:
        return [_ORD1[n]]
    if n < 100:
        q, r = divmod(n, 10)
        return [_ORDT[q]] if r == 0 else [_TENS[q], _ORD1[r]]
    if n < 1000:
        q, r = divmod(n, 100)
        return [_ONES[q], "hundredth"] if r == 0 else [_ONES[q], "hundred"] + _int_to_ordinal(r)
    for val, name in _SCALES:
        if n >= val:
            q, r = divmod(n, val)
            return (_int_to_words(q) + [name + "th"]) if r == 0 else (_int_to_words(q) + [name] + _int_to_ordinal(r))
    return _int_to_words(n)


def _int_to_ordinal_nl(n: int) -> list[str]:
    if n == 0:
        return ["nulde"]
    if n == 1:
        return ["eerste"]
    if n == 2:
        return ["tweede"]
    if n == 3:
        return ["derde"]
    if n == 8:
        return ["achtste"]
    ws = _int_to_words_nl(n)
    last = ws[-1]
    if last == "een_number":
        last = "een"
    ws[-1] = last + ("de" if (n % 100) < 20 else "ste")
    return ws


def _year_to_words(y: int, lang: str = "en") -> list[str]:
    if lang == "nl":
        if 1100 <= y <= 1999:
            hi, lo = divmod(y, 100)
            return _int_to_words_nl(hi) + ["honderd"] + (_int_to_words_nl(lo) if lo else [])
        return _int_to_words_nl(y)
    if 1100 <= y <= 1999 or 2010 <= y <= 2099:
        hi, lo = divmod(y, 100)
        if lo == 0:
            return _int_to_words(hi) + ["hundred"]
        if lo < 10:
            return _int_to_words(hi) + ["o_letter", _ONES[lo]]
        return _int_to_words(hi) + _int_to_words(lo)
    return _int_to_words(y)


def _digits_to_words(s: str, zero_oh: bool = True, lang: str = "en") -> list[str]:
    if lang == "nl":
        return [
            _ONES_NL[int(c)] if c.isdigit() else f"{c.lower()}_letter"
            for c in s if c.isalnum()
        ]
    return [
        ("o_letter" if zero_oh else "zero") if c == "0" else (_ONES[int(c)] if c.isdigit() else f"{c.lower()}_letter")
        for c in s if c.isalnum()
    ]


class VerbalizeGrm:
    def __init__(self, far_path: Path | None, spec_path: Path | None,
                 textnorm_params: dict | None = None, pronounce_far: Path | None = None,
                 lang: str = "en"):
        self.fsts = read_stlist_far(far_path, skip_vector=True) if (far_path and far_path.exists()) else {}
        self.all_fst = self.fsts.get("ALL")
        self.pronounce_fsts = read_stlist_far(pronounce_far, skip_vector=True) if (pronounce_far and pronounce_far.exists()) else {}
        self.textnorm_params = textnorm_params or {}
        self.lang = lang

    def verbalize(self, cls: str, data: dict) -> list[str]:
        if self.lang == "nl":
            return self._verbalize_nl(cls, data)
        if cls == "cardinal":
            n = int(data["val"])
            return _year_to_words(n, "en") if data.get("is_year") else _int_to_words(n)
        if cls == "ordinal":
            return _int_to_ordinal(int(data["val"]))
        if cls == "decimal":
            s = data["raw"]
            neg = s.startswith("-")
            if neg:
                s = s[1:]
            ip, fp = s.split(".", 1) if "." in s else (s, "")
            out = (["minus"] if neg else []) + (_int_to_words(int(ip)) if ip else [])
            if fp:
                zero_oh = "DECIMAL_ZERO" not in self.textnorm_params.get("verbalizer_opts", [])
                out += ["point"] + _digits_to_words(fp, zero_oh, "en")
            return out
        if cls == "fraction":
            out = (_int_to_words(int(data["whole"])) + ["and"]) if data.get("whole") else []
            num, den = int(data["num"]), int(data["den"])
            out.extend(_int_to_words(num))
            if den == 2:
                out.append("half" if num == 1 else "halves")
            elif den == 4:
                out.append("quarter" if num == 1 else "quarters")
            else:
                ow = _int_to_ordinal(den)
                if num != 1 and ow:
                    ow[-1] += "s"
                out.extend(ow)
            return out
        if cls == "money":
            amt_s, suf = data["amount"].replace(",", ""), data.get("scale", "")
            sgu, plu, sgc, plc = _CURR.get(data["currency"], ("dollar", "dollars", "cent", "cents"))
            if suf:
                sw = {"k": "thousand", "m": "million", "b": "billion", "t": "trillion"}[suf.lower()]
                aw = self.verbalize("decimal", {"raw": amt_s}) if "." in amt_s else _int_to_words(int(amt_s))
                return aw + [sw, plu]
            if "." in amt_s:
                ips, fps = amt_s.split(".", 1)
                dv, cv = int(ips or 0), int((fps[:2].ljust(2, "0")) or 0)
                out = (_int_to_words(dv) + [sgu if dv == 1 else plu]) if (dv > 0 or cv == 0) else []
                if cv > 0:
                    if dv > 0:
                        out.append("and")
                    out.extend(_int_to_words(cv) + [sgc if cv == 1 else plc])
                return out
            dv = int(amt_s)
            return _int_to_words(dv) + [sgu if dv == 1 else plu]
        if cls == "date":
            out = []
            if data.get("month"):
                out.append(_MONTHS.get(int(data["month"]), str(data["month"])))
            if data.get("day"):
                out.extend(_int_to_ordinal(int(data["day"])))
            if data.get("year"):
                out.extend(_year_to_words(int(data["year"]), "en"))
            return out
        if cls == "time":
            h, mn = int(data["hour"]), int(data["minute"])
            per = data.get("period", "").lower().replace(".", "")
            out = _int_to_words(h)
            if mn == 0:
                if not per:
                    out.append("o'clock")
            elif mn < 10:
                out.extend(["o_letter", _ONES[mn]])
            else:
                out.extend(_int_to_words(mn))
            if per == "am":
                out.extend(["a_letter", "m_letter"])
            elif per == "pm":
                out.extend(["p_letter", "m_letter"])
            return out
        if cls == "measure":
            nc, nd, unit = data["num_cls"], data["num_data"], data["unit"].lower()
            sg, pl = _UNITS.get(unit, (unit, unit))
            nw = self.verbalize(nc, nd)
            if nc == "fraction":
                return nw + ["of", "a_determiner", sg]
            val = float(nd.get("raw", nd.get("val", 0)))
            return nw + (sg if val == 1.0 else pl).split()
        if cls == "telephone":
            return [w for pt in re.split(r"[^0-9]+", data["raw"]) if pt for w in _digits_to_words(pt, True, "en")]
        if cls == "electronic":
            s = re.sub(r"^https?://", "", data["raw"])
            mp = {".": "dot", "@": "at", "/": "slash", "-": "dash", "_": "underscore", ":": "colon"}
            return [mp[c] if c in mp else (_ONES[int(c)] if c.isdigit() else c.lower()) for c in s if c in mp or c.isalnum()]
        if cls == "letters":
            return [f"{c.lower()}_letter" for c in data["raw"] if c.isalpha()]
        return [data.get("raw", "")]

    def _verbalize_nl(self, cls: str, data: dict) -> list[str]:
        if cls == "cardinal":
            n = int(data["val"])
            return _year_to_words(n, "nl") if data.get("is_year") else _int_to_words_nl(n)
        if cls == "ordinal":
            return _int_to_ordinal_nl(int(data["val"]))
        if cls == "decimal":
            s = data["raw"].replace(",", ".")
            neg = s.startswith("-")
            if neg:
                s = s[1:]
            ip, fp = s.split(".", 1) if "." in s else (s, "")
            out = (["min"] if neg else []) + (_int_to_words_nl(int(ip)) if ip else [])
            if fp:
                out += ["komma"] + (_int_to_words_nl(int(fp)) if (len(fp) == 2 and not fp.startswith("0")) else _digits_to_words(fp, False, "nl"))
            return out
        if cls == "fraction":
            out = (_int_to_words_nl(int(data["whole"])) + ["en"]) if data.get("whole") else []
            num, den = int(data["num"]), int(data["den"])
            out.extend(_int_to_words_nl(num))
            if den == 2:
                out.append("half" if num == 1 else "halve")
            elif den == 4:
                out.append("kwart")
            else:
                out.extend(_int_to_ordinal_nl(den))
            return out
        if cls == "money":
            amt_s, suf = data["amount"].replace(",", "."), data.get("scale", "")
            sgu, plu, sgc, plc = _CURR_NL.get(data["currency"], ("dollar", "dollar", "cent", "cent"))
            if suf:
                sw = {"k": "duizend", "m": "miljoen", "b": "miljard", "t": "biljoen"}[suf.lower()]
                aw = self._verbalize_nl("decimal", {"raw": amt_s}) if "." in amt_s else _int_to_words_nl(int(amt_s))
                return aw + [sw, plu]
            if "." in amt_s:
                ips, fps = amt_s.split(".", 1)
                dv, cv = int(ips or 0), int((fps[:2].ljust(2, "0")) or 0)
                out = (_int_to_words_nl(dv) + [sgu if dv == 1 else plu]) if (dv > 0 or cv == 0) else []
                if cv > 0:
                    if dv > 0:
                        out.append("en")
                    out.extend(_int_to_words_nl(cv) + [sgc if cv == 1 else plc])
                return out
            dv = int(amt_s)
            return _int_to_words_nl(dv) + [sgu if dv == 1 else plu]
        if cls == "date":
            out = []
            if data.get("day"):
                out.extend(_int_to_words_nl(int(data["day"])))
            if data.get("month"):
                out.append(_MONTHS_NL.get(int(data["month"]), str(data["month"])))
            if data.get("year"):
                out.extend(_year_to_words(int(data["year"]), "nl"))
            return out
        if cls == "time":
            h, mn = int(data["hour"]), int(data["minute"])
            out = _int_to_words_nl(h) + ["uur"]
            if mn > 0:
                if mn < 10:
                    out.extend(["nul", _ONES_NL[mn]])
                else:
                    out.extend(_int_to_words_nl(mn))
            return out
        if cls == "measure":
            nc, nd, unit = data["num_cls"], data["num_data"], data["unit"].lower()
            sg, pl = _UNITS_NL.get(unit, (unit, unit))
            nw = self._verbalize_nl(nc, nd)
            if nc == "fraction":
                return nw + ["van", "een", sg]
            val = float(str(nd.get("raw", nd.get("val", 0))).replace(",", "."))
            return nw + (sg if val == 1.0 else pl).split()
        if cls == "telephone":
            return [w for pt in re.split(r"[^0-9]+", data["raw"]) if pt for w in _digits_to_words(pt, False, "nl")]
        if cls == "electronic":
            s = re.sub(r"^https?://", "", data["raw"])
            mp = {".": "punt", "@": "at", "/": "slash", "-": "streepje", "_": "underscore", ":": "dubbelepunt"}
            return [mp[c] if c in mp else (_ONES_NL[int(c)] if c.isdigit() else c.lower()) for c in s if c in mp or c.isalnum()]
        if cls == "letters":
            return [f"{c.lower()}_letter" for c in data["raw"] if c.isalpha()]
        return [data.get("raw", "")]


class SemioticNormalizer:
    _TOK_RE = re.compile(
        r"(?P<electronic>(?:https?://[^\s]+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}))"
        r"|(?P<telephone>(?:\(\d{3}\)\s*|\b\d{3}-)\d{3}-\d{4}\b)"
        r"|(?P<date_iso>\b\d{4}-\d{1,2}-\d{1,2}\b)"
        r"|(?P<date_dmy>\b\d{1,2}-\d{1,2}-\d{4}\b)"
        r"|(?P<date_mdy>\b\d{1,2}/\d{1,2}/\d{2,4}\b)"
        r"|(?P<time>\b\d{1,2}:\d{2}(?:\s*(?:a\.?m\.?|p\.?m\.?))?\b)"
        r"|(?P<money>(?:US\$|[$€£¥])\s*(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?[kKmMbBtT]?\b)"
        r"|(?P<measure>(?:\d+\s+\d+/\d+|\d+/\d+|-?\d+(?:[.,]\d+)?)\s*(?:km/h|km/u|kHz|MHz|GHz|Hz|kg|mg|km|cm|mm|mi|yd|ft|in|lbs|lb|oz|ml|mph|KB|MB|GB|TB|ms|sec|min|hrs|hr|uur|°F|°C|°|%|[gmls])(?![A-Za-z\u00C0-\u024F]))"
        r"|(?P<mixed_frac>\b\d+\s+\d+/\d+\b)"
        r"|(?P<frac>\b\d+/\d+\b)"
        r"|(?P<decimal>(?:-?\d+[.,]\d+|\.\d+))"
        r"|(?P<ordinal>\b\d+(?:st|nd|rd|th|ste|de|e)\b)"
        r"|(?P<cardinal>(?:-?\b\d{1,3}(?:,\d{3})+\b|-?\b\d+\b))"
        r"|(?P<abbrev>\b(?:[A-Za-z\u00C0-\u024F]{1,6}\.(?:[A-Za-z\u00C0-\u024F]\.)*|[A-Z]\.(?:[A-Z]\.)+))"
        r"|(?P<word>'?[A-Za-z\u00C0-\u024F0-9]+(?:[-'][A-Za-z\u00C0-\u024F0-9]+)*)"
        r"|(?P<punct>\.\.\.|---|--|[.,!?;:\"'\u2014\u2026#@&+=*/])",
        re.I,
    )
    _MEAS_RE = re.compile(r"^\s*(\d+\s+\d+/\d+|\d+/\d+|-?\d+(?:[.,]\d+)?)\s*(.+?)\s*$")

    def __init__(self, rewriter: RegexpRewriter, roman: RomanNumeralClassifier,
                 verbalizer: VerbalizeGrm, hlex: HamlexLexicon | None, lang: str = "en"):
        self.rewriter = rewriter
        self.roman = roman
        self.verbalizer = verbalizer
        self.hlex = hlex
        self.lang = lang

    def normalize(self, text: str) -> list[dict]:
        rw = self.rewriter.rewrite(text)
        raw_items = [(m.lastgroup, m.group(0)) for m in self._TOK_RE.finditer(rw)]
        out = []
        ab_tbl = _ABBREVS_NL if self.lang == "nl" else _ABBREVS
        for idx, (kind, tok) in enumerate(raw_items):
            pt = raw_items[idx - 1][1] if idx > 0 else ""
            nt = raw_items[idx + 1][1] if idx + 1 < len(raw_items) else ""
            if kind == "punct":
                sym_map = {
                    "&": ("en" if self.lang == "nl" else "and", "connector"),
                    "@": ("at", "connector"),
                    "+": ("plus", "connector"),
                    "=": ("is" if self.lang == "nl" else "equals", "connector"),
                    "#": ("#", "symbol"),
                }
                if tok in sym_map:
                    out.append({"raw": tok, "words": [sym_map[tok][0]], "sem": sym_map[tok][1], "punct": None})
                elif out:
                    out[-1]["punct"] = tok
                continue
            if kind == "electronic":
                ws, sem = self.verbalizer.verbalize("electronic", {"raw": tok}), "electronic"
            elif kind == "telephone":
                ws, sem = self.verbalizer.verbalize("telephone", {"raw": tok}), "telephone"
            elif kind == "date_iso":
                y, mo, d = tok.split("-")
                ws, sem = self.verbalizer.verbalize("date", {"month": mo, "day": d, "year": y}), "date"
            elif kind == "date_dmy":
                d, mo, y = tok.split("-")
                ws, sem = self.verbalizer.verbalize("date", {"month": mo, "day": d, "year": y}), "date"
            elif kind == "date_mdy":
                p0, p1, y = tok.split("/")
                mo, d = (p1, p0) if self.lang == "nl" else (p0, p1)
                yi = int(y) + (2000 if len(y) == 2 and int(y) < 50 else (1900 if len(y) == 2 else 0))
                ws, sem = self.verbalizer.verbalize("date", {"month": mo, "day": d, "year": yi}), "date"
            elif kind == "time":
                tm = re.match(r"(\d{1,2}):(\d{2})\s*(.*)", tok)
                ws, sem = self.verbalizer.verbalize("time", {"hour": tm.group(1), "minute": tm.group(2), "period": tm.group(3)}), "time"
            elif kind == "money":
                mm = re.match(r"(US\$|[$€£¥])\s*([0-9.,]+)([kKmMbBtT]?)", tok)
                ws, sem = self.verbalizer.verbalize("money", {"currency": mm.group(1), "amount": mm.group(2), "scale": mm.group(3)}), "money"
            elif kind == "measure":
                um = self._MEAS_RE.match(tok)
                np_, up_ = um.group(1), um.group(2)
                if "/" in np_:
                    if " " in np_:
                        w, f = np_.split()
                        nu, de = f.split("/")
                        nc, nd = "fraction", {"whole": w, "num": nu, "den": de}
                    else:
                        nu, de = np_.split("/")
                        nc, nd = "fraction", {"num": nu, "den": de}
                elif "." in np_ or "," in np_:
                    nc, nd = "decimal", {"raw": np_}
                else:
                    nc, nd = "cardinal", {"val": int(np_)}
                ws, sem = self.verbalizer.verbalize("measure", {"num_cls": nc, "num_data": nd, "unit": up_}), "measure"
            elif kind == "mixed_frac":
                w, f = tok.split()
                nu, de = f.split("/")
                ws, sem = self.verbalizer.verbalize("fraction", {"whole": w, "num": nu, "den": de}), "fraction"
            elif kind == "frac":
                nu, de = tok.split("/")
                ws, sem = self.verbalizer.verbalize("fraction", {"num": nu, "den": de}), "fraction"
            elif kind == "decimal":
                if "," in tok and self.lang != "nl" and re.fullmatch(r"-?\d{1,3},\d{3}", tok):
                    ws, sem = self.verbalizer.verbalize("cardinal", {"val": int(tok.replace(",", ""))}), "cardinal"
                else:
                    ws, sem = self.verbalizer.verbalize("decimal", {"raw": tok}), "decimal"
            elif kind == "ordinal":
                if self.lang != "nl" and tok.lower().endswith(("e", "de", "ste")):
                    ws, sem = [tok], "word"
                elif self.lang == "nl" and tok.lower().endswith(("st", "nd", "rd", "th")):
                    ws, sem = [tok], "word"
                else:
                    ws, sem = self.verbalizer.verbalize("ordinal", {"val": int(re.match(r"\d+", tok).group(0))}), "ordinal"
            elif kind == "cardinal":
                val = int(tok.replace(",", ""))
                iy = (1800 <= val <= 2099) and (pt.lower() in ("in", "since", "until", "from", "by", "year", "jaar", "sinds", "vanaf", "tot") or pt.lower() in _MONTH_ABBR)
                ws, sem = self.verbalizer.verbalize("cardinal", {"val": val, "is_year": iy}), "cardinal"
            elif kind == "abbrev":
                tl = tok.lower()
                if tl == "st." and self.lang == "en":
                    ws, sem = [("street" if (pt[:1].isupper() and not nt[:1].isupper()) else "saint")], "abbreviation"
                elif tl in ab_tbl:
                    ws, sem = list(ab_tbl[tl]), "abbreviation"
                elif re.fullmatch(r"(?:[A-Za-z]\.){2,}", tok):
                    ws, sem = self.verbalizer.verbalize("letters", {"raw": tok.replace(".", "")}), "letters"
                else:
                    base = tok.rstrip(".")
                    mtbl = _MONTHS_NL if self.lang == "nl" else _MONTHS
                    ws, sem = ([mtbl[_MONTH_ABBR[base.lower()]]], "date") if base.lower() in _MONTH_ABBR else ([base], "word")
                    out.append({"raw": tok, "words": ws, "sem": sem, "punct": "." if idx == len(raw_items) - 1 else None})
                    continue
            else:
                rr = self.roman.classify_and_decode(tok, pt, nt)
                ws, sem = (self.verbalizer.verbalize(rr[0], {"val": rr[1]}), rr[0]) if rr else ([tok], "word")
            for w in ws:
                out.append({"raw": tok if len(ws) == 1 else w, "words": [w], "sem": sem, "punct": None})
        return out


# ---------------------------------------------------------------------------
# SBM0, AffixWordSplitter, Phonology, Syllabifier, Stresser, G2P FST
# ---------------------------------------------------------------------------
class SentenceBoundarySplitter:
    _INIT_RE = re.compile(r"^(?:[A-Za-z]\.){2,}[A-Za-z]?$")
    _TERM = frozenset(".!?\u2026\u3002\uff01\uff1f")
    _CLOSERS = frozenset('"\')]}\u201d\u2019\u00bb')
    _RSTRIP = '.,!?;:"\')]}\u2026\u201d\u2019'

    def __init__(self, path: Path):
        raw = path.read_bytes()
        mv = memoryview(raw)
        root, = struct.unpack_from("<I", mv, 0)
        cfg = _fb_uoff(mv, root, _fb_slots(mv, root)[0])
        cs = _fb_slots(mv, cfg)
        self.window = struct.unpack_from("<I", mv, cfg + cs[1])[0] if len(cs) > 1 and cs[1] else 40
        self.me = MaxEntClassifier(raw)

    @classmethod
    def _tok_type(cls, tok: str) -> str:
        if not tok:
            return "nocase"
        if cls._INIT_RE.match(tok):
            return "initialism"
        if tok.isdigit():
            return "number"
        al = [c for c in tok if c.isalpha()]
        if not al:
            return "nocase"
        if all(c.isupper() for c in al):
            return "all_caps"
        if all(c.islower() for c in al):
            return "lowercase"
        return "titlecase" if (al[0].isupper() and all(c.islower() for c in al[1:])) else "mixedcase"

    def split(self, text: str) -> list[str]:
        s = text.strip()
        if not s:
            return []
        out = []
        for ch in [c.strip() for c in re.split(r"(?:\r?\n){2,}", s) if c.strip()]:
            n, splits, i = len(ch), [0], 0
            while i < n:
                if ch[i] in self._TERM:
                    ps = i
                    while i < n and ch[i] in self._TERM:
                        i += 1
                    pe = i
                    while i < n and ch[i] in self._CLOSERS:
                        i += 1
                    if i >= n:
                        break
                    if ch[i].isspace():
                        pstr, ponly, plast = ch[ps:i], ch[ps:pe], ch[i - 1]
                        li = ps - 1
                        while li >= 0 and not ch[li].isspace():
                            li -= 1
                        ltok = ch[li + 1:ps]
                        ri = i
                        while ri < n and ch[ri].isspace():
                            ri += 1
                        rj = ri
                        while rj < n and not ch[rj].isspace():
                            rj += 1
                        rtok = ch[ri:rj].rstrip(self._RSTRIP)
                        lt, rt = self._tok_type(ltok), self._tok_type(rtok)
                        feats = [
                            [("punctuation", ponly)], [("punctuation_last", plast)],
                            [("left_context", ltok)], [("right_context", rtok)],
                            [("left_context_type", lt)], [("right_context_type", rt)],
                            [("left_context_type", lt), ("right_context_type", rt)],
                            [("left_context_type", lt), ("punctuation", ponly), ("right_context_type", rt)],
                            [("left_context", ltok), ("punctuation", ponly), ("right_context_type", rt)],
                        ]
                        if pstr != ponly:
                            feats.append([("punctuation", pstr)])
                        if self.me.classify("model1", feats) == "sentence":
                            while i < n and ch[i].isspace():
                                i += 1
                            if i < n:
                                splits.append(i)
                        continue
                i += 1
            splits.append(n)
            out.extend(ch[a:b].strip() for a, b in zip(splits, splits[1:]) if ch[a:b].strip())
        return out or [s]


class AffixWordSplitter:
    def __init__(self, far_path: Path | None, params_path: Path, hlex: HamlexLexicon, phonology: dict):
        self.fsts = read_stlist_far(far_path, skip_vector=True) if (far_path and far_path.exists()) else {}
        self.hlex, self.phonology, self.rules = hlex, phonology, []
        for fn, wt, val in parse_pb(params_path.read_bytes()):
            if fn == 1 and wt == 2:
                r = {"affix": "", "pron": "", "is_suffix": True, "type": ""}
                for sf, swt, sv in parse_pb(val):
                    if sf == 1 and swt == 2:
                        r["affix"] = safe_str(sv)
                    elif sf == 2 and swt == 2:
                        r["pron"] = safe_str(sv)
                    elif sf == 3 and swt == 0:
                        r["is_suffix"] = (sv == 1)
                    elif sf == 4 and swt == 2:
                        r["type"] = safe_str(sv)
                if r["affix"]:
                    self.rules.append(r)

    @staticmethod
    def _run_fst(fst: SplitCompactorFst, text: str) -> list[str]:
        bs, stack, outs, seen = text.encode("utf-8"), [(fst.start, 0, bytearray())], set(), set()
        while stack:
            st, idx, buf = stack.pop()
            key = (st, idx, bytes(buf))
            if key in seen:
                continue
            seen.add(key)
            if idx == len(bs) and not math.isinf(fst.final_weight(st)):
                outs.add(bytes(buf).decode("utf-8", "replace"))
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

    def _syls_to_str(self, syls) -> str:
        parts = []
        for phs, st in syls:
            for p in phs:
                is_v = self.phonology.get(p, {}).get(10, 0)
                if is_v and st == 101:
                    parts.append(p + '"')
                elif is_v and st == 102:
                    parts.append(p + "%")
                elif p in ("@", "@`") and st == 100:
                    parts.append(p + "-")
                else:
                    parts.append(p)
        return " ".join(parts)

    def pronounce(self, word: str, depth: int = 0, g2p=None):
        if depth > 1:
            return None
        for r in self.rules:
            sfx = r["affix"]
            if not r["is_suffix"]:
                pfx = sfx.rstrip()
                if not pfx or not word.startswith(pfx) or len(word) <= len(pfx):
                    continue
                stem = word[len(pfx):]
                res = self.hlex.lookup(stem)
                if res is not None:
                    bsyls, bmeta, tag = res["lists"][0][0], res["meta"], f"prefix({pfx}+{stem})"
                elif g2p is not None and (gs := g2p.pronounce(stem)):
                    bsyls, bmeta, tag = gs, {}, f"prefix({pfx}+g2p:{stem})"
                else:
                    continue
                out = [(list(phs), st) for phs, st in bsyls]
                if r["pron"] and out:
                    p_phs = [sym.rstrip('"-') for sym in r["pron"].replace(".", " ").split() if sym]
                    out[0] = (p_phs + out[0][0], out[0][1])
                return out, bmeta, tag
            if not word.endswith(sfx) or len(word) <= len(sfx):
                continue
            raw_stem, rtype = word[:-len(sfx)], r["type"]
            sp_fst = self.fsts.get(f"{rtype}_SPELLING") if rtype else None
            cands = self._run_fst(sp_fst, raw_stem) if sp_fst else [raw_stem]
            if raw_stem not in cands:
                cands.append(raw_stem)
            for stem in cands:
                res = self.hlex.lookup(stem)
                if res is not None:
                    bsyls, bmeta, tag = res["lists"][0][0], res["meta"], f"affix({stem}+{sfx})"
                else:
                    sub = self.pronounce(stem, depth + 1, g2p)
                    if sub is None:
                        continue
                    bsyls, bmeta, s_tag = sub
                    tag = f"{s_tag}+{sfx}"
                pr_fst = self.fsts.get(f"{rtype}_PRON") if rtype else None
                if pr_fst and not self._run_fst(pr_fst, self._syls_to_str(bsyls)):
                    continue
                out = [(list(phs), st) for phs, st in bsyls]
                if r["pron"]:
                    for sc in r["pron"].split("."):
                        toks = [t for t in sc.strip().split() if t]
                        if not toks:
                            continue
                        phs, st = [], 100
                        for sym in toks:
                            if sym.endswith('"'):
                                st, sym = 101, sym[:-1]
                            elif sym.endswith("%"):
                                st = 102 if st != 101 else 101
                                sym = sym[:-1]
                            elif sym.endswith("-"):
                                sym = sym[:-1]
                            phs.append(sym)
                        if r["pron"].lstrip().startswith("."):
                            out.append((phs, st))
                        else:
                            out[-1] = (out[-1][0] + phs, out[-1][1])
                return out, bmeta, tag
        return None


class PhonologySpec:
    def __init__(self, path: Path):
        self.phonemes, self.default_vowel = {}, "eI"
        self.onsets, self.codas, self.extra_onsets, self.extra_codas = [], [], [], []
        self.stress_to_nuclei, self.stress_ranges_raw = defaultdict(set), []
        self.default_primary_pos, self.primary_stress, self.secondary_stress, self.reduced_stress = 1, 101, 102, 100
        for fn, wt, val in parse_pb(path.read_bytes()):
            if fn == 3 and wt == 2:
                d = {k: (safe_str(v) if swt == 2 else v) for k, swt, v in parse_pb(val)}
                if 1 in d:
                    self.phonemes[d[1]] = d
            elif fn == 6 and wt == 2:
                self.default_vowel = safe_str(val)
            elif fn in (7, 8, 9, 10) and wt == 2:
                sl = [safe_str(sv).split() for _, _, sv in parse_pb(val)]
                (self.onsets if fn == 7 else self.codas if fn == 8 else self.extra_onsets if fn == 9 else self.extra_codas).append(sl)
            elif fn == 18 and wt == 2:
                sid, ns = None, ""
                for k, _, sv in parse_pb(val):
                    if k == 1:
                        sid = sv
                    elif k == 2:
                        ns = safe_str(sv)
                if sid is not None:
                    self.stress_to_nuclei[sid].update(ns.split())
            elif fn == 22 and wt == 2:
                st, en = [], []
                for k, _, sv in parse_pb(val):
                    if k == 1:
                        st.append(safe_str(sv))
                    elif k == 2:
                        en.append(safe_str(sv))
                self.stress_ranges_raw.append((st, en))
            elif fn == 29:
                self.default_primary_pos = val
            elif fn == 31:
                self.primary_stress = val
            elif fn == 35:
                self.secondary_stress = val
        self.vowels = {ph for ph, d in self.phonemes.items() if d.get(10, 0)}
        self.nuclei = set().union(*self.stress_to_nuclei.values()) if self.stress_to_nuclei else set(self.vowels)
        self.reduced_vowels = self.stress_to_nuclei.get(self.reduced_stress, {"@", "@`"})
        self.unreduced_vowels = self.stress_to_nuclei.get(self.primary_stress, set()) | self.stress_to_nuclei.get(self.secondary_stress, set())
        self.stressable_vowels = self.unreduced_vowels - self.reduced_vowels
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

    def _cm(self, phs, rules, ex, allow):
        return not phs or any(len(c) == len(phs) and all(phs[i] in c[i] for i in range(len(c))) for c in (rules + (ex if allow else [])))

    def legal_onset(self, phs, allow=False):
        return self._cm(phs, self.onsets, self.extra_onsets, allow)

    def legal_coda(self, phs, allow=False):
        return self._cm(phs, self.codas, self.extra_codas, allow)


class MaxOnsetSyllabifier:
    def __init__(self, phono: PhonologySpec):
        self.phono = phono

    def syllabify(self, raw_phones: list[str], allow_extra: bool = True):
        if not raw_phones:
            return []
        syls_rev, i = [], len(raw_phones) - 1
        while i >= 0:
            coda_rev = []
            while i >= 0:
                b, st = self.phono.strip_stress(raw_phones[i])
                if st != -1 or self.phono.is_vowel(b) or self.phono.can_bear_stress(b):
                    break
                coda_rev.append(b)
                i -= 1
            if i < 0 or (coda_rev and not self.phono.legal_coda(list(reversed(coda_rev)), allow_extra)):
                return None
            nb, nst = self.phono.strip_stress(raw_phones[i])
            if nst == -1 and not self.phono.is_vowel(nb):
                return None
            i -= 1
            onset_rev, best_ol, has_vl, j = [], 0, False, i
            while j >= 0:
                b, st = self.phono.strip_stress(raw_phones[j])
                if self.phono.can_bear_stress(b):
                    has_vl = True
                if st != -1 or self.phono.is_vowel(b):
                    break
                onset_rev.append(b)
                cand = list(reversed(onset_rev))
                if self.phono.legal_onset(cand, allow_extra):
                    best_ol = len(cand)
                j -= 1
            if not has_vl:
                onset, i = [self.phono.strip_stress(x)[0] for x in raw_phones[:i + 1]], -1
            else:
                onset, i = [self.phono.strip_stress(x)[0] for x in raw_phones[i + 1 - best_ol:i + 1]], i - best_ol
            syls_rev.append((onset + [nb] + list(reversed(coda_rev)), nst, len(onset)))
        return list(reversed(syls_rev))

    def syllabify_or_legalize(self, phones: list[str]):
        res = self.syllabify(phones, True)
        if res is not None:
            return res
        res = self.syllabify([self.phono.default_vowel] + phones, True)
        return res if res is not None else [(phones, 101, 0)]


class DefaultStresser:
    def __init__(self, phono: PhonologySpec):
        self.phono = phono

    def assign_stress(self, syls):
        if not syls:
            return []
        sts = [s for _, s, _ in syls]
        nucs = [p[ni] for p, _, ni in syls]
        n = len(syls)
        prims = [i for i, s in enumerate(sts) if s == self.phono.primary_stress]
        if len(prims) > 1:
            for k in prims[1:]:
                sts[k] = -1
            prims = prims[:1]
        cp = prims[0] if prims else None
        if cp is None:
            unred = {i for i, v in enumerate(nucs) if v in self.phono.unreduced_vowels}
            pstr = " ".join(p for phs, _, _ in syls for p in phs)
            for idx, (_st, ends) in enumerate(self.phono.stress_ranges):
                tgt = n - 1 - idx
                if idx + 1 < n and tgt in unred and any(pstr.endswith(s) for s in ends):
                    cp = tgt
                    break
            if cp is None:
                pc = self.phono.default_primary_pos
                start, step = (0, 1) if pc > 0 else (max(0, n + pc), -1)
                for k in range(n):
                    idx = (start + k * step) % n
                    if nucs[idx] in self.phono.unreduced_vowels and nucs[idx] in self.phono.stressable_vowels:
                        cp = idx
                        break
            if cp is None:
                cp = next((idx for idx, v in enumerate(nucs) if sts[idx] == -1 and v in self.phono.stressable_vowels), 0)
        return [
            (
                phs,
                st if st != -1 else (
                    self.phono.primary_stress if i == cp else (
                        self.phono.reduced_stress if nucs[i] in self.phono.reduced_vowels else self.phono.secondary_stress
                    )
                ),
            )
            for i, (phs, st, _) in enumerate(syls)
        ]


class G2pFstDecoder:
    def __init__(self, fst_path: Path, phono: PhonologySpec):
        self.fst = SplitCompactorFst(fst_path.read_bytes())
        self.phono = phono
        self.syllabifier = MaxOnsetSyllabifier(phono)
        self.stresser = DefaultStresser(phono)
        self.dfa_trans, self.dfa_finals = self._build_dfa()

    def _build_dfa(self):
        nfa_eps, nfa_sym, nxt = defaultdict(set), defaultdict(lambda: defaultdict(set)), [9]

        def ns():
            nxt[0] += 1
            return nxt[0] - 1

        def add_cl(cls, s0, s1):
            for cl in cls:
                cur = s0
                for k, sl in enumerate(cl):
                    dst = s1 if k == len(cl) - 1 else ns()
                    for ph in sl:
                        nfa_sym[cur][ph].add(dst)
                    cur = dst

        add_cl(self.phono.onsets + self.phono.extra_onsets, 1, 2)
        add_cl(self.phono.codas + self.phono.extra_codas, 6, 7)
        for nuc in self.phono.nuclei:
            nfa_sym[3][nuc].add(4)
        nfa_eps[0].update((1, 3, 8))
        nfa_eps[2].add(3)
        nfa_eps[4].update((6, 0, 8))
        nfa_eps[7].update((0, 8))

        def eps(sts):
            st, vis = list(sts), set(sts)
            while st:
                u = st.pop()
                for v in nfa_eps[u]:
                    if v not in vis:
                        vis.add(v)
                        st.append(v)
            return frozenset(vis)

        s0 = eps({0})
        smap, dfa_t, dfa_f, q = {s0: 0}, {}, set(), [s0]
        while q:
            cs = q.pop(0)
            cid = smap[cs]
            if 8 in cs:
                dfa_f.add(cid)
            sym_t = defaultdict(set)
            for u in cs:
                for ph, dsts in nfa_sym[u].items():
                    sym_t[ph].update(dsts)
            dfa_t[cid] = {}
            for ph, dsts in sym_t.items():
                nx = eps(dsts)
                if nx not in smap:
                    smap[nx] = len(smap)
                    q.append(nx)
                dfa_t[cid][ph] = smap[nx]
        return dfa_t, dfa_f

    def create_phonemes(self, word: str) -> list[str]:
        in_ids = [self.fst.isym_to_id[c] for c in word.lower() if c in self.fst.isym_to_id]
        if not in_ids:
            return []
        osym, n_in = self.fst.osymbols, len(in_ids)
        pq, best = [(0.0, 0, self.fst.start, 0, ())], {(0, self.fst.start, 0): 0.0}
        while pq:
            cost, pos, fst_s, dfa_s, phs = heapq.heappop(pq)
            if pos == n_in and dfa_s in self.dfa_finals and not math.isinf(fw := self.fst.final_weight(fst_s)):
                tot = cost + fw
                if not pq or tot <= pq[0][0] + 1e-6:
                    return list(phs)
                heapq.heappush(pq, (tot, n_in + 1, -1, -1, phs))
                continue
            if pos == n_in + 1:
                return list(phs)
            if cost > best.get((pos, fst_s, dfa_s), float("inf")) + 1e-9:
                continue
            for il, ol, wa, nst in self.fst.arcs(fst_s):
                if il == 0:
                    npos = pos
                elif pos < n_in and il == in_ids[pos]:
                    npos = pos + 1
                else:
                    continue
                if ol == 0:
                    nds, nphs = dfa_s, phs
                else:
                    ph = osym[ol]
                    nds = self.dfa_trans[dfa_s].get(ph)
                    if nds is None:
                        continue
                    nphs = phs + (ph,)
                nc, key = cost + wa, (npos, nst, nds)
                if nc < best.get(key, float("inf")) - 1e-9:
                    best[key] = nc
                    heapq.heappush(pq, (nc, npos, nst, nds, nphs))
        return []

    def pronounce(self, word: str):
        phs = self.create_phonemes(word)
        return self.stresser.assign_stress(self.syllabifier.syllabify_or_legalize(phs)) if phs else None


# ---------------------------------------------------------------------------
# Pack-Driven Config & Declarative Model Loader
# ---------------------------------------------------------------------------
class PackConfig:
    def __init__(self, pack_dir: Path):
        self.pack_dir = pack_dir
        self.resources, self.speakers = {}, {}
        self.default_speaker, self.trim_start_sec, self.mute_silences = "hol", 0.015, True
        self.sr, self.hop_sec, self.warping_alpha = 24000, 0.005, 0.46
        self.n_mcep, self.n_bap, self.n_lf0, self.n_vuv = 40, 7, 1, 1
        self.max_voiced_hz, self.unvoiced_db, self.pf_beta, self.drc_type = 7000.0, -6.0, 0.221581, 2
        self.textnorm_params, self.chive_names = {"verbalizer_opts": [], "pauses": {}}, {}
        self._load_pipelines()
        self._load_frame_cfg()
        self._load_engine_cfg()
        self._load_tn_params()
        self._load_chive()
        self.lang = pack_dir.name.split("-", 1)[0].lower()

    def res(self, name: str, fb: str | None = None) -> Path | None:
        if name in self.resources and self.resources[name].is_file():
            return self.resources[name]
        if fb:
            cands = sorted(self.pack_dir.glob(fb))
            if cands:
                return cands[0]
        return None

    def _load_pipelines(self):
        p_cands = [p for p in sorted(self.pack_dir.glob("*.pipeline.pb")) if "backend" not in p.name]
        if (self.pack_dir / "pipeline.pb").exists():
            p_cands.append(self.pack_dir / "pipeline.pb")
        for pp in p_cands:
            for fn, wt, val in parse_pb(pp.read_bytes()):
                if fn == 1 and wt == 2:
                    d = {k: safe_str(v) for k, t, v in parse_pb(val) if t == 2 and k in (1, 2)}
                    sp = next((bytes(v) for k, t, v in parse_pb(val) if k == 3 and t == 2), b"")
                    if d.get(2) == "SilenceModificationStream" and sp:
                        for _ek, et, ev in parse_pb(sp):
                            if et == 2:
                                for mk, mt, mv in parse_pb(ev):
                                    if mk == 1 and mt == 2:
                                        op_id = next((rv for rk, rt, rv in parse_pb(mv) if rk == 1 and rt == 0), 0)
                                        dur = next((struct.unpack("<f", bytes(rv))[0] for rk, rt, rv in parse_pb(mv) if rk == 2 and rt == 5), self.trim_start_sec)
                                        if op_id == 1:
                                            self.trim_start_sec = dur
                elif fn == 3 and wt == 2:
                    rn = next((safe_str(v) for k, t, v in parse_pb(val) if k == 1 and t == 2), "")
                    rp = next((bytes(v) for k, t, v in parse_pb(val) if k == 3 and t == 2), b"")
                    if not rp or not rn:
                        continue
                    for s in pb_strings(rp):
                        cand = self.pack_dir / s
                        if cand.is_file() and rn not in self.resources:
                            self.resources[rn] = cand
                    if rn == "audio_manipulation_params":
                        for _ek, et, ev in parse_pb(rp):
                            if et == 2:
                                for ak, at, av in parse_pb(ev):
                                    if ak == 5 and at == 0:
                                        self.mute_silences = bool(av)
        bpt = self.pack_dir / "backend_pipeline.textproto"
        if bpt.exists():
            txt = bpt.read_text(encoding="utf-8", errors="replace")
            if md := re.search(r"speaker\s+([A-Za-z0-9_-]+);\s*sample rate\s+(\d+)", txt):
                self.default_speaker, self.sr = md.group(1), int(md.group(2))
            for sm in re.finditer(r"speakers\s*\{(.*?)\}", txt, re.S):
                blk = sm.group(1)
                sn = re.search(r'speaker:\s*"([^"]+)"', blk)
                gn = re.search(r'gender:\s*"([^"]+)"', blk)
                og = re.search(r"output_gain:\s*([0-9.eE+-]+)", blk)
                if sn:
                    self.speakers[sn.group(1)] = {
                        "gender": gn.group(1) if gn else "female",
                        "output_gain": float(og.group(1)) if og else 1.0,
                    }

    def _load_frame_cfg(self):
        if fp := self.res("acoustic_frame_config", "burdock_frame_config.pb"):
            for fn, wt, val in parse_pb(fp.read_bytes()):
                if fn == 1 and wt == 5:
                    self.hop_sec, = struct.unpack("<f", bytes(val))
                elif fn == 2 and wt == 0:
                    self.sr = int(val)
                elif fn == 3 and wt == 5:
                    self.warping_alpha, = struct.unpack("<f", bytes(val))
                elif fn in (7, 8, 9, 10) and wt == 2:
                    if cnt := next((sv for sf, st, sv in parse_pb(val) if sf == 1 and st == 0), None):
                        if fn == 7:
                            self.n_mcep = cnt
                        elif fn == 8:
                            self.n_bap = cnt
                        elif fn == 9:
                            self.n_lf0 = cnt
                        elif fn == 10:
                            self.n_vuv = cnt

    def _load_engine_cfg(self):
        ep = self.res("engine_config", "engine_config_*.pb")
        if ep:
            for fn, wt, val in parse_pb(ep.read_bytes()):
                if fn == 5 and wt == 2:
                    for sf, swt, sv in parse_pb(val):
                        if sf == 1 and swt == 2:
                            for vk, vt, vv in parse_pb(sv):
                                if vk == 1 and vt == 5:
                                    self.max_voiced_hz, = struct.unpack("<f", bytes(vv))
                                elif vk == 5 and vt == 5:
                                    self.unvoiced_db, = struct.unpack("<f", bytes(vv))
                                elif vk == 11 and vt == 5:
                                    self.pf_beta, = struct.unpack("<f", bytes(vv))
                                elif vk == 13 and vt == 0:
                                    self.drc_type = int(vv)

    def _load_tn_params(self):
        if tp := self.res("textnorm_params", "textnorm_params_*.pb"):
            for fn, wt, val in parse_pb(tp.read_bytes()):
                if fn == 3 and wt == 2:
                    self.textnorm_params["verbalizer_opts"].extend(
                        safe_str(sv) for sf, st, sv in parse_pb(val) if sf == 1 and st == 2
                    )
                elif fn == 5 and wt == 2:
                    pn = next((safe_str(sv) for sf, st, sv in parse_pb(val) if sf == 2 and st == 2), "")
                    pd = next((struct.unpack("<f", bytes(sv))[0] for sf, st, sv in parse_pb(val) if sf == 1 and st == 5), 0.0)
                    if pn:
                        self.textnorm_params["pauses"][pn] = pd

    def _load_chive(self):
        cp = self.pack_dir / "chive_model_fused.pb"
        if not cp.exists():
            return
        for fn, wt, val in parse_pb(cp.read_bytes()):
            if wt != 2:
                continue
            if fn == 12:
                for sf, swt, sv in parse_pb(val):
                    if sf == 1 and swt == 2:
                        if nm := next((safe_str(v) for k, t, v in parse_pb(sv) if k == 1 and t == 2), ""):
                            self.chive_names["acoustic_out"] = nm
            elif fn == 13:
                for sf, swt, sv in parse_pb(val):
                    if sf == 2 and swt == 2:
                        if nm := next((safe_str(v) for k, t, v in parse_pb(sv) if k == 1 and t == 2), ""):
                            self.chive_names["dur_sec_out"] = nm
            elif fn == 14:
                items = [sv for _sf, swt, sv in parse_pb(val) if swt == 2]
                keys = [("word_starts", "word_ends"), ("syl_starts", "syl_ends"), ("ph_starts", "ph_ends")]
                for idx, sv in enumerate(items[:3]):
                    for k, t, vbytes in parse_pb(sv):
                        if t == 2 and k in (1, 2):
                            if nm := next((safe_str(v) for sk, st, v in parse_pb(vbytes) if sk == 1 and st == 2), ""):
                                self.chive_names[keys[idx][k - 1]] = nm
            elif fn == 19:
                fmap = {2: "sentence", 3: "word", 4: "syllable", 5: "phoneme"}
                for sf, swt, sv in parse_pb(val):
                    if sf in fmap and swt == 2:
                        if nm := next((safe_str(v) for k, t, v in parse_pb(sv) if k == 1 and t == 2), ""):
                            self.chive_names[fmap[sf]] = nm
            elif fn == 21:
                for sf, swt, sv in parse_pb(val):
                    if sf == 1 and swt == 2:
                        if nm := next((safe_str(v) for k, t, v in parse_pb(sv) if k == 1 and t == 2), ""):
                            self.chive_names["style"] = nm
            elif fn == 22:
                for sf, swt, sv in parse_pb(val):
                    if swt == 2 and sf in (1, 2):
                        if nm := next((safe_str(v) for k, t, v in parse_pb(sv) if k == 1 and t == 2), ""):
                            self.chive_names["dur_override" if sf == 1 else "dur_scale"] = nm


class BurdockModel:
    def __init__(self, pack_dir: Path, burdock_dir: Path):
        self.pack_dir = pack_dir
        self.burdock_dir = burdock_dir
        self.pack_cfg = PackConfig(pack_dir)
        self.graph = json.loads((burdock_dir / "graph.json").read_text(encoding="utf-8"))
        self.wbytes = (burdock_dir / "weights.bin").read_bytes()
        self.sg = self.graph["subgraphs"][0]
        self.tensors_meta = self.sg["tensors"]
        self.consts, self.consts_i8 = {}, {}
        self._load_constants()
        self.tensor_map = self._resolve_tensors()
        self.punct_norm_map = self._load_punct_pb()
        self.speakers = {k: v["output_gain"] for k, v in self.pack_cfg.speakers.items()}
        self.phonology_spec = PhonologySpec(self.pack_cfg.res("phonology", "*_phonology.pb"))
        self.phonology = self.phonology_spec.phonemes
        self.phonology.setdefault("sil", {1: "sil", 10: 0})
        self.param_spec = self._load_params_pb()
        self.feature_layout = self._build_feature_layout()

        self.hlex = HamlexLexicon(p) if (p := self.pack_cfg.res("lexicon", "*.hlex.bin")) else None
        if self.hlex is not None:
            self.pack_cfg.lang = self.hlex.lang[:2]
        self.hcm = HomographClassifier(p) if (p := self.pack_cfg.res("homograph_classifier_model_resource", "homographs_model_*.bin")) else None
        self.vsm = VariantSelector(p, self.pack_cfg.res("variant_overrides", "variant_overrides_*.pb")) if (p := self.pack_cfg.res("variant_selection_model_data_resource", "variant_selection_model_*.bin")) else None
        self.g2p = G2pFstDecoder(p, self.phonology_spec) if (p := self.pack_cfg.res("learned_fst_g2p_mapper", "g2p_*.fst")) else None
        self.sbm = SentenceBoundarySplitter(p) if (p := self.pack_cfg.res("sentence_boundary_model_resource", "sb_model.bin")) else None
        af_f = self.pack_cfg.res("affix_word_splitter_grm", "affixes_*.far")
        af_p = self.pack_cfg.res("affix_word_splitter", "affixes_params_*.pb")
        self.affix = AffixWordSplitter(af_f, af_p, self.hlex, self.phonology) if (self.hlex and af_p) else None
        self.morph_tagger = SaftMorphTagger(p) if (p := self.pack_cfg.res("analyze_morphology_saft_portable_algo", "*_morphology")) else None
        self.disambiguator = DisambiguationClassifier(p, self.pack_cfg.res("homograph_mapping_grammar", "mapping_grammar_*.far")) if (p := self.pack_cfg.res("disambiguation_rules", "disambiguation_rules_*.pb")) else None
        rw_paths = []
        for rp in (self.pack_cfg.res("rewrite_early_algo", "regexp_rewrite_early.pb"), self.pack_cfg.res("rewrite_algo", "regexp_rewrite*.pb")):
            if rp and rp not in rw_paths:
                rw_paths.append(rp)
        self.rewriter = RegexpRewriter(rw_paths, self.punct_norm_map)
        self.roman = RomanNumeralClassifier(self.pack_cfg.res("classify_roman_numerals_grm_fst", "roman_numeral*.far"), self.pack_cfg.res("roman_numeral_context_words", "roman_numeral_contexts.pb"))
        self.lettuce = LettuceModel(self.pack_cfg.res("lettuce_model_resource", "lettuce_model.fb"), self.pack_cfg.res("lettuce_node_generator", "lettuce_node_generator_*.pb"))
        self.verbalizer = VerbalizeGrm(
            self.pack_cfg.res("verbalize_grm_fst", "verbalize*.far"),
            self.pack_cfg.res("serialization_spec", "*_verbalize_spec.pb"),
            self.pack_cfg.textnorm_params,
            self.pack_cfg.res("compound_pronounce_grm_fst", "*_pronounce.far"),
            lang=self.pack_cfg.lang,
        )
        self.normalizer = SemioticNormalizer(self.rewriter, self.roman, self.verbalizer, self.hlex, lang=self.pack_cfg.lang)

    def _load_constants(self):
        dm = {"FLOAT32": np.float32, "INT32": np.int32, "INT8": np.int8, "INT64": np.int64}
        for t in self.tensors_meta:
            if t["const_bytes"] > 0:
                off, sz = t["weights_bin_offset"], t["weights_bin_size"]
                arr = np.frombuffer(self.wbytes[off:off + sz], dtype=dm[t["dtype"]]).reshape(t["shape"]).copy()
                if t["dtype"] == "INT8" and t["quantization"]:
                    qs = np.float32(t["quantization"]["scales"][0])
                    if arr.ndim == 2:
                        self.consts_i8[t["index"]] = (arr.copy(), qs, arr.astype(np.int32).sum(axis=1))
                    arr = arr.astype(np.float32) * qs
                self.consts[t["index"]] = arr
            elif t.get("is_variable"):
                self.consts[t["index"]] = np.zeros(t["shape"] or [1], dtype=dm.get(t["dtype"], np.float32))

    def _resolve_tensors(self) -> dict[str, int]:
        bn = {t["name"]: t["index"] for t in self.tensors_meta}
        ins, outs = self.sg["inputs"], self.sg["outputs"]
        cn = self.pack_cfg.chive_names
        dur_frm = next(
            (op["outputs"][1] for op in self.sg["operators"]
             if op["op"] == "CUSTOM:MODIFY_AND_ROUND_DURATIONS" and len(op["outputs"]) > 1),
            95,
        )
        def g(k, fb):
            nm = cn.get(k)
            return bn[nm] if (nm and nm in bn) else fb

        return {
            "word_starts": g("word_starts", ins[0]),
            "word_ends": g("word_ends", ins[1]),
            "syl_starts": g("syl_starts", ins[2]),
            "syl_ends": g("syl_ends", ins[3]),
            "ph_starts": g("ph_starts", ins[4]),
            "ph_ends": g("ph_ends", ins[5]),
            "sentence": g("sentence", ins[6]),
            "word": g("word", ins[7]),
            "style": g("style", ins[8]),
            "syllable": g("syllable", ins[9]),
            "phoneme": g("phoneme", ins[10]),
            "dur_override": g("dur_override", ins[11]),
            "dur_scale": g("dur_scale", ins[12]),
            "acoustic_out": g("acoustic_out", outs[-1]),
            "dur_sec_out": g("dur_sec_out", outs[0] if len(outs) > 1 else 94),
            "dur_frames_out": dur_frm,
        }

    def _load_punct_pb(self) -> dict[str, str]:
        pp = self.pack_dir / "punctuation.pb"
        if not pp.exists():
            return {}
        cmap = {}
        for fn, wt, val in parse_pb(pp.read_bytes()):
            if fn == 1 and wt == 2:
                d = {sf: bytes(sv).decode("utf-8", "replace") for sf, st, sv in parse_pb(val) if st == 2}
                if 1 in d:
                    cmap[d[1]] = d.get(2, "")
        return cmap

    def _load_params_pb(self):
        f1, f2 = [], defaultdict(list)
        for fn, wt, val in parse_pb((self.pack_dir / "burdock_model.params.pb").read_bytes()):
            if fn == 1 and wt == 2:
                f1.append({k: v for k, _, v in parse_pb(val)})
            elif fn == 2 and wt == 2:
                fk, ent = None, {}
                for k, st, sv in parse_pb(val):
                    if k == 1 and st == 2:
                        fk = tuple((sk, sv2) for sk, _, sv2 in parse_pb(sv))
                    elif st == 2:
                        ent[k] = safe_str(sv)
                    elif st == 0:
                        ent[k] = sv
                f2[fk].append(ent.get(3, ent.get(4)))
        return {"f1": f1, "f2": dict(f2)}

    def _build_feature_layout(self) -> dict[int, dict]:
        layout = {}
        for fam in (1, 3, 4, 5):
            col, bs, cs, ss = 0, {}, {}, {}
            f1b = defaultdict(list)
            for d in self.param_spec["f1"]:
                if d.get(12) == fam and d.get(9, 0) == 0:
                    f1b[d[13]].append(d.get(3, 0))
            for fid in sorted(f1b):
                for ctx in sorted(f1b[fid]):
                    bs[(fid, ctx)] = col
                    col += 1
            f2c = defaultdict(list)
            for fk, vals in self.param_spec["f2"].items():
                kd = dict(fk)
                if kd.get(12) == fam:
                    f2c[kd[13]].append((kd.get(3, kd.get(2, 0)), vals))
            for fid in sorted(f2c):
                for ctx, vals in sorted(f2c[fid], key=lambda x: x[0]):
                    cs[(fid, ctx)] = (col, vals)
                    col += len(vals)
            f1s = defaultdict(list)
            for d in self.param_spec["f1"]:
                if d.get(12) == fam and d.get(9, 0) == 1:
                    f1s[d[13]].append(d.get(3, 0))
            for fid in sorted(f1s):
                for ctx in sorted(f1s[fid]):
                    ss[(fid, ctx)] = col
                    col += 1
            layout[fam] = {"dim": col, "bin": bs, "cat": cs, "scl": ss}
        return layout


# ---------------------------------------------------------------------------
# Multi-Op NumPy Execution Engine for burdock_valerian_model
# ---------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _apply_act(x, a: int):
    if a == 0:
        return x
    if a == 1:
        return np.maximum(0.0, x)
    if a == 2:
        return np.clip(x, -1.0, 1.0)
    if a == 3:
        return np.clip(x, 0.0, 6.0)
    return np.tanh(x)


def op_unroll_broadcast_idx(ins) -> np.ndarray:
    if len(ins) == 2:
        c = np.maximum(0, np.asarray(ins[1], dtype=np.int64).ravel() - np.asarray(ins[0], dtype=np.int64).ravel())
    else:
        c = np.maximum(0, np.rint(np.asarray(ins[0], dtype=np.float64)).astype(np.int64).ravel())
    return np.repeat(np.arange(c.size, dtype=np.int32), c)


def op_durations_to_idx(durs):
    d = np.maximum(0, np.rint(np.asarray(durs, dtype=np.float64)).astype(np.int32).ravel())
    ends = np.cumsum(d, dtype=np.int32)
    return ends - d, ends


def op_coarse_coding(lengths, k: int, pad: int, mode: str = "cosine", radius: float = 2.0) -> np.ndarray:
    lens = np.maximum(0, np.rint(np.asarray(lengths, dtype=np.float64)).astype(np.int32).ravel())
    out = np.zeros((int(lens.sum()), 1, int(k)), dtype=np.float32)
    bins = np.arange(int(k), dtype=np.float64)[None, :]
    cur = 0
    for L in lens:
        if L <= 0:
            continue
        if k == 1:
            feats = np.arange(L, dtype=np.float32)[:, None]
        else:
            pos = np.zeros(L) if L == 1 else (np.arange(L, dtype=np.float64) / float(L - 1))
            diff = pos[:, None] * float(k - 1) - bins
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


def op_cubic_interpolate(inp, resize_dims) -> np.ndarray:
    """Eigen::SplineFitting<Eigen::Spline<float, 1, -1>>::Interpolate + evaluate."""
    y = np.asarray(inp, dtype=np.float32).reshape(-1)
    n, new_len = y.size, int(np.asarray(resize_dims).ravel()[0])
    if n <= 1:
        return np.full((new_len, 1, 1), y[0] if n == 1 else 0.0, dtype=np.float32)
    deg = min(3, n - 1)
    u = np.arange(n, dtype=np.float32) / np.float32(n - 1)
    u[-1] = np.float32(1.0)
    knots = np.zeros(n + deg + 1, dtype=np.float64)
    knots[:deg + 1] = float(u[0])
    knots[n:] = float(u[-1])
    for j in range(1, n - deg):
        knots[j + deg] = float(np.mean(u[j:j + deg]))

    def basis(t: float):
        if t <= knots[deg]:
            s = deg
        elif t >= knots[n]:
            s = n - 1
        else:
            s = int(np.searchsorted(knots[deg:n + 1], t, side="right")) + deg - 1
        N, left, right = np.zeros(deg + 1), np.zeros(deg + 1), np.zeros(deg + 1)
        N[0] = 1.0
        for j in range(1, deg + 1):
            left[j] = t - knots[s + 1 - j]
            right[j] = knots[s + j] - t
            saved = 0.0
            for r in range(j):
                denom = right[r + 1] + left[j - r]
                tmp = N[r] / denom if denom != 0.0 else 0.0
                N[r] = saved + right[r + 1] * tmp
                saved = left[j - r] * tmp
            N[j] = saved
        return s, N

    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        s, N = basis(float(u[i]))
        A[i, s - deg:s + 1] = N
    ctrl = np.linalg.solve(A, y.astype(np.float64))
    u_eval = np.array([1.0], np.float32) if new_len == 1 else (np.arange(new_len, dtype=np.float32) / np.float32(new_len - 1))
    u_eval[-1] = np.float32(1.0)
    out = np.empty(new_len, dtype=np.float32)
    for j in range(new_len):
        s, N = basis(float(u_eval[j]))
        out[j] = float(N @ ctrl[s - deg:s + 1])
    return out.reshape(new_len, 1, 1)


def op_modify_and_round_durations(pred_sec, dur_ovr, dur_scl, fs_arr, p2s_arr):
    pred = np.asarray(pred_sec, dtype=np.float64).ravel()
    ovr = np.asarray(dur_ovr, dtype=np.float64).ravel()
    scl = np.asarray(dur_scl, dtype=np.float64).ravel()
    dt = float(np.asarray(fs_arr).ravel()[0])
    p2s = np.asarray(p2s_arr, dtype=np.int64).ravel()
    ns = int(p2s.max()) + 1 if p2s.size > 0 else 0
    psec, pfrm = np.zeros(pred.size, np.float32), np.zeros(pred.size, np.int32)
    ssec, sfrm = np.zeros(ns, np.float32), np.zeros(ns, np.int32)
    res = 0.0
    for i in range(pred.size):
        d = ovr[i] if (ovr.size == pred.size and ovr[i] > 0.0) else pred[i]
        s = scl[i] if scl.size == pred.size else (scl[0] if scl.size == 1 else 1.0)
        cl = max(res + d * s, dt)
        nf = int(round(cl / dt))
        rf = float(np.float32(nf) * np.float32(dt))
        psec[i], pfrm[i] = rf, nf
        ssec[p2s[i]] += rf
        sfrm[p2s[i]] += nf
        res = cl - rf
    return psec.reshape(-1, 1, 1), pfrm, ssec.reshape(-1, 1, 1), sfrm


def _c_round(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def _c_round_arr(a: np.ndarray) -> np.ndarray:
    return np.where(a >= 0.0, np.floor(a + 0.5), np.ceil(a - 0.5))


def asymmetric_quantize_floats(x_2d: np.ndarray):
    B, K = x_2d.shape
    xq, scales, zps = np.zeros((B, K), np.int8), np.empty(B, np.float32), np.zeros(B, np.int32)
    for b in range(B):
        row = x_2d[b]
        rmin, rmax = float(min(0.0, float(row.min()))), float(max(0.0, float(row.max())))
        if rmin == rmax:
            scales[b] = np.float32(1.0)
            continue
        qs = (rmax - rmin) / 255.0
        inv_s = np.float32(1.0 / qs)
        zp_d = (-128.0 - rmin / qs) if (128.0 + abs(rmin / qs) < 127.0 + abs(rmax / qs)) else (127.0 - rmax / qs)
        zp = -128 if zp_d <= -128.0 else (127 if zp_d >= 127.0 else _c_round(zp_d))
        scales[b], zps[b] = np.float32(qs), zp
        xq[b] = np.clip(_c_round_arr(row.astype(np.float32) * inv_s + np.float32(zp)), -128.0, 127.0).astype(np.int8)
    return xq, scales, zps


def hybrid_matmul(x: np.ndarray, wf: np.ndarray, wi8, bias=None, use_hybrid: bool = True) -> np.ndarray:
    pref, x2 = x.shape[:-1], x.reshape(-1, x.shape[-1])
    if use_hybrid and wi8 is not None:
        w8, ws, rsums = wi8
        xq, xs, zps = asymmetric_quantize_floats(x2)
        acc = xq.astype(np.int32) @ w8.T.astype(np.int32) - zps[:, None] * rsums[None, :]
        out = acc.astype(np.float32) * (xs * np.float32(ws))[:, None]
    else:
        out = x2 @ wf.T
    if bias is not None:
        out = out + bias.reshape(1, -1)
    return out.reshape(*pref, wf.shape[0]).astype(np.float32)


def op_fused_seq_lstm(x, wi, b, wr, pw=None, order="ifoc", wii=None, wri=None, pwi=None, hyb=True):
    T, C = x.shape[0], b.size // 4
    P = pw.shape[0] if pw is not None else wr.shape[1]
    h, c, out = np.zeros((1, P), np.float32), np.zeros((1, C), np.float32), np.empty((T, 1, P), np.float32)
    xp = hybrid_matmul(x.reshape(T, x.shape[2]), wi, wii, bias=b, use_hybrid=hyb)
    for t in range(T):
        g = xp[t:t + 1] + hybrid_matmul(h, wr, wri, use_hybrid=hyb)
        q0, q1, q2, q3 = g[:, :C], g[:, C:2*C], g[:, 2*C:3*C], g[:, 3*C:]
        if order == "ifoc":
            i, f, o, cg = _sigmoid(q0), _sigmoid(q1), _sigmoid(q2), np.tanh(q3)
        elif order == "ifco":
            i, f, cg, o = _sigmoid(q0), _sigmoid(q1), np.tanh(q2), _sigmoid(q3)
        else:
            i, cg, f, o = _sigmoid(q0), np.tanh(q1), _sigmoid(q2), _sigmoid(q3)
        c = f * c + i * cg
        m = o * np.tanh(c)
        h = hybrid_matmul(m, pw, pwi, use_hybrid=hyb) if pw is not None else m
        out[t] = h
    return out


def op_sequence_rnn(x, wi, wr, b, hi=None, act=0, wii=None, wri=None, hyb=True):
    T, H = x.shape[0], b.size
    h = np.array(hi, np.float32).reshape(1, H) if hi is not None else np.zeros((1, H), np.float32)
    out = np.empty((T, 1, H), np.float32)
    xp = hybrid_matmul(x.reshape(T, x.shape[2]), wi, wii, bias=b, use_hybrid=hyb)
    for t in range(T):
        h = _apply_act(xp[t:t + 1] + hybrid_matmul(h, wr, wri, use_hybrid=hyb), act)
        out[t] = h
    return out


def run_burdock_graph(model: BurdockModel, feed: dict[int, np.ndarray], coarse_mode="cosine", coarse_radius=2.0,
                      lstm_order="ifoc", use_hybrid: bool = True, return_tids=(90, 94, 95, 190)) -> dict[int, np.ndarray]:
    env = dict(model.consts)
    env.update(feed)
    for op in model.sg["operators"]:
        nm, it, oi, opts = op["op"], op["inputs"], op["outputs"], op["builtin_options"]
        ins = [env.get(i) if i >= 0 else None for i in it]
        if nm == "ADD":
            env[oi[0]] = _apply_act(ins[0] + ins[1], opts.get("FusedActivationFunction", 0))
        elif nm == "SUB":
            env[oi[0]] = _apply_act(ins[0] - ins[1], opts.get("FusedActivationFunction", 0))
        elif nm == "MUL":
            env[oi[0]] = _apply_act(ins[0] * ins[1], opts.get("FusedActivationFunction", 0))
        elif nm == "FULLY_CONNECTED":
            wi8 = model.consts_i8.get(it[1]) if opts.get("AsymmetricQuantizeInputs") else None
            env[oi[0]] = _apply_act(hybrid_matmul(ins[0], ins[1], wi8, ins[2], use_hybrid), opts.get("FusedActivationFunction", 0))
        elif nm == "GATHER":
            env[oi[0]] = np.take(ins[0], np.asarray(ins[1], np.int64), axis=opts.get("Axis", 0))
        elif nm == "CONCATENATION":
            env[oi[0]] = _apply_act(np.concatenate(ins, axis=opts.get("Axis", -1)), opts.get("FusedActivationFunction", 0))
        elif nm == "TILE":
            env[oi[0]] = np.tile(ins[0], np.asarray(ins[1], np.int64).ravel())
        elif nm == "SUM":
            env[oi[0]] = np.sum(ins[0], axis=tuple(int(a) for a in np.asarray(ins[1]).ravel()), keepdims=bool(opts.get("KeepDims", False)))
        elif nm == "SHAPE":
            env[oi[0]] = np.array(ins[0].shape, dtype=np.int32)
        elif nm == "SPLIT":
            parts = np.split(ins[1], int(opts.get("NumSplits", len(oi))), axis=int(np.asarray(ins[0]).ravel()[0]))
            for oid, p in zip(oi, parts):
                env[oid] = p
        elif nm == "SPLIT_V":
            parts = np.split(ins[0], np.cumsum(np.asarray(ins[1], np.int64).ravel()[:-1]), axis=int(np.asarray(ins[2]).ravel()[0]))
            for oid, p in zip(oi, parts):
                env[oid] = p
        elif nm == "RESHAPE":
            ns = opts["NewShape"] if "NewShape" in opts else [int(x) for x in np.asarray(ins[1]).ravel()]
            env[oi[0]] = ins[0].reshape(tuple(ns))
        elif nm == "RANGE":
            st, lm, dl = [np.asarray(x).item() for x in ins[:3]]
            env[oi[0]] = np.arange(st, lm, dl, dtype=ins[0].dtype)
        elif nm == "CUSTOM:CUBIC_INTERPOLATE":
            env[oi[0]] = op_cubic_interpolate(ins[0], ins[1])
        elif nm == "CUSTOM:UNROLL_BROADCAST_IDX":
            env[oi[0]] = op_unroll_broadcast_idx(ins)
        elif nm == "CUSTOM:COARSE_CODING":
            env[oi[0]] = op_coarse_coding(ins[0], int(np.asarray(ins[1]).ravel()[0]), int(np.asarray(ins[2]).ravel()[0]), coarse_mode, coarse_radius)
        elif nm == "CUSTOM:FUSED_SEQ_LSTM":
            env[oi[0]] = op_fused_seq_lstm(
                ins[0], ins[1], ins[2], ins[3], ins[4], lstm_order,
                model.consts_i8.get(it[1]), model.consts_i8.get(it[3]),
                model.consts_i8.get(it[4]) if len(it) > 4 and it[4] >= 0 else None, use_hybrid,
            )
        elif nm == "UNIDIRECTIONAL_SEQUENCE_RNN":
            aq = bool(opts.get("AsymmetricQuantizeInputs"))
            env[oi[0]] = op_sequence_rnn(
                ins[0], ins[1], ins[2], ins[3], ins[4] if len(ins) > 4 else None,
                opts.get("FusedActivationFunction", 0),
                model.consts_i8.get(it[1]) if aq else None, model.consts_i8.get(it[2]) if aq else None, use_hybrid,
            )
        elif nm == "CUSTOM:MODIFY_AND_ROUND_DURATIONS":
            env[oi[0]], env[oi[1]], env[oi[2]], env[oi[3]] = op_modify_and_round_durations(ins[0], ins[1], ins[2], ins[3], ins[4])
        elif nm == "CUSTOM:DURATIONS_TO_IDX":
            env[oi[0]], env[oi[1]] = op_durations_to_idx(ins[0])
        else:
            raise NotImplementedError(f"Op {op['index']} {nm}")
    return {oid: env[oid] for oid in (set(model.sg["outputs"]) | set(return_tids)) if oid in env}


# ---------------------------------------------------------------------------
# Linguistic Frontend & Declarative Feature Builder
# ---------------------------------------------------------------------------
SYNTAX_NAMES = (
    "UNSPECIFIED", "FUNCTION", "CONTENT", "NAME", "PLACE", "FOREIGN",
    "FIRST_NAME", "LAST_NAME", "FUNCTION_NR", "FUNCTION_AR",
    "FOREIGN_FUNCTION_AR", "SILENCE", "SPELLING_EXCEPTION", "LSEQ_EXCEPTION",
    "LETTER", "FOREIGN_LETTER", "NON_PHONOTACTIC",
)


def is_content_syntax(s: int) -> bool:
    return s >= 16 or bool((0x30FD >> s) & 1)


def word_type_from_syntax(s: int) -> str:
    return "CONTENT" if is_content_syntax(s) else (SYNTAX_NAMES[s] if 0 <= s < len(SYNTAX_NAMES) else "UNSPECIFIED")


def punctuation_name(tok: str) -> str:
    if not tok:
        return "OTHER"
    if tok in ("...", "\u2026"):
        return "ELLIPSIS"
    if tok in ("--", "---", "\u2014"):
        return "EM_DASH"
    return {
        ".": "PERIOD", ",": "COMMA", '"': "DOUBLEQUOTE", "'": "SINGLEQUOTE",
        "!": "EXCLAIMATIONMARK", ":": "COLON", ";": "SEMICOLON", "?": "QUESTIONMARK", "PUNCT": "PUNCT",
    }.get(tok, "OTHER")


IPA_TO_XSAMPA = {
    "\u0251": "A:", "\u0251\u02d0": "A:", "\u00e6": "{", "\u028c": "V", "\u0254": "O:", "\u0254\u02d0": "O:",
    "a\u028a": "aU", "a\u026a": "aI", "\u0259": "@", "\u025a": "@`", "\u025d": "@`", "\u025b": "E",
    "e\u026a": "eI", "\u026a": "I", "i": "i:", "i\u02d0": "i:", "o\u028a": "oU", "\u0254\u026a": "OI",
    "\u028a": "U", "u": "u:", "u\u02d0": "u:", "b": "b", "t\u0283": "tS", "d": "d",
    "\u00f0": "D", "f": "f", "\u0261": "g", "g": "g", "h": "h", "d\u0292": "dZ",
    "k": "k", "l": "l", "m": "m", "n": "n", "\u014b": "N", "p": "p",
    "\u0279": "r\\", "r": "r\\", "s": "s", "\u0283": "S", "t": "t", "\u03b8": "T",
    "v": "v", "w": "w", "j": "j", "z": "z", "\u0292": "Z", "\u027e": "t", "\u0294": "t",
}


def _pronounce_token(m: BurdockModel, tok: str, canonical_id: str | None = None,
                     use_g2p: bool = True, use_affix: bool = True,
                     allow_espeak: bool = False) -> tuple[list[list[tuple[list[str], int]]], dict, str]:
    lw = tok.split("_", 1)[0] if ("_" in tok and canonical_id is None) else tok
    cid = canonical_id or (tok if "_" in tok else None)
    if m.hlex is not None:
        if cid:
            if not cid.lower().startswith(lw.lower() + "_") and cid.lower() != lw.lower():
                cw = cid.split("_", 1)[0]
                rl = m.hlex.lookup_with_label(cw, cid)
            else:
                rl = m.hlex.lookup_with_label(lw, cid)
            if rl is not None:
                return rl[0], rl[1], f"hlex({cid})"
        res = m.hlex.lookup(lw)
        if res is not None:
            return res["lists"][0], res["meta"], "hlex"

    if use_affix and m.affix is not None:
        af = m.affix.pronounce(lw, g2p=m.g2p if use_g2p else None)
        if af is not None:
            return [af[0]], af[1], af[2]

    if use_g2p and m.g2p is not None:
        syls = m.g2p.pronounce(lw)
        if syls:
            return [syls], {}, "g2p_fst"

    if m.pack_cfg.lang == "nl" and lw in ("'t", "'s", "'k", "'n", "'m"):
        mp = {"'t": (["@", "t"], 100), "'s": (["s"], 100), "'k": (["k"], 100), "'n": (["@", "n"], 100), "'m": (["@", "m"], 100)}
        return [[mp[lw]]], {"syntax": 9}, "clitic"

    if allow_espeak and shutil.which("espeak-ng"):
        res = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", lw],
                             capture_output=True, text=True, timeout=5)
        ipa = res.stdout.strip()
        phs, i = [], 0
        while i < len(ipa):
            if ipa[i:i + 2] in IPA_TO_XSAMPA:
                phs.append(IPA_TO_XSAMPA[ipa[i:i + 2]])
                i += 2
            elif ipa[i] in IPA_TO_XSAMPA:
                phs.append(IPA_TO_XSAMPA[ipa[i]])
                i += 1
            else:
                i += 1
        if phs:
            syls = m.g2p.stresser.assign_stress(m.g2p.syllabifier.syllabify_or_legalize(phs)) if m.g2p else [(phs, 101)]
            return [syls], {}, "espeak"

    return [], {}, "none"


def _append_possessive_s(syls: list[tuple[list[str], int]]) -> list[tuple[list[str], int]]:
    out = [list(s) for s in syls]
    lp, ls = out[-1]
    lph = lp[-1]
    if lph in ("s", "z", "S", "Z", "tS", "dZ"):
        out.append((["@", "z"], 100))
    elif lph in ("p", "t", "k", "f", "T"):
        out[-1] = (lp + ["s"], ls)
    else:
        out[-1] = (lp + ["z"], ls)
    return [(p, s) for p, s in out]


def text_to_word_syllables(m: BurdockModel, text: str, xsampa: str | None = None,
                           use_g2p: bool = True, use_affix: bool = True,
                           use_stage_cd: bool = True, allow_espeak: bool = False,
                           debug_log=None):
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

    if use_stage_cd:
        norm_toks = m.normalizer.normalize(text)
    else:
        norm_toks = []
        pieces = re.findall(r"'?[A-Za-z\u00C0-\u024F0-9]+(?:[-'][A-Za-z\u00C0-\u024F0-9]+)*|\.\.\.|---|--|[.,!?;:\"'\u2014\u2026#]", m.rewriter.rewrite(text))
        for pc in pieces:
            if re.match(r"^'?[A-Za-z\u00C0-\u024F0-9]", pc) or pc == "#":
                norm_toks.append({"raw": pc, "words": [pc], "sem": "word", "punct": None})
            elif norm_toks:
                norm_toks[-1]["punct"] = pc

    rtoks, ltoks, sems, tpuncts, chints = [], [], [], [], []
    for nt in norm_toks:
        for wi, w in enumerate(nt["words"]):
            bw, hint = (w.split("_", 1)[0], w) if "_" in w else (w, None)
            has_hy = ("-" in bw) and (m.hlex is None or m.hlex.lookup(bw.lower()) is None)
            if has_hy and use_affix and m.affix is not None and m.affix.pronounce(bw.lower(), g2p=m.g2p if use_g2p else None) is not None:
                has_hy = False
            if has_hy:
                parts = [p for p in bw.split("-") if p]
                for pi, pt in enumerate(parts):
                    rtoks.append(pt)
                    ltoks.append(pt.lower())
                    sems.append(nt["sem"])
                    chints.append(None)
                    tpuncts.append(nt.get("punct") if (wi == len(nt["words"]) - 1 and pi == len(parts) - 1) else None)
            else:
                rtoks.append(bw)
                ltoks.append(bw.lower())
                sems.append(nt["sem"])
                chints.append(hint)
                tpuncts.append(nt.get("punct") if wi == len(nt["words"]) - 1 else None)

    if not rtoks:
        return []

    # Stage C1: SAFT Portable Morphology Tagger
    stags = m.morph_tagger.tag(rtoks) if (use_stage_cd and m.morph_tagger is not None) else [("X", "NN")] * len(rtoks)

    # Stage C2: Non-Geo AmbiguityClassifier + LSEQ + HCM0 -> Hamlex / Affix / G2P
    resolved = []
    for idx, (rtok, tok) in enumerate(zip(rtoks, ltoks)):
        cid, dsrc = chints[idx], ""
        if cid is None:
            if use_stage_cd and m.disambiguator is not None:
                dr = m.disambiguator.resolve(idx, rtoks, ltoks, sems, stags, m.hcm)
                if dr is not None:
                    if dr[0] == "grammar" and dr[1] == "LSEQ":
                        lfst = m.disambiguator.mapping_fsts.get("LSEQ")
                        sp = fst_compose_shortest(lfst, rtok.encode("utf-8")) if lfst else None
                        ml = re.search(r'"([A-Za-z\']+)"', sp) if sp else None
                        lts = [f"{c.lower()}_letter" for c in (ml.group(1) if ml else rtok) if c.isalpha()]
                        lsyls = []
                        for lt in lts:
                            lv, _, _ = _pronounce_token(m, lt.split("_", 1)[0], canonical_id=lt, use_g2p=use_g2p, use_affix=use_affix)
                            if lv:
                                lsyls.extend(lv[0][0])
                        if lsyls:
                            resolved.append((tok, [lsyls], "LSEQ", {"syntax": 13}, "LSEQ", stags[idx]))
                            continue
                    else:
                        cid, dsrc = dr[1], "rule:"
            elif m.hcm is not None:
                cid = m.hcm.resolve(idx, rtoks, ltoks, pos_tags=[t[1] for t in stags])

        vl, meta, src = _pronounce_token(m, tok, cid, use_g2p, use_affix, allow_espeak)
        if not vl and tok.endswith("'s") and len(tok) > 2:
            bv, meta, src = _pronounce_token(m, tok[:-2], None, use_g2p, use_affix, allow_espeak)
            if bv:
                vl = [_append_possessive_s(bv[0])]
                src += "+'s"
        if not vl:
            raise ValueError(f"Word {tok!r} could not be pronounced via Hamlex/Affix/G2P. Pass --xsampa \"...\".")
        meta = dict(meta)
        if meta.get("syntax", 0) == 0:
            meta["syntax"] = fpos_to_syntax(stags[idx][1])
        resolved.append((tok, vl, cid, meta, dsrc + src, stags[idx]))

    # Pass 2: Variant selection (VSM0 with SAFT fPOS SYNTAX-TAG)
    bare = [(tok, vl[0]) for tok, vl, _, _, _, _ in resolved]
    for idx, (tok, vl, cid, meta, src, (pc, fp)) in enumerate(resolved):
        ci = 0
        if len(vl) > 1:
            vi = None
            if m.vsm is not None:
                wid_hint = cid or (f"{tok}_{meta['labels'][0]}" if meta.get("labels") else tok)
                tmp_w = [("sil", [(["sil"], 100)])] + bare + [("sil", [(["sil"], 100)])]
                vi = m.vsm.select(wid_hint, idx + 1, tmp_w, m.phonology, syntax_tag=fp)
            if vi is not None and 0 <= vi < len(vl):
                ci = vi
            elif m.pack_cfg.lang == "en" and tok == "a":
                ci = 1
            elif m.pack_cfg.lang == "en" and tok == "the":
                nxt_ph = resolved[idx + 1][1][0][0][0][0] if idx + 1 < len(resolved) else ""
                ci = 0 if m.phonology.get(nxt_ph, {}).get(10, 0) else 1
            bare[idx] = (tok, vl[ci])

        if debug_log is not None:
            vi_s = f" var={ci}/{len(vl)}" if len(vl) > 1 else ""
            print(
                f"  [frontend] {rtoks[idx]!r:15s} pos={pc}/{fp:4s} sem={sems[idx]:8s} "
                f"src={src:18s}{vi_s} syn={word_type_from_syntax(meta['syntax'])} -> {bare[idx][1]}",
                file=debug_log,
            )

    out = []
    for idx, (tok, syls) in enumerate(bare):
        meta = dict(resolved[idx][3])
        tp = tpuncts[idx]
        if idx == len(bare) - 1 and tp is not None:
            meta["end_punct"] = punctuation_name(tp)
        out.append((tok, syls, meta))
        if idx < len(bare) - 1 and tp is not None:
            pn = punctuation_name(tp)
            if pn in ("COMMA", "SEMICOLON", "COLON", "EM_DASH"):
                out.append(("sil", [(["sil"], 100)], {"syntax": 11, "punct": pn}))
    return out


def build_feature_feeds(m: BurdockModel, words_syls, speaker: str | None = None,
                        dur_scale: float = 1.0, end_sil_sec: float = 0.35):
    speaker = speaker or m.pack_cfg.default_speaker
    nw = [(x[0], x[1], x[2]) if len(x) == 3 else (x[0], x[1], {"syntax": 0}) for x in words_syls]
    ep = nw[-1][2].get("end_punct", "OTHER") if nw else "OTHER"
    all_w = (
        [("sil", [(["sil"], 100)], {"syntax": 11, "punct": "OTHER"})]
        + nw
        + [("sil", [(["sil"], 100)], {"syntax": 11, "punct": ep})]
    )

    ss, se, ps, pe = [], [], [], []
    fsyls, fphs = [], []
    for wi, (_, syls, _) in enumerate(all_w):
        ss.append(len(fsyls))
        for si, (phs, st) in enumerate(syls):
            ps.append(len(fphs))
            s_idx = len(fsyls)
            fsyls.append((phs, st, wi, si, len(syls)))
            for pi, p in enumerate(phs):
                fphs.append((p, s_idx, wi, pi, len(phs)))
            pe.append(len(fphs))
        se.append(len(fsyls))

    W, S, P, L = len(all_w), len(fsyls), len(fphs), m.feature_layout

    def scat(arr, row, fam, fid, ctx, val):
        slot = L[fam]["cat"].get((fid, ctx))
        if slot and val in slot[1]:
            arr[row, 0, slot[0] + slot[1].index(val)] = 1.0

    def sbin(arr, row, fam, fid, ctx, cond):
        col = L[fam]["bin"].get((fid, ctx))
        if col is not None and cond:
            arr[row, 0, col] = 1.0

    def sscl(arr, row, fam, fid, ctx, val):
        col = L[fam]["scl"].get((fid, ctx))
        if col is not None:
            arr[row, 0, col] = float(_sigmoid(float(val)))

    # 1. Sentence [1, 1, D_sent]
    sx = np.zeros((1, 1, L[3]["dim"]), np.float32)
    scat(sx, 0, 3, 16, 0, m.pack_cfg.speakers.get(speaker, {}).get("gender", "female"))
    scat(sx, 0, 3, 94, 0, speaker)
    sscl(sx, 0, 3, 36, 0, 1 + sum(1 for w in nw if w[0] == "sil"))

    # 2. Word [W, 1, D_word]
    wx = np.zeros((W, 1, L[5]["dim"]), np.float32)
    is_sw = [w[0] == "sil" for w in all_w]
    wt = [word_type_from_syntax(w[2].get("syntax", 0)) for w in all_w]

    def _prec_p(j: int) -> str:
        if is_sw[j]:
            return "WORD_IS_SIL"
        if j > 0 and is_sw[j - 1]:
            return all_w[j - 1][2].get("punct", "OTHER")
        return "none"

    def _succ_p(j: int) -> str:
        if is_sw[j]:
            return "WORD_IS_SIL"
        if j + 1 < W and is_sw[j + 1]:
            return all_w[j + 1][2].get("punct", "OTHER")
        return "none"

    for wi in range(W):
        for c, wj in enumerate((wi, wi + 1, wi + 2)):
            if wj < W:
                pp_tag, sp_tag = _prec_p(wj), _succ_p(wj)
                scat(wx, wi, 5, 86, c, pp_tag if pp_tag in L[5]["cat"][(86, c)][1] else "OTHER")
                scat(wx, wi, 5, 96, c, sp_tag if sp_tag in L[5]["cat"][(96, c)][1] else "OTHER")
                if not is_sw[wj]:
                    scat(wx, wi, 5, 112, c, wt[wj])
                sscl(wx, wi, 5, 62, c, len(all_w[wj][1]))
            else:
                sscl(wx, wi, 5, 62, c, 0)
        if is_sw[wi]:
            sb = sum(1 for k in range(1, wi) if is_sw[k])
            sa = sum(1 for k in range(wi + 1, W - 1) if is_sw[k])
            smap = {39: 0, 44: sb, 49: 0, 52: 0, 57: sa, 61: 0, 75: 0, 77: 0}
        else:
            cb = wb = ca = wa = nc = pc = 0
            for k in range(wi - 1, 0, -1):
                if is_sw[k]:
                    break
                wb += 1
                if wt[k] == "CONTENT":
                    cb += 1
                    pc = pc or (wi - k)
            for k in range(wi + 1, W - 1):
                if is_sw[k]:
                    break
                wa += 1
                if wt[k] == "CONTENT":
                    ca += 1
                    nc = nc or (k - wi)
            sb = sum(1 for k in range(1, wi) if is_sw[k])
            sa = sum(1 for k in range(wi + 1, W - 1) if is_sw[k])
            smap = {39: cb, 44: sb, 49: wb, 52: ca, 57: sa, 61: wa, 75: nc, 77: pc}
        for fd, v in smap.items():
            sscl(wx, wi, 5, fd, 0, v)

    # 3. Syllable [S, 1, D_syl]
    yx = np.zeros((S, 1, L[4]["dim"]), np.float32)
    vows = set(L[4]["cat"][(106, 0)][1]) if (106, 0) in L[4]["cat"] else set()
    ssil = [fsyls[s][0] == ["sil"] for s in range(S)]
    sstr = [fsyls[s][1] == 101 and not ssil[s] for s in range(S)]
    for si in range(S):
        phs, st, wi, pw, nsw = fsyls[si]
        for c, sj in enumerate((si, si + 1, si + 2)):
            if sj < S:
                sp_, sst_, _, _, _ = fsyls[sj]
                if sp_ != ["sil"]:
                    scat(yx, si, 4, 95, c, sst_)
                    sv = next((p for p in sp_ if p in vows), None)
                    if sv:
                        scat(yx, si, 4, 106, c, sv)
                sscl(yx, si, 4, 35, c, len(sp_))
            else:
                sscl(yx, si, 4, 35, c, 0)
        if ssil[si]:
            smap = {45: 0, 46: 0, 48: 0, 58: 0, 59: 0, 60: 0, 67: 0, 71: 0}
        else:
            stb = sbc = nxs = prs = sta = sac = 0
            for j in range(si - 1, 0, -1):
                if ssil[j]:
                    break
                sbc += 1
                if sstr[j]:
                    stb += 1
                    prs = prs or (si - j)
            for j in range(si + 1, S - 1):
                if ssil[j]:
                    break
                sac += 1
                if sstr[j]:
                    sta += 1
                    nxs = nxs or (j - si)
            smap = {45: stb, 46: sbc, 48: pw, 58: sta, 59: sac, 60: nsw - 1 - pw, 67: nxs, 71: prs}
        for fd, v in smap.items():
            sscl(yx, si, 4, fd, 0, v)

    # 4. Phoneme [P, 1, D_ph]
    px = np.zeros((P, 1, L[1]["dim"]), np.float32)
    wps = {}
    for pi, (_, _, wi, _, _) in enumerate(fphs):
        wps.setdefault(wi, [pi, pi])[1] = pi
    for pi, (ph, si, wi, pos_s, n_ps) in enumerate(fphs):
        for c, pj in enumerate((pi, pi + 1, pi + 2)):
            if pj < P:
                pn = fphs[pj][0]
                pinfo = m.phonology.get(pn, {})
                is_v = bool(pinfo.get(10, 0))
                sbin(px, pi, 1, 2, c, bool(pinfo.get(11, 0)))
                sbin(px, pi, 1, 79, c, (not is_v) and pn != "sil")
                sbin(px, pi, 1, 91, c, bool(pinfo.get(7, 0)))
                sbin(px, pi, 1, 92, c, bool(pinfo.get(9, 0)))
                sbin(px, pi, 1, 104, c, bool(pinfo.get(8, is_v)))
                sbin(px, pi, 1, 105, c, is_v)
                for pbf, fid in ((2, 21), (4, 29), (6, 31), (5, 84), (3, 85)):
                    if pbf in pinfo:
                        scat(px, pi, 1, fid, c, pinfo[pbf])
                scat(px, pi, 1, 32, c, pn)
        if ph == "sil":
            pmap = {42: 0, 43: 0, 55: 0, 56: 0}
        else:
            w0, w1 = wps[wi]
            pmap = {42: pos_s, 43: pi - w0, 55: n_ps - 1 - pos_s, 56: w1 - pi}
        for fd, v in pmap.items():
            sscl(px, pi, 1, fd, 0, v)

    dovr = np.full((P, 1, 1), -1.0, np.float32)
    if P > 0 and end_sil_sec > 0.0:
        dovr[-1, 0, 0] = np.float32(end_sil_sec)
    tm = m.tensor_map
    sdim = m.tensors_meta[tm["style"]]["shape"][-1] if m.tensors_meta[tm["style"]]["shape"] else 256
    return [p[0] for p in fphs], {
        tm["word_starts"]: np.array([0], np.int32),
        tm["word_ends"]: np.array([W], np.int32),
        tm["syl_starts"]: np.array(ss, np.int32),
        tm["syl_ends"]: np.array(se, np.int32),
        tm["ph_starts"]: np.array(ps, np.int32),
        tm["ph_ends"]: np.array(pe, np.int32),
        tm["sentence"]: sx,
        tm["word"]: wx,
        tm["style"]: np.zeros((1, 1, sdim), np.float32),
        tm["syllable"]: yx,
        tm["phoneme"]: px,
        tm["dur_override"]: dovr,
        tm["dur_scale"]: np.full((P, 1, 1), dur_scale, np.float32),
    }


# ---------------------------------------------------------------------------
# Frame Inspector & Vocaine DSP Vocoder
# ---------------------------------------------------------------------------
def inspect_predicted_frames(frames: np.ndarray, phone_names: list[str], phone_frames: np.ndarray,
                           sr: int = 24000, file=sys.stdout):
    n_fft, half = 1024, 513
    fhz = np.linspace(0.0, sr * 0.5, half)
    wt = math.pi * np.log1p(fhz / 700.0) / math.log1p((sr * 0.5) / 700.0)
    basis = np.exp(-1j * wt[:, None] * np.arange(40, dtype=np.float64)[None, :])
    ph_pf = np.repeat(phone_names, phone_frames.astype(int))
    print("\n=== Frame-by-Frame Acoustic Inspection (every 4th frame) ===", file=file)
    print("  frame  ph    c0    c1    c2    bap0  bap6   f0_Hz   vuv    top-2 spectral peaks (150..4500Hz)", file=file)
    lo = int(150.0 / (sr * 0.5) * (half - 1))
    hi = int(4500.0 / (sr * 0.5) * (half - 1))
    for t in range(0, frames.shape[0], 4):
        mc = frames[t, :40].astype(np.float64)
        lmag = np.real(basis @ mc)
        sub = lmag[lo:hi]
        pks = np.where((sub[1:-1] > sub[:-2]) & (sub[1:-1] > sub[2:]))[0] + 1 + lo
        pks = sorted(pks, key=lambda idx: -lmag[idx])[:2]
        pk_hz = [int(round(fhz[p])) for p in sorted(pks)]
        ph_lbl = ph_pf[t] if t < len(ph_pf) else "?"
        print(
            f"  {t:4d}  {ph_lbl:4s} {mc[0]:5.2f} {mc[1]:5.2f} {mc[2]:5.2f}  "
            f"{frames[t,40]:4.2f}  {frames[t,46]:4.2f}  {math.exp(float(frames[t,47])):6.1f}  "
            f"{frames[t,48]:5.2f}   {pk_hz}",
            file=file,
        )


class AdaptiveDynamicRangeCompression:
    def __init__(self, target_gain: float, sr: float = 24000.0):
        kdb = float(np.interp(target_gain, [1.0, 2.0, 3.0, 4.0, 5.0], [-8.0, -8.0, -8.5, -9.0, -10.0]))
        self.thresh = math.log(32767.0) + (math.log(10.0) / 20.0) * kdb
        self.attack = math.exp(-1.0 / (0.001 * sr))
        self.release = math.exp(-1.0 / (0.015 * sr))
        self.slope = -6.0 / 7.0
        self.env = 0.0
        self.gain = 1.0

    def process(self, buf: np.ndarray) -> np.ndarray:
        out = np.empty_like(buf)
        env, gain = self.env, self.gain
        atk, rel, thr, slp = self.attack, self.release, self.thresh, self.slope
        for i, x in enumerate(buf):
            ax = max(abs(float(x)), 0.032767)
            tgt = slp * max(math.log(ax) - thr, 0.0)
            coef = atk if env < tgt else rel
            enew = coef * env + (1.0 - coef) * tgt
            gain *= math.exp(enew - env)
            env = enew
            y = float(x) * gain
            out[i] = -32767.0 if y < -32767.0 else (32767.0 if y > 32767.0 else y)
        self.env, self.gain = env, gain
        return out


def vocode_mcep_bap(frames: np.ndarray, sr: int = 24000, hop_sec: float = 0.005,
                    output_gain: float = 1.0, trim_start_sec: float = 0.015,
                    pf_beta: float = 0.221581, max_voiced_hz: float = 7000.0,
                    bap_scale: float = 1.0, vuv_thresh: float = 0.0,
                    unvoiced_db: float = -6.0, use_drc: bool = True,
                    mute_silences: bool = True, normalize: bool = True,
                    return_raw: bool = False) -> np.ndarray:
    tf = int(round(trim_start_sec / hop_sec))
    if frames.shape[0] > tf + 2:
        frames = frames[tf:]
    F, hop, n_fft, half = frames.shape[0], int(round(sr * hop_sec)), 1024, 513
    mcep = frames[:, :40].astype(np.float64)
    bap = np.clip(frames[:, 40:47].astype(np.float64) * bap_scale, 0.0, 0.99)
    lf0 = frames[:, 47].astype(np.float64)
    vuv = frames[:, 48].astype(np.float64)

    fhz = np.linspace(0.0, sr * 0.5, half)
    w_tilde = math.pi * np.log1p(fhz / 700.0) / math.log1p((sr * 0.5) / 700.0)
    cos_m = np.cos(w_tilde[:, None] * np.arange(40, dtype=np.float64)[None, :])
    bc_hz = np.array([250.0, 850.0, 1700.0, 2850.0, 4350.0, 6350.0, 9500.0])

    voiced = vuv > vuv_thresh
    f0_arr = np.where(voiced, np.clip(np.exp(lf0), 55.0, 480.0), 0.0)
    uv_m = 10.0 ** (unvoiced_db / 20.0)

    seg_len = 2 * hop
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(seg_len) / seg_len))
    tidx = np.arange(seg_len, dtype=np.float64)
    y_out = np.zeros(F * hop + n_fft, np.float64)
    rng = np.random.default_rng(12345)
    nbuf = rng.standard_normal(F * hop + n_fft)
    max_h = int(min(max_voiced_hz, sr * 0.48) / 55.0) + 1
    hph = rng.uniform(0.0, 2.0 * math.pi, size=max_h)

    for t in range(F):
        s0, c = t * hop, mcep[t]
        bl = c[0] + c[1] * cos_m[:, 1]
        hl = cos_m[:, 2:] @ c[2:]
        ap_e = np.exp(np.clip(bl + hl, -15.0, 15.0))
        pf_e = np.exp(np.clip(bl + (1.0 + pf_beta) * hl, -15.0, 15.0))
        mag = pf_e * math.sqrt(np.sum(ap_e**2) / (np.sum(pf_e**2) + 1e-12))
        if not voiced[t]:
            mag *= uv_m
        if mute_silences and not voiced[t] and c[0] < 3.6:
            mag *= 0.05
        ap_s = np.where(fhz > max_voiced_hz, 1.0, np.interp(fhz, bc_hz, bap[t])) if voiced[t] else np.ones_like(fhz)
        y_n = np.fft.irfft(mag * ap_s * np.fft.rfft(nbuf[s0:s0 + seg_len] * win, n=n_fft), n=n_fft)[:seg_len] * win
        y_h = np.zeros(seg_len, np.float64)
        if voiced[t]:
            f0 = f0_arr[t]
            nh = min(max_h - 1, int(min(max_voiced_hz, sr * 0.48) / f0))
            if nh >= 1:
                fk = np.arange(1, nh + 1, dtype=np.float64) * f0
                ak, apk = np.interp(fk, fhz, mag), np.interp(fk, fhz, ap_s)
                hp_k = np.sqrt(np.maximum(0.0, 1.0 - apk**2))
                pk = hph[1:nh + 1] + rng.uniform(-math.pi, math.pi, size=nh) * apk * 0.5
                y_h = np.sum((ak * hp_k * math.sqrt(2.0 * f0 / sr))[:, None] * np.cos(2.0 * math.pi * (fk[:, None] / sr) * tidx[None, :] + pk[:, None]), axis=0) * win
                hph[1:nh + 1] = np.mod(hph[1:nh + 1] + 2.0 * math.pi * fk * hop / sr, 2.0 * math.pi)
        else:
            hph[:] = rng.uniform(0.0, 2.0 * math.pi, size=max_h)
        y_out[s0:s0 + seg_len] += y_h + y_n

    y = y_out[:F * hop] * output_gain
    if return_raw:
        return y.astype(np.float32)
    if use_drc:
        y = AdaptiveDynamicRangeCompression(output_gain, float(sr)).process(y)
    if normalize and np.max(np.abs(y)) > 0:
        return (y / np.max(np.abs(y)) * 0.85).astype(np.float32)
    return np.clip(y / 32768.0, -1.0, 1.0).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sr: int = 24000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(samples * 32767.0, -32768, 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser(description="Pure-Python/NumPy Burdock TTS Runner")
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("burdock_dir", type=Path)
    ap.add_argument("--text", type=str, default="hello world")
    ap.add_argument("--xsampa", type=str, default=None)
    ap.add_argument("--speaker", type=str, default=None, help="Speaker ID (default from pack VoiceParams)")
    ap.add_argument("--dur-scale", type=float, default=1.0, help="Speaking rate multiplier")
    ap.add_argument("--coarse-mode", choices=("cosine", "gaussian", "triangular"), default="cosine")
    ap.add_argument("--coarse-radius", type=float, default=2.0)
    ap.add_argument("--lstm-order", choices=("ifoc", "ifco", "icfo"), default="ifoc")
    ap.add_argument("--pf-beta", type=float, default=None, help="MCEP postfilter factor (default from engine_config)")
    ap.add_argument("--bap-scale", type=float, default=1.0, help="Multiplier for linear band aperiodicities")
    ap.add_argument("--vuv-thresh", type=float, default=0.0, help="Voicing decision threshold")
    ap.add_argument("--no-hybrid-quant", action="store_true", help="Disable Hybrid INT8 input quantization")
    ap.add_argument("--no-drc", action="store_true", help="Disable AdaptiveDynamicRangeCompression")
    ap.add_argument("--no-normalize", action="store_true", help="Disable peak normalization")
    ap.add_argument("--no-mute-silences", action="store_true")
    ap.add_argument("--no-sb-split", action="store_true", help="Disable SBM0 multi-sentence splitting")
    ap.add_argument("--no-affix", action="store_true", help="Disable affixes rules")
    ap.add_argument("--no-g2p", action="store_true", help="Disable native G2P FST for OOV words")
    ap.add_argument("--no-stage-cd", action="store_true", help="Bypass Stage C & Stage D")
    ap.add_argument("--allow-espeak", action="store_true", help="Allow espeak-ng emergency fallback")
    ap.add_argument("--debug-frontend", action="store_true", help="Print Stage C/D & lexical frontend trace")
    ap.add_argument("--inspect-frames", action="store_true", help="Print per-frame acoustic table")
    ap.add_argument("--stdout", action="store_true", help="Write raw FLOAT_LE mono PCM to stdout")
    ap.add_argument("--out", type=Path, default=Path("phase0_out.wav"))
    args = ap.parse_args()

    log = sys.stderr if args.stdout else sys.stdout
    model = BurdockModel(args.pack_dir, args.burdock_dir)
    pc = model.pack_cfg
    spk = args.speaker or pc.default_speaker
    gain = model.speakers.get(spk, 1.0)
    pf_beta = pc.pf_beta if args.pf_beta is None else args.pf_beta
    use_drc = (pc.drc_type == 2) and (not args.no_drc)
    mute_sil = pc.mute_silences and (not args.no_mute_silences)

    if args.xsampa or args.no_sb_split or model.sbm is None:
        sentences = [args.text]
    else:
        sentences = model.sbm.split(args.text)
        if args.debug_frontend and len(sentences) > 1:
            print(f"[SBM0] split into {len(sentences)} sentences: {sentences}", file=log)

    tm, chunks = model.tensor_map, []
    for s_idx, stxt in enumerate(sentences):
        if len(sentences) > 1 and args.debug_frontend:
            print(f"[sentence {s_idx + 1}/{len(sentences)}] {stxt!r}", file=log)
        ws = text_to_word_syllables(
            model, stxt, xsampa=args.xsampa,
            use_g2p=not args.no_g2p, use_affix=not args.no_affix,
            use_stage_cd=not args.no_stage_cd, allow_espeak=args.allow_espeak,
            debug_log=log if args.debug_frontend else None,
        )
        pnames, feed = build_feature_feeds(model, ws, speaker=spk, dur_scale=args.dur_scale)
        outs = run_burdock_graph(
            model, feed, coarse_mode=args.coarse_mode,
            coarse_radius=args.coarse_radius, lstm_order=args.lstm_order,
            use_hybrid=not args.no_hybrid_quant,
            return_tids=(tm["dur_sec_out"], tm["dur_frames_out"], tm["acoustic_out"]),
        )
        durs = outs[tm["dur_sec_out"]].ravel()
        pfrms = outs[tm["dur_frames_out"]].ravel()
        frms = outs[tm["acoustic_out"]][:, 0, :]
        print(f"Utterance phonemes: {pnames}", file=log)
        print(f"Rounded durations (s): {np.round(durs, 3).tolist()} (total={durs.sum():.3f}s)", file=log)
        if args.inspect_frames:
            inspect_predicted_frames(frms, pnames, pfrms, sr=pc.sr, file=log)
        chunks.append(vocode_mcep_bap(
            frms, pc.sr, pc.hop_sec, gain, pc.trim_start_sec, pf_beta,
            pc.max_voiced_hz, args.bap_scale, args.vuv_thresh, pc.unvoiced_db,
            False, mute_sil, False, True,
        ))
        if s_idx + 1 < len(sentences):
            chunks.append(np.zeros(int(pc.sr * 0.20), np.float32))

    y = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if use_drc:
        y = AdaptiveDynamicRangeCompression(gain, float(pc.sr)).process(y.astype(np.float64)).astype(np.float32)
    if not args.no_normalize and np.max(np.abs(y)) > 0:
        wav = (y / np.max(np.abs(y)) * 0.85).astype(np.float32)
    else:
        wav = np.clip(y / 32768.0, -1.0, 1.0).astype(np.float32)

    if args.stdout:
        sys.stdout.buffer.write(wav.astype("<f4").tobytes())
        sys.stdout.buffer.flush()
    else:
        write_wav(args.out, wav, sr=pc.sr)
        print(f"Wrote {args.out} ({len(wav) / pc.sr:.2f}s, {pc.sr}Hz mono PCM)", file=log)


if __name__ == "__main__":
    main()
