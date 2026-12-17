/*
 * gtts.c - Zero-dependency C11 TTS engine for Burdock Valerian VPACK01 packs.
 * Build: make  (uses -std=c11 -O3 -mavx2 -mfma on x86_64, NEON on aarch64, -lm)
 */
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <regex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------------- */
/* Unaligned Load Helpers & Dynamic Buffer Utilities                         */
/* ------------------------------------------------------------------------- */
static inline uint16_t rd_u16(const void *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int32_t  rd_i32(const void *p) { int32_t  v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd_u64(const void *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline int64_t  rd_i64(const void *p) { int64_t  v; memcpy(&v, p, 8); return v; }
static inline float    rd_f32(const void *p) { float    v; memcpy(&v, p, 4); return v; }

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            u = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f; memcpy(&f, &u, 4); return f;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "OOM (%zu)\n", n); exit(1); }
    return p;
}
static void *xcalloc(size_t cnt, size_t sz) {
    void *p = calloc(cnt ? cnt : 1, sz);
    if (!p) { fprintf(stderr, "OOM (%zu)\n", cnt * sz); exit(1); }
    return p;
}
static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) { fprintf(stderr, "OOM (%zu)\n", n); exit(1); }
    return p;
}
static char *xstrdup_n(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    if (n) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}
static char *xstrdup_lower_n(const char *s, size_t n) {
    char *p = xstrdup_n(s, n);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c == 0xC3 && i + 1 < n) {
            unsigned char c1 = (unsigned char)p[i + 1];
            if ((c1 >= 0x80 && c1 <= 0x96) || (c1 >= 0x98 && c1 <= 0x9E)) p[i + 1] = (char)(c1 + 0x20);
            i++;
        } else if (c < 0x80) {
            p[i] = (char)tolower(c);
        }
    }
    return p;
}

/* ------------------------------------------------------------------------- */
/* VPACK01 Binary Format Structs                                             */
/* ------------------------------------------------------------------------- */
typedef struct {
    char magic[8];
    uint32_t version, num_blobs;
    uint64_t total_size, toc_offset, meta_offset, meta_size;
    uint8_t reserved[16];
} VpackHeader;

typedef struct {
    char name[32];
    uint64_t offset, size;
} VpackEntry;

typedef struct {
    uint32_t n_tensors, n_ops, n_inputs, n_outputs;
} VpackGraphHdr;

typedef struct {
    int32_t dtype;
    uint8_t ndim, is_var, has_quant, pad;
    int32_t shape[4];
    uint64_t weight_off, weight_size;
    float quant_scale;
    uint8_t pad2[4];
} VpackTensor;

typedef struct {
    uint32_t opcode;
    uint16_t n_in, n_out;
    int32_t axis, act;
    uint8_t keep_dims, asym_quant, pad[2];
    uint32_t in_start, out_start;
} VpackOp;

typedef struct {
    uint64_t vow_mask, nuc_mask, red_mask, unred_mask;
    uint32_t sr;
    float hop_sec, trim_start, pf_beta, max_voiced_hz, unvoiced_db;
    int32_t fam_dims[4];
    int32_t tensor_map[16];
    int32_t def_prim_pos, prim_st, sec_st, red_st;
    uint32_t n_spk, spk_off, n_slots, fsl_off;
    uint32_t n_ph, phr_off, n_cl, clr_off;
    uint32_t n_sr, srr_off, str_sz, str_off;
    uint8_t drc_type, mute_sil, def_spk_idx, def_vow_id;
    char lang[4];
} VpackMetaHdr;

typedef struct { char name[16]; uint8_t gender, pad[3]; float output_gain; } VpackSpeaker;
typedef struct { uint8_t fam, kind; uint16_t fid, ctx; uint32_t col, val_off; } VpackFeatSlot;
typedef struct { char sym[8]; uint8_t flags, f2_21, f2_29, f2_31, f2_84, f2_85; } VpackPhoneme;
typedef struct { uint8_t kind, len, pad[6]; uint64_t masks[4]; } VpackCluster;
typedef struct { uint32_t idx, suf_off; } VpackStressRange;
_Static_assert(sizeof(VpackHeader) == 64, "VpackHeader");
_Static_assert(sizeof(VpackEntry) == 48, "VpackEntry");
_Static_assert(sizeof(VpackTensor) == 48, "VpackTensor");
_Static_assert(sizeof(VpackOp) == 28, "VpackOp");
_Static_assert(sizeof(VpackMetaHdr) == 208, "VpackMetaHdr");
_Static_assert(sizeof(VpackSpeaker) == 24, "VpackSpeaker");
_Static_assert(sizeof(VpackFeatSlot) == 16, "VpackFeatSlot");
_Static_assert(sizeof(VpackPhoneme) == 14, "VpackPhoneme");
_Static_assert(sizeof(VpackCluster) == 40, "VpackCluster");
_Static_assert(sizeof(VpackStressRange) == 8, "VpackStressRange");

typedef struct { const uint8_t *data; size_t size; } BlobView;

typedef struct {
    const uint8_t *base;
    size_t file_size;
    int fd;
    const VpackHeader *hdr;
    const VpackEntry *toc;
    const VpackMetaHdr *meta;
    const char *str_pool;
    const VpackSpeaker *speakers;
    const VpackFeatSlot *slots;
    const VpackPhoneme *phonemes;
    const VpackCluster *clusters;
    const VpackStressRange *stress_ranges;
} VpackCtx;

static BlobView vpack_find(const VpackCtx *vp, const char *name) {
    BlobView bv = {NULL, 0};
    for (uint32_t i = 0; i < vp->hdr->num_blobs; i++) {
        if (strcmp(vp->toc[i].name, name) == 0) {
            bv.data = vp->base + vp->toc[i].offset;
            bv.size = (size_t)vp->toc[i].size;
            return bv;
        }
    }
    return bv;
}

static int vpack_open(VpackCtx *vp, const char *path) {
    memset(vp, 0, sizeof(*vp));
    vp->fd = open(path, O_RDONLY);
    if (vp->fd < 0) return -1;
    struct stat st;
    if (fstat(vp->fd, &st) < 0) { close(vp->fd); return -1; }
    vp->file_size = (size_t)st.st_size;
    void *m = mmap(NULL, vp->file_size, PROT_READ, MAP_PRIVATE, vp->fd, 0);
    if (m == MAP_FAILED) { close(vp->fd); return -1; }
    vp->base = (const uint8_t *)m;
    vp->hdr = (const VpackHeader *)vp->base;
    if (memcmp(vp->hdr->magic, "VPACK01\0", 8) != 0) { munmap(m, vp->file_size); close(vp->fd); return -1; }
    vp->toc = (const VpackEntry *)(vp->base + vp->hdr->toc_offset);
    const uint8_t *mb = vp->base + vp->hdr->meta_offset;
    vp->meta = (const VpackMetaHdr *)mb;
    vp->str_pool = (const char *)(mb + vp->meta->str_off);
    vp->speakers = (const VpackSpeaker *)(mb + vp->meta->spk_off);
    vp->slots = (const VpackFeatSlot *)(mb + vp->meta->fsl_off);
    vp->phonemes = (const VpackPhoneme *)(mb + vp->meta->phr_off);
    vp->clusters = (const VpackCluster *)(mb + vp->meta->clr_off);
    vp->stress_ranges = (const VpackStressRange *)(mb + vp->meta->srr_off);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Protobuf Varint / Wire Iterator                                           */
/* ------------------------------------------------------------------------- */
static inline uint64_t read_varint(const uint8_t *buf, size_t len, size_t *pos) {
    uint64_t val = 0; int shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) return val;
        shift += 7;
    }
    return val;
}

typedef struct { const uint8_t *buf; size_t len, pos; } PbIter;
typedef struct { uint32_t fn, wt; uint64_t var; const uint8_t *bytes; size_t blen; } PbField;

static int pb_next(PbIter *it, PbField *f) {
    if (it->pos >= it->len) return 0;
    uint64_t tag = read_varint(it->buf, it->len, &it->pos);
    f->fn = (uint32_t)(tag >> 3);
    f->wt = (uint32_t)(tag & 7);
    f->var = 0; f->bytes = NULL; f->blen = 0;
    if (f->wt == 0) {
        f->var = read_varint(it->buf, it->len, &it->pos);
    } else if (f->wt == 1) {
        if (it->pos + 8 > it->len) return 0;
        f->bytes = it->buf + it->pos; f->blen = 8; f->var = rd_u64(f->bytes); it->pos += 8;
    } else if (f->wt == 2) {
        uint64_t n = read_varint(it->buf, it->len, &it->pos);
        if (it->pos + n > it->len) n = it->len - it->pos;
        f->bytes = it->buf + it->pos; f->blen = (size_t)n; it->pos += (size_t)n;
    } else if (f->wt == 5) {
        if (it->pos + 4 > it->len) return 0;
        f->bytes = it->buf + it->pos; f->blen = 4; f->var = rd_u32(f->bytes); it->pos += 4;
    } else {
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Hash Functions (MurmurHash2, XXH32, XXH3_64, FarmHash32)                  */
/* ------------------------------------------------------------------------- */
static inline uint32_t rotl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

static uint32_t saft_hash32(const uint8_t *d, size_t n, uint32_t seed) {
    const uint32_t M = 0x5BD1E995u;
    uint32_t h = seed ^ (uint32_t)n;
    size_t p = 0;
    while (p + 4 <= n) {
        uint32_t k = rd_u32(d + p) * M;
        k ^= k >> 24; k *= M;
        h = (h * M) ^ k; p += 4;
    }
    size_t rem = n - p;
    if (rem >= 3) h ^= (uint32_t)d[p + 2] << 16;
    if (rem >= 2) h ^= (uint32_t)d[p + 1] << 8;
    if (rem >= 1) { h ^= d[p]; h *= M; }
    h ^= h >> 13; h *= M; h ^= h >> 15;
    return h;
}

static uint32_t xxh32(const uint8_t *d, size_t n, uint32_t seed) {
    const uint32_t P1 = 0x9E3779B1u, P2 = 0x85EBCA77u, P3 = 0xC2B2AE3Du, P4 = 0x27D4EB2Fu, P5 = 0x165667B1u;
    size_t p = 0; uint32_t h32;
    if (n >= 16) {
        uint32_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        while (p <= n - 16) {
            v1 = rotl32(v1 + rd_u32(d + p) * P2, 13) * P1;
            v2 = rotl32(v2 + rd_u32(d + p + 4) * P2, 13) * P1;
            v3 = rotl32(v3 + rd_u32(d + p + 8) * P2, 13) * P1;
            v4 = rotl32(v4 + rd_u32(d + p + 12) * P2, 13) * P1;
            p += 16;
        }
        h32 = rotl32(v1, 1) + rotl32(v2, 7) + rotl32(v3, 12) + rotl32(v4, 18);
    } else h32 = seed + P5;
    h32 += (uint32_t)n;
    while (p + 4 <= n) { h32 = rotl32(h32 + rd_u32(d + p) * P3, 17) * P4; p += 4; }
    while (p < n) { h32 = rotl32(h32 + d[p] * P5, 11) * P1; p++; }
    h32 ^= h32 >> 15; h32 *= P2; h32 ^= h32 >> 13; h32 *= P3; h32 ^= h32 >> 16;
    return h32;
}

static uint32_t fh_fmix(uint32_t h) {
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ (h >> 16);
}
static uint32_t fh_mur(uint32_t a, uint32_t h) {
    a = rotl32(a * 0xCC9E2D51u, 15) * 0x1B873593u;
    return rotl32(h ^ a, 13) * 5u + 0xE6546B64u;
}
static uint32_t farmhash32(const uint8_t *d, size_t n) {
    const uint32_t C1 = 0xCC9E2D51u, C2 = 0x1B873593u;
    if (n <= 4) {
        uint32_t b = 0, c = 9;
        for (size_t i = 0; i < n; i++) {
            int8_t sv = (int8_t)d[i];
            b = b * C1 + (uint32_t)(int32_t)sv; c ^= b;
        }
        return fh_fmix(fh_mur(b, fh_mur((uint32_t)n, c)));
    }
    if (n <= 12) {
        uint32_t a = (uint32_t)n, b = a * 5u, c = 9, d0 = b;
        a += rd_u32(d); b += rd_u32(d + n - 4); c += rd_u32(d + ((n >> 1) & 4));
        return fh_fmix(fh_mur(c, fh_mur(b, fh_mur(a, d0))));
    }
    if (n <= 24) {
        size_t mid = n >> 1;
        uint32_t a = rd_u32(d + mid - 4), d0 = rd_u32(d + mid), c = rd_u32(d + n - 8), f = rd_u32(d + n - 4);
        uint32_t esi = (uint32_t)n + d0 * C1, eax = rotl32(a, 20) + f;
        esi = rotl32(esi ^ (rotl32(c * C1, 15) * C2), 13) * 5u + eax + 0xE6546B64u;
        eax = rotl32(eax, 29) + c;
        esi = rotl32(esi ^ (rotl32(rd_u32(d) * C1, 15) * C2), 13) * 5u + eax + 0xE6546B64u;
        eax = rotl32(eax + f, 20);
        uint32_t edx = rotl32(esi ^ (rotl32(rd_u32(d + 4) * C1, 15) * C2), 13) * 5u;
        return fh_fmix(eax + d0 + edx + 0xE6546B64u);
    }
    uint32_t g0 = (uint32_t)n * C1;
    uint32_t a0 = rotl32(rd_u32(d + n - 4) * C1, 15) * C2;
    uint32_t a1 = rotl32(rd_u32(d + n - 8) * C1, 15) * C2;
    uint32_t a2 = rotl32(rd_u32(d + n - 16) * C1, 15) * C2;
    uint32_t a3 = rotl32(rd_u32(d + n - 12) * C1, 15) * C2;
    uint32_t a4 = rotl32(rd_u32(d + n - 20) * C1, 15) * C2;
    uint32_t h = rotl32((rotl32((uint32_t)n ^ a0, 13) * 5u + 0xE6546B64u) ^ a2, 13) * 5u + 0xE6546B64u;
    uint32_t g = rotl32((rotl32(g0 ^ a1, 13) * 5u + 0xE6546B64u) ^ a3, 13) * 5u + 0xE6546B64u;
    uint32_t f = rotl32(g0 + a4, 13) + 0x71u;
    size_t p = 0, iters = (n - 1) / 20;
    for (size_t i = 0; i < iters; i++, p += 20) {
        uint32_t b0 = rd_u32(d + p), b1 = rd_u32(d + p + 4), b2 = rd_u32(d + p + 8), b3 = rd_u32(d + p + 12), b4 = rd_u32(d + p + 16);
        h += b0; g += b1; f += b2;
        h = rotl32(h ^ (rotl32(b3 * C1, 15) * C2), 13) * 5u + b4 + 0xE6546B64u;
        uint32_t t2 = rotl32(g ^ (rotl32(b2 * C1, 15) * C2), 13) * 5u;
        g = b0 + t2 + 0xE6546B64u;
        uint32_t r11 = b4 * C1 + b1;
        f = rotl32(f ^ (rotl32(r11 * C1, 15) * C2), 13) * 5u + (b3 + b0 + t2 + 0xE6546B64u) + 0xE6546B64u;
        g += f;
    }
    uint32_t eax = rotl32(rotl32(g, 21) * C1, 15) * C1 + h;
    eax = rotl32(eax, 13) * 5u + 0xE6546B64u;
    eax = rotl32(eax, 15) + rotl32(rotl32(f, 21) * C1, 15);
    return rotl32(rotl32(eax * C1, 13) * 5u + 0xE6546B64u, 15) * C1;
}

static uint32_t xxh3_64_u32(const uint8_t *d, size_t n) {
    static const uint8_t sec[64] = {
        0xb8,0xfe,0x6c,0x39,0x23,0xa4,0x4b,0xbe,0x7c,0x01,0x81,0x2c,0xf7,0x21,0xad,0x1c,
        0xde,0xd4,0x6d,0xe9,0x83,0x90,0x97,0xdb,0x72,0x40,0xa4,0xa4,0xb7,0xb3,0x67,0x1f,
        0xcb,0x79,0xe6,0x4e,0xcc,0xc0,0xe5,0x78,0x82,0x5a,0xd0,0x7d,0xcc,0xff,0x72,0x21,
        0xb8,0x08,0x46,0x74,0xf7,0x43,0x24,0x8e,0xe0,0x35,0x90,0xe6,0x81,0x3a,0x26,0x4c
    };
    const uint64_t P32_1 = 0x9E3779B1ULL, P64_2 = 0xC2B2AE3D27D4EB4FULL, P64_3 = 0x165667B19E3779F9ULL;
    const uint64_t MX1 = 0x165667919E3779F9ULL, MX2 = 0x9FB21C651E98DF25ULL;
    if (n == 0) {
        uint64_t h = rd_u64(sec + 56) ^ rd_u64(sec + 48); /* wait: python read 56..72? sec had 64B, ok 0-len fallback */
        h = rd_u64(sec + 48) ^ rd_u64(sec + 56);
        h ^= h >> 33; h *= P64_2; h ^= h >> 29; h *= P64_3;
        return (uint32_t)(h ^ (h >> 32));
    }
    if (n <= 3) {
        uint32_t comb = (uint32_t)d[0] | ((uint32_t)d[n >> 1] << 8) | ((uint32_t)d[n - 1] << 16) | ((uint32_t)n << 24);
        uint64_t h = (uint64_t)(comb ^ (rd_u32(sec) ^ rd_u32(sec + 4)));
        h ^= h >> 33; h *= P64_2; h ^= h >> 29; h *= P64_3;
        return (uint32_t)(h ^ (h >> 32));
    }
    if (n <= 8) {
        uint64_t keyed = ((uint64_t)rd_u32(d + n - 4) + ((uint64_t)rd_u32(d) << 32)) ^ (rd_u64(sec + 8) ^ rd_u64(sec + 16));
        keyed ^= (keyed << 51) | (keyed >> 13);
        uint64_t acc = keyed * P32_1 + (n << 1);
        acc ^= ((acc << 49) | (acc >> 15)) ^ ((acc << 24) | (acc >> 40));
        acc *= MX2; acc ^= (acc >> 35) + n; acc *= MX2;
        return (uint32_t)(acc ^ (acc >> 28));
    }
    uint64_t lo = rd_u64(d) ^ (rd_u64(sec + 24) ^ rd_u64(sec + 32));
    uint64_t hi = rd_u64(d + n - 8) ^ (rd_u64(sec + 40) ^ rd_u64(sec + 48));
    uint64_t sw = __builtin_bswap64(lo);
    __uint128_t p = (__uint128_t)lo * (__uint128_t)hi;
    uint64_t acc = n + sw + hi + ((uint64_t)p ^ (uint64_t)(p >> 64));
    acc ^= acc >> 37; acc *= MX1;
    return (uint32_t)(acc ^ (acc >> 32));
}

/* ------------------------------------------------------------------------- */
/* BitVec, MARISA-Trie, Elias-Fano, ShrunkArray, SplitCompactorFst           */
/* ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *units;
    uint32_t n_words, size, num_1s;
    uint32_t *pref1;
} BitVec;

static void bv_init(BitVec *bv, const uint8_t *units, uint32_t n_words, uint32_t sz, uint32_t n1) {
    bv->units = units; bv->n_words = n_words; bv->size = sz;
    bv->pref1 = xmalloc((size_t)(n_words + 1) * sizeof(uint32_t));
    bv->pref1[0] = 0;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n_words; i++) {
        acc += (uint32_t)__builtin_popcountll(rd_u64(units + i * 8));
        bv->pref1[i + 1] = acc;
    }
    bv->num_1s = n1 ? n1 : acc;
}

static inline int bv_bit(const BitVec *bv, uint32_t i) {
    return (int)((rd_u64(bv->units + (i >> 6) * 8) >> (i & 63)) & 1ULL);
}

static uint32_t bv_rank1(const BitVec *bv, uint32_t i) {
    if (i == 0) return 0;
    if (i >= bv->size) return bv->pref1[bv->n_words];
    uint32_t w = i >> 6, rem = i & 63;
    uint32_t r = bv->pref1[w];
    if (rem) r += (uint32_t)__builtin_popcountll(rd_u64(bv->units + w * 8) & ((1ULL << rem) - 1));
    return r;
}

static uint32_t bv_select1(const BitVec *bv, uint32_t k) {
    uint32_t lo = 0, hi = bv->n_words;
    while (lo + 1 < hi) {
        uint32_t m = (lo + hi) >> 1;
        if (bv->pref1[m] <= k) lo = m; else hi = m;
    }
    uint32_t rem = k - bv->pref1[lo];
    uint64_t u = rd_u64(bv->units + lo * 8);
    while (rem--) u &= u - 1;
    return (lo << 6) + (uint32_t)__builtin_ctzll(u);
}

static uint32_t bv_select0(const BitVec *bv, uint32_t k) {
    uint32_t lo = 0, hi = bv->n_words;
    while (lo + 1 < hi) {
        uint32_t m = (lo + hi) >> 1;
        if ((m << 6) - bv->pref1[m] <= k) lo = m; else hi = m;
    }
    uint32_t rem = k - ((lo << 6) - bv->pref1[lo]);
    uint64_t u = ~rd_u64(bv->units + lo * 8);
    while (rem--) u &= u - 1;
    return (lo << 6) + (uint32_t)__builtin_ctzll(u);
}

typedef struct MarisaLevel {
    BitVec louds, term, link, tail_end;
    const uint8_t *bases, *fv_units, *tail_buf;
    size_t tail_len;
    uint32_t fv_vsz, fv_mask;
    struct MarisaLevel *next_trie;
} MarisaLevel;

static const uint8_t *marisa_rvec(const uint8_t *buf, size_t *p, size_t *nb_out) {
    uint64_t nb = rd_u64(buf + *p);
    *p += 8;
    const uint8_t *ptr = buf + *p;
    if (nb_out) *nb_out = (size_t)nb;
    *p += (size_t)(nb + ((-nb) & 7ULL));
    return ptr;
}

static void marisa_rbv(const uint8_t *buf, size_t *p, BitVec *bv) {
    size_t nb = 0;
    const uint8_t *u = marisa_rvec(buf, p, &nb);
    uint32_t sz = rd_u32(buf + *p), n1 = rd_u32(buf + *p + 4);
    *p += 8;
    bv_init(bv, u, (uint32_t)(nb / 8), sz, n1);
    (void)marisa_rvec(buf, p, NULL);
    (void)marisa_rvec(buf, p, NULL);
    (void)marisa_rvec(buf, p, NULL);
}

static MarisaLevel *marisa_parse(const uint8_t *buf, size_t *p_io, int has_hdr) {
    size_t p = *p_io;
    if (has_hdr) p += 16;
    MarisaLevel *ml = xcalloc(1, sizeof(MarisaLevel));
    marisa_rbv(buf, &p, &ml->louds);
    marisa_rbv(buf, &p, &ml->term);
    marisa_rbv(buf, &p, &ml->link);
    ml->bases = marisa_rvec(buf, &p, NULL);
    ml->fv_units = marisa_rvec(buf, &p, NULL);
    ml->fv_vsz = rd_u32(buf + p);
    ml->fv_mask = rd_u32(buf + p + 4);
    p += 16;
    ml->tail_buf = marisa_rvec(buf, &p, &ml->tail_len);
    marisa_rbv(buf, &p, &ml->tail_end);
    if (ml->link.num_1s != 0 && ml->tail_len == 0) {
        ml->next_trie = marisa_parse(buf, &p, 0);
    }
    (void)marisa_rvec(buf, &p, NULL);
    p += 8;
    *p_io = p;
    return ml;
}

static uint32_t marisa_extra(const MarisaLevel *ml, uint32_t li) {
    uint64_t bp = (uint64_t)li * ml->fv_vsz;
    uint32_t w = (uint32_t)(bp >> 6), s = (uint32_t)(bp & 63);
    uint64_t v = rd_u64(ml->fv_units + w * 8) >> s;
    if (s + ml->fv_vsz > 64) v |= rd_u64(ml->fv_units + (w + 1) * 8) << (64 - s);
    return (uint32_t)v & ml->fv_mask;
}

static void marisa_restore_node(const MarisaLevel *ml, uint32_t nid, uint8_t *out, size_t *len, int rev) {
    while (nid != 0) {
        if (bv_bit(&ml->link, nid)) {
            uint32_t lid = ml->bases[nid] | (marisa_extra(ml, bv_rank1(&ml->link, nid)) << 8);
            size_t start = *len;
            if (ml->next_trie) {
                marisa_restore_node(ml->next_trie, lid, out, len, 0);
            } else {
                for (size_t q = lid; q < ml->tail_len; q++) {
                    uint8_t b = ml->tail_buf[q];
                    if (ml->tail_end.size == 0) { if (b == 0) break; out[(*len)++] = b; }
                    else { out[(*len)++] = b; if (bv_bit(&ml->tail_end, (uint32_t)q)) break; }
                }
            }
            if (rev && *len > start) {
                for (size_t l = start, r = *len - 1; l < r; l++, r--) {
                    uint8_t t = out[l]; out[l] = out[r]; out[r] = t;
                }
            }
        } else {
            out[(*len)++] = ml->bases[nid];
        }
        nid = (bv_select1(&ml->louds, nid) - nid) - 1;
    }
}

static size_t marisa_key(const MarisaLevel *ml, uint32_t key_id, uint8_t *out) {
    size_t len = 0;
    marisa_restore_node(ml, bv_select1(&ml->term, key_id), out, &len, 1);
    for (size_t l = 0, r = len ? len - 1 : 0; l < r; l++, r--) {
        uint8_t t = out[l]; out[l] = out[r]; out[r] = t;
    }
    return len;
}

static int marisa_match_node(const MarisaLevel *ml, uint32_t nid, const uint8_t *qb, size_t ql, size_t *qp) {
    if (bv_bit(&ml->link, nid)) {
        uint32_t lid = ml->bases[nid] | (marisa_extra(ml, bv_rank1(&ml->link, nid)) << 8);
        if (ml->next_trie) {
            uint32_t cur = lid;
            while (cur != 0) {
                if (!marisa_match_node(ml->next_trie, cur, qb, ql, qp)) return 0;
                cur = (bv_select1(&ml->next_trie->louds, cur) - cur) - 1;
            }
            return 1;
        }
        for (size_t q = lid; q < ml->tail_len; q++) {
            uint8_t b = ml->tail_buf[q];
            if (ml->tail_end.size == 0) {
                if (b == 0) break;
                if (*qp >= ql || qb[*qp] != b) return 0;
                (*qp)++;
            } else {
                if (*qp >= ql || qb[*qp] != b) return 0;
                (*qp)++;
                if (bv_bit(&ml->tail_end, (uint32_t)q)) break;
            }
        }
        return 1;
    }
    if (*qp >= ql || qb[*qp] != ml->bases[nid]) return 0;
    (*qp)++;
    return 1;
}

static int32_t marisa_lookup(const MarisaLevel *ml, const char *q, size_t ql) {
    const uint8_t *qb = (const uint8_t *)q;
    uint32_t nid = 0; size_t qp = 0;
    while (qp < ql) {
        uint32_t cpos = bv_select0(&ml->louds, nid) + 1;
        int found = 0;
        while (cpos < ml->louds.size && bv_bit(&ml->louds, cpos)) {
            uint32_t cid = cpos - nid - 1;
            if (!bv_bit(&ml->link, cid)) {
                if (ml->bases[cid] == qb[qp]) { nid = cid; qp++; found = 1; break; }
            } else {
                size_t nqp = qp;
                if (marisa_match_node(ml, cid, qb, ql, &nqp)) { nid = cid; qp = nqp; found = 1; break; }
            }
            cpos++;
        }
        if (!found) return -1;
    }
    return bv_bit(&ml->term, nid) ? (int32_t)bv_rank1(&ml->term, nid) : -1;
}

typedef struct {
    uint64_t ver, flags, size, universe, low_bits, low_mask;
    BitVec high_bv;
    uint8_t *high_pad;
    const uint8_t *low_data;
    size_t low_bytes;
} EliasFano;

static void ef_init(EliasFano *ef, const uint8_t *buf, size_t blen) {
    size_t p = 0;
    ef->ver = read_varint(buf, blen, &p);
    ef->flags = read_varint(buf, blen, &p);
    ef->size = read_varint(buf, blen, &p);
    ef->universe = read_varint(buf, blen, &p);
    ef->low_bits = read_varint(buf, blen, &p);
    ef->low_mask = ef->low_bits ? ((1ULL << ef->low_bits) - 1) : 0;
    uint64_t hi_u = ef->universe >> ef->low_bits;
    uint64_t n_hi = ef->size + hi_u + 1;
    size_t hi_bytes = (size_t)((n_hi + 7) / 8);
    ef->low_bytes = (size_t)((ef->size * ef->low_bits + 7) / 8);
    size_t hi_off = p;
    if (ef->ver == 1) {
        size_t hdr_len = (p + 3) & ~(size_t)3;
        size_t s1 = (ef->flags & 1) ? (size_t)((ef->size + 255) / 256) * 20 : 0;
        size_t s0 = (ef->flags & 2) ? (size_t)((hi_u + 256) / 256) * 20 : 0;
        hi_off = hdr_len + s1 + s0;
    }
    size_t n_words = (hi_bytes + 7) / 8;
    ef->high_pad = xcalloc(n_words ? n_words : 1, 8);
    memcpy(ef->high_pad, buf + hi_off, hi_bytes);
    bv_init(&ef->high_bv, ef->high_pad, (uint32_t)n_words, (uint32_t)n_hi, (uint32_t)ef->size);
    ef->low_data = buf + hi_off + hi_bytes;
}

static inline uint64_t ef_low_at(const EliasFano *ef, uint64_t idx) {
    if (ef->low_bits == 0) return 0;
    uint64_t bp = idx * ef->low_bits;
    size_t bo = (size_t)(bp >> 3);
    uint64_t w = 0;
    size_t avail = bo < ef->low_bytes ? ef->low_bytes - bo : 0;
    memcpy(&w, ef->low_data + bo, avail > 8 ? 8 : avail);
    return (w >> (bp & 7)) & ef->low_mask;
}

static inline uint64_t ef_get(const EliasFano *ef, uint64_t idx) {
    uint64_t hi = bv_select1(&ef->high_bv, (uint32_t)idx) - idx;
    return (hi << ef->low_bits) | ef_low_at(ef, idx);
}

static uint64_t ef_lower_bound(const EliasFano *ef, uint64_t target) {
    if (target > ef->universe) return ef->size;
    uint64_t hi = target >> ef->low_bits, lo = target & ef->low_mask;
    uint64_t l = (hi == 0) ? 0 : (bv_select0(&ef->high_bv, (uint32_t)(hi - 1)) - (hi - 1));
    uint64_t r = bv_select0(&ef->high_bv, (uint32_t)hi) - hi;
    if (ef->low_bits == 0) return l;
    while (l < r) {
        uint64_t m = (l + r) >> 1;
        if (ef_low_at(ef, m) < lo) l = m + 1; else r = m;
    }
    return l;
}

typedef struct {
    const uint8_t *data;
    size_t dbytes;
    uint32_t w[4], sw[4], sw3_parts[4], sub3_cum[4], sub3_total;
    uint64_t off[4];
    int is_shared;
} ShrunkArray;

static void sa_init(ShrunkArray *sa, const uint8_t *data, size_t dbytes, uint64_t h0, uint64_t h1) {
    sa->data = data; sa->dbytes = dbytes;
    sa->w[0] = (uint32_t)(h1 & 0x7F); sa->w[1] = (uint32_t)((h1 >> 14) & 0x7F);
    sa->w[2] = (uint32_t)((h1 >> 28) & 0x7F); sa->w[3] = (uint32_t)(h0 & 0x7F);
    uint32_t sw3 = (uint32_t)((h1 >> 42) & 0x7F);
    sa->sw[0] = (uint32_t)((h1 >> 7) & 0x7F); sa->sw[1] = (uint32_t)((h1 >> 21) & 0x7F);
    sa->sw[2] = (uint32_t)((h1 >> 35) & 0x7F); sa->sw[3] = sw3;
    uint32_t sw_1 = (uint32_t)(((h1 >> 49) & 0x3F) + 1);
    uint32_t sw_2 = (uint32_t)(((h1 >> 55) & 0x3F) + 1);
    uint32_t sw_3 = (uint32_t)(((h0 >> 7) & 0x3F) + 1);
    sa->sw3_parts[0] = sw3; sa->sw3_parts[1] = sw_1; sa->sw3_parts[2] = sw_2; sa->sw3_parts[3] = sw_3;
    sa->sub3_cum[0] = sw3; sa->sub3_cum[1] = sw3 + sw_1; sa->sub3_cum[2] = sa->sub3_cum[1] + sw_2;
    sa->sub3_cum[3] = sa->sub3_cum[2] + sw_3; sa->sub3_total = sa->sub3_cum[3];
    sa->is_shared = (int)((h1 >> 63) & 1);
    sa->off[0] = h0 >> 13;
    sa->off[1] = sa->off[0] - ((uint64_t)sa->sw[0] << sa->w[0]);
    sa->off[2] = sa->off[1] - ((uint64_t)sa->sw[1] << sa->w[1]);
    sa->off[3] = sa->off[2] - ((uint64_t)sa->sw[2] << sa->w[2]);
}

static inline uint64_t sa_word(const ShrunkArray *sa, size_t widx) {
    size_t bo = widx * 8;
    if (bo >= sa->dbytes) return 0;
    uint64_t v = 0; size_t av = sa->dbytes - bo;
    memcpy(&v, sa->data + bo, av > 8 ? 8 : av);
    return v;
}

static inline uint64_t sa_read_bits(const ShrunkArray *sa, uint64_t bp, uint32_t width) {
    if (width == 0) return 0;
    size_t w0 = (size_t)(bp >> 6); uint32_t rem = (uint32_t)(bp & 63);
    uint64_t v = sa_word(sa, w0) >> rem;
    if (((bp + width - 1) >> 6) != w0) v |= sa_word(sa, w0 + 1) << (64 - rem);
    return (width == 64) ? v : (v & ((1ULL << width) - 1));
}

static uint64_t sa_get(const ShrunkArray *sa, uint32_t idx) {
    if (!sa->is_shared) {
        uint64_t val = sa_read_bits(sa, sa->off[3] + (uint64_t)idx * sa->w[3], sa->w[3]);
        if (sa->sw[3]) {
            uint32_t st = (uint32_t)(val & 3); uint64_t ei = val >> 2;
            return sa_read_bits(sa, sa->off[3] - (ei * sa->sub3_total + sa->sub3_cum[st]), sa->sw3_parts[st]);
        }
        return val;
    }
    uint32_t blk = idx >> 7, ib = idx & 0x7F;
    size_t bptr = (size_t)(sa->off[0] >> 6) + (size_t)blk * 5;
    uint32_t h64 = ib >> 6, h32 = (ib >> 5) & 1, in32 = ib & 31;
    uint64_t tw = sa_word(sa, bptr + (ib >> 5) + h64);
    uint32_t tag = (uint32_t)((tw >> (in32 * 2)) & 3);
    uint64_t sum = sa_word(sa, bptr + 2);
    uint64_t bbit = (sum >> 13) + (h64 ? (sum & 0x1FFF) : 0);
    uint64_t bpos;
    if (h32 == 0) {
        uint64_t s = 0;
        for (uint32_t j = in32; j < 32; j++) s += sa->w[(tw >> (j * 2)) & 3];
        bpos = bbit - s;
    } else {
        uint64_t s = 0;
        for (uint32_t j = 0; j < in32; j++) s += sa->w[(tw >> (j * 2)) & 3];
        bpos = bbit + s;
    }
    uint64_t val = sa_read_bits(sa, bpos, sa->w[tag]);
    if (sa->sw[tag]) {
        if (tag == 3) {
            uint32_t st = (uint32_t)(val & 3); uint64_t ei = val >> 2;
            return sa_read_bits(sa, sa->off[3] - (ei * sa->sub3_total + sa->sub3_cum[st]), sa->sw3_parts[st]);
        }
        return sa_read_bits(sa, sa->off[tag] - (val + 1) * sa->sw[tag], sa->sw[tag]);
    }
    return val;
}

typedef struct {
    int64_t start, numstates, numarcs;
    EliasFano state_offsets, final_states;
    ShrunkArray ilabel_sr, olabel_sr, weight_sr, nextstate_sr, final_w_sr;
    int has_ol, has_w, has_fw;
    BitVec arc_bitmap;
    char **isymbols, **osymbols;
    uint32_t n_isym, n_osym;
} SplitFst;

static char **read_fst_symtab(const uint8_t *buf, size_t *p_io, uint32_t *n_out) {
    size_t p = *p_io; p += 4;
    uint32_t nl = rd_u32(buf + p); p += 4 + nl;
    int64_t sz = rd_i64(buf + p + 8); p += 16;
    char **keys = xcalloc((size_t)sz, sizeof(char *));
    int64_t *vals = xcalloc((size_t)sz, sizeof(int64_t)), maxk = -1;
    for (int64_t i = 0; i < sz; i++) {
        uint32_t sl = rd_u32(buf + p); p += 4;
        keys[i] = xstrdup_n((const char *)(buf + p), sl); p += sl;
        vals[i] = rd_i64(buf + p); p += 8;
        if (vals[i] > maxk) maxk = vals[i];
    }
    *n_out = (uint32_t)(maxk + 1);
    char **arr = xcalloc(*n_out, sizeof(char *));
    for (int64_t i = 0; i < sz; i++) {
        if (vals[i] >= 0) arr[vals[i]] = keys[i]; else free(keys[i]);
    }
    free(keys); free(vals); *p_io = p;
    return arr;
}

static void split_fst_init(SplitFst *fst, const uint8_t *buf, size_t base_off) {
    memset(fst, 0, sizeof(*fst));
    size_t p = 4;
    for (int k = 0; k < 2; k++) { uint32_t n = rd_u32(buf + p); p += 4 + n; }
    int32_t flags = rd_i32(buf + p + 4);
    fst->start = rd_i64(buf + p + 16); fst->numstates = rd_i64(buf + p + 24); fst->numarcs = rd_i64(buf + p + 32);
    p += 40;
    if (flags & 1) fst->isymbols = read_fst_symtab(buf, &p, &fst->n_isym);
    if (flags & 2) fst->osymbols = read_fst_symtab(buf, &p, &fst->n_osym);
    int align16 = (flags & 4) != 0;

    #define F_ALIGN() do { size_t _gp = base_off + p; p = ((_gp + 15) & ~(size_t)15) - base_off; } while (0)
    #define F_EF(ef_out) do { \
        p += 9; uint64_t _bl = rd_u64(buf + p); p += 8; F_ALIGN(); \
        ef_init(&(ef_out), buf + p, (size_t)_bl); p += (size_t)_bl; \
    } while (0)
    #define F_SHRUNK(sa_out) do { \
        uint64_t _db, _h0, _h1; \
        if (rd_u32(buf + p) == 0x7EAF929Du) { \
            p += 8; _db = rd_u64(buf + p); p += 8; _h0 = rd_u64(buf + p); _h1 = rd_u64(buf + p + 8); p += 16; F_ALIGN(); \
        } else { \
            if (align16) F_ALIGN(); \
            _db = rd_u64(buf + p); p += 8; \
            if (align16) F_ALIGN(); \
            _h0 = rd_u64(buf + p); _h1 = rd_u64(buf + p + 8); p += 16; F_ALIGN(); \
        } \
        sa_init(&(sa_out), buf + p, (size_t)_db, _h0, _h1); p += (size_t)_db; \
    } while (0)

    p += 9; F_EF(fst->state_offsets);
    p += 9; F_SHRUNK(fst->ilabel_sr);
    fst->has_ol = buf[p++]; if (fst->has_ol) F_SHRUNK(fst->olabel_sr);
    fst->has_w  = buf[p++]; if (fst->has_w)  F_SHRUNK(fst->weight_sr);
    int has_ns  = buf[p++]; if (has_ns) { ShrunkArray tmp; F_SHRUNK(tmp); }
    p += 9;
    uint64_t bv_nb = rd_u64(buf + p), bv_nw = rd_u64(buf + p + 8); p += 16;
    bv_init(&fst->arc_bitmap, buf + p, (uint32_t)bv_nw, (uint32_t)bv_nb, 0);
    p += (size_t)bv_nw * 8;
    F_SHRUNK(fst->nextstate_sr);
    p += 9; F_EF(fst->final_states);
    fst->has_fw = buf[p++]; if (fst->has_fw) F_SHRUNK(fst->final_w_sr);
    #undef F_ALIGN
    #undef F_EF
    #undef F_SHRUNK
}

static float split_fst_final(const SplitFst *fst, int64_t state) {
    uint64_t pos = ef_lower_bound(&fst->final_states, (uint64_t)state);
    if (pos < fst->final_states.size && ef_get(&fst->final_states, pos) == (uint64_t)state) {
        return fst->has_fw ? f16_to_f32((uint16_t)sa_get(&fst->final_w_sr, (uint32_t)pos)) : 0.0f;
    }
    return INFINITY;
}

typedef struct { char *key; SplitFst fst; } FarEntry;
typedef struct { FarEntry *entries; uint32_t count; } FarArchive;

static void far_load(FarArchive *fa, BlobView bv) {
    memset(fa, 0, sizeof(*fa));
    if (!bv.data || bv.size < 16) return;
    uint64_t n = rd_u64(bv.data + bv.size - 8);
    size_t toc = bv.size - 8 - (size_t)n * 8;
    fa->entries = xcalloc((size_t)n, sizeof(FarEntry));
    for (uint64_t i = 0; i < n; i++) {
        size_t off = (size_t)rd_u64(bv.data + toc + i * 8);
        int32_t kl = rd_i32(bv.data + off);
        size_t foff = off + 4 + (size_t)kl;
        uint32_t n1 = rd_u32(bv.data + foff + 4);
        if (n1 >= 15 && memcmp(bv.data + foff + 8, "split_compactor", 15) == 0) {
            fa->entries[fa->count].key = xstrdup_n((const char *)(bv.data + off + 4), (size_t)kl);
            split_fst_init(&fa->entries[fa->count].fst, bv.data + foff, foff);
            fa->count++;
        } else if (n1 == 33 && memcmp(bv.data + foff + 8, "grm_split_compact_ilabel_lookahead", 34) == 0) {
            size_t p = foff + 8 + n1;
            uint32_t n2 = rd_u32(bv.data + p);
            size_t inner = p + 4 + n2 + 44;
            fa->entries[fa->count].key = xstrdup_n((const char *)(bv.data + off + 4), (size_t)kl);
            split_fst_init(&fa->entries[fa->count].fst, bv.data + inner, inner);
            fa->count++;
        }
    }
}

static const SplitFst *far_get(const FarArchive *fa, const char *key) {
    for (uint32_t i = 0; i < fa->count; i++) {
        if (strcmp(fa->entries[i].key, key) == 0) return &fa->entries[i].fst;
    }
    return NULL;
}

typedef struct { float cost; uint32_t pos; int64_t st; uint16_t len; uint8_t *buf; } FstHeapNode;
static int fst_compose_shortest(const SplitFst *fst, const uint8_t *in, uint32_t in_len, char *out_buf, size_t out_cap) {
    if (!fst) return 0;
    size_t cap = 256, sz = 0, vis_cap = 512, vis_n = 0;
    FstHeapNode *hp = xmalloc(cap * sizeof(FstHeapNode));
    typedef struct { uint32_t pos; int64_t st; float c; } VisNode;
    VisNode *vis = xmalloc(vis_cap * sizeof(VisNode));
    hp[sz++] = (FstHeapNode){0.0f, 0, fst->start, 0, xmalloc(1)};
    int found = 0, pops = 0;
    while (sz > 0 && pops++ < 25000) {
        FstHeapNode cur = hp[0]; hp[0] = hp[--sz];
        size_t idx = 0;
        while (1) {
            size_t l = idx * 2 + 1, r = l + 1, m = idx;
            if (l < sz && hp[l].cost < hp[m].cost) m = l;
            if (r < sz && hp[r].cost < hp[m].cost) m = r;
            if (m == idx) break;
            FstHeapNode tmp = hp[idx]; hp[idx] = hp[m]; hp[m] = tmp; idx = m;
        }
        if (cur.pos == in_len) {
            float fw = split_fst_final(fst, cur.st);
            if (!isinf(fw)) {
                size_t cl = cur.len < out_cap - 1 ? cur.len : out_cap - 1;
                if (cl) memcpy(out_buf, cur.buf, cl);
                out_buf[cl] = '\0'; found = 1; free(cur.buf); break;
            }
        }
        int seen = 0;
        for (size_t i = 0; i < vis_n; i++) {
            if (vis[i].pos == cur.pos && vis[i].st == cur.st) {
                if (cur.cost >= vis[i].c - 1e-6f) { seen = 1; break; }
                vis[i].c = cur.cost; seen = 2; break;
            }
        }
        if (seen == 1) { free(cur.buf); continue; }
        if (seen == 0) {
            if (vis_n == vis_cap) { vis_cap *= 2; vis = xrealloc(vis, vis_cap * sizeof(VisNode)); }
            vis[vis_n++] = (VisNode){cur.pos, cur.st, cur.cost};
        }
        uint64_t a0 = ef_get(&fst->state_offsets, (uint64_t)cur.st);
        uint64_t a1 = ef_get(&fst->state_offsets, (uint64_t)cur.st + 1);
        for (uint64_t a = a0; a < a1; a++) {
            uint32_t il = (uint32_t)sa_get(&fst->ilabel_sr, (uint32_t)a);
            uint32_t npos = cur.pos;
            if (il == 0) { /* epsilon */ }
            else if (cur.pos < in_len && il == in[cur.pos]) npos++;
            else continue;
            uint32_t ol = fst->has_ol ? (uint32_t)sa_get(&fst->olabel_sr, (uint32_t)a) : il;
            float w = fst->has_w ? f16_to_f32((uint16_t)sa_get(&fst->weight_sr, (uint32_t)a)) : 0.0f;
            uint32_t r1 = bv_rank1(&fst->arc_bitmap, (uint32_t)a);
            int64_t ns = bv_bit(&fst->arc_bitmap, (uint32_t)a) ? (int64_t)(r1 + 1) : (int64_t)sa_get(&fst->nextstate_sr, (uint32_t)a - r1);
            uint16_t nlen = cur.len + (ol > 0 && ol < 256 ? 1 : 0);
            uint8_t *nb = xmalloc(nlen + 1);
            if (cur.len) memcpy(nb, cur.buf, cur.len);
            if (ol > 0 && ol < 256) nb[cur.len] = (uint8_t)ol;
            if (sz == cap) { cap *= 2; hp = xrealloc(hp, cap * sizeof(FstHeapNode)); }
            size_t j = sz++; hp[j] = (FstHeapNode){cur.cost + w, npos, ns, nlen, nb};
            while (j > 0) {
                size_t p = (j - 1) >> 1;
                if (hp[p].cost <= hp[j].cost) break;
                FstHeapNode tmp = hp[p]; hp[p] = hp[j]; hp[j] = tmp; j = p;
            }
        }
        free(cur.buf);
    }
    for (size_t i = 0; i < sz; i++) free(hp[i].buf);
    free(hp); free(vis);
    return found;
}

/* ------------------------------------------------------------------------- */
/* FlatBuffer Helpers, Hamlex Lexicon, & MaxEnt Classifiers                  */
/* ------------------------------------------------------------------------- */
static inline const uint8_t *fb_uoff(const uint8_t *tbl, uint16_t slot) {
    if (!slot) return NULL;
    const uint8_t *p = tbl + slot;
    return p + rd_u32(p);
}
static inline uint16_t fb_slot(const uint8_t *tbl, uint32_t idx, uint16_t *n_slots_out) {
    const uint8_t *vt = tbl - rd_i32(tbl);
    uint16_t vsz = rd_u16(vt), ns = (uint16_t)((vsz - 4) / 2);
    if (n_slots_out) *n_slots_out = ns;
    return idx < ns ? rd_u16(vt + 4 + idx * 2) : 0;
}
static inline uint8_t fb_u8(const uint8_t *tbl, uint32_t idx, uint8_t def) {
    uint16_t sl = fb_slot(tbl, idx, NULL);
    return sl ? tbl[sl] : def;
}

typedef struct {
    MarisaLevel *words_trie, *prons_trie, *labels_trie;
    const uint8_t *entries_data;
    EliasFano ef_offsets;
    ShrunkArray word_to_pron;
    char syms[128][8];
    uint32_t n_syms;
    char **labels;
    uint32_t n_labels;
} Hamlex;

static void hamlex_init(Hamlex *hx, BlobView bv) {
    memset(hx, 0, sizeof(*hx));
    const uint8_t *root = bv.data + rd_u32(bv.data);
    const uint8_t *f2 = fb_uoff(root, fb_slot(root, 2, NULL));
    size_t p = (size_t)(fb_uoff(f2, fb_slot(f2, 0, NULL)) + 4 - bv.data);
    hx->words_trie = marisa_parse(bv.data, &p, 1);
    const uint8_t *ev = fb_uoff(f2, fb_slot(f2, 1, NULL));
    hx->entries_data = ev + 4;
    const uint8_t *efv = fb_uoff(f2, fb_slot(f2, 2, NULL));
    ef_init(&hx->ef_offsets, efv + 4, rd_u32(efv));

    const uint8_t *f3 = fb_uoff(root, fb_slot(root, 3, NULL));
    p = (size_t)(fb_uoff(f3, fb_slot(f3, 0, NULL)) + 4 - bv.data);
    hx->prons_trie = marisa_parse(bv.data, &p, 1);
    const uint8_t *stbl = fb_uoff(f3, fb_slot(f3, 1, NULL));
    const uint8_t *so = fb_uoff(stbl, fb_slot(stbl, 0, NULL));
    const uint8_t *sb = fb_uoff(stbl, fb_slot(stbl, 1, NULL)) + 4;
    uint32_t n_so = rd_u32(so);
    hx->n_syms = n_so - 1;
    for (uint32_t i = 0; i < hx->n_syms && i < 128; i++) {
        uint16_t s0 = rd_u16(so + 4 + i * 2), s1 = rd_u16(so + 4 + (i + 1) * 2);
        size_t l = (s1 - s0) < 7 ? (size_t)(s1 - s0) : 7;
        memcpy(hx->syms[i], sb + s0, l); hx->syms[i][l] = '\0';
    }
    const uint8_t *sa = fb_uoff(f3, fb_slot(f3, 2, NULL));
    const uint8_t *sah = sa + fb_slot(sa, 0, NULL);
    const uint8_t *sad = fb_uoff(sa, fb_slot(sa, 1, NULL));
    sa_init(&hx->word_to_pron, sad + 4, rd_u32(sad), rd_u64(sah), rd_u64(sah + 8));

    p = (size_t)(fb_uoff(root, fb_slot(root, 5, NULL)) + 4 - bv.data);
    hx->labels_trie = marisa_parse(bv.data, &p, 1);
    hx->n_labels = hx->labels_trie->term.num_1s;
    hx->labels = xcalloc(hx->n_labels, sizeof(char *));
    uint8_t tmp[128];
    for (uint32_t i = 0; i < hx->n_labels; i++) {
        size_t l = marisa_key(hx->labels_trie, i, tmp);
        hx->labels[i] = xstrdup_n((const char *)tmp, l);
    }
}

typedef struct { uint8_t phs[16]; uint8_t n_phs, stress; } Syl;
typedef struct { Syl syls[16]; uint8_t n_syls; } PronVar;
typedef struct { PronVar vars[6]; uint8_t n_vars; } PronList;
typedef struct { uint32_t mask, ref_wid, ref_idx; uint16_t lbls[4]; uint8_t n_lbls, syntax, has_syntax, is_phrase; } EntrySub;

static int hx_decode_subs(const Hamlex *hx, uint32_t idx, EntrySub *subs, int max_s, int depth) {
    if (depth > 4 || idx + 1 >= hx->ef_offsets.size) return 0;
    size_t s = (size_t)ef_get(&hx->ef_offsets, idx), e = (size_t)ef_get(&hx->ef_offsets, idx + 1);
    const uint8_t *sl = hx->entries_data + s; size_t len = e - s, p = 0;
    if (!len) return 0;
    uint64_t first = read_varint(sl, len, &p);
    if (p == len) return hx_decode_subs(hx, (uint32_t)first, subs, max_s, depth + 1);
    p = 0; int ns = 0;
    while (p < len && ns < max_s) {
        EntrySub *es = &subs[ns]; memset(es, 0, sizeof(*es));
        es->mask = (uint32_t)read_varint(sl, len, &p);
        if (es->mask & 1) { es->ref_wid = (uint32_t)read_varint(sl, len, &p); es->ref_idx = (uint32_t)read_varint(sl, len, &p); }
        if (es->mask & 4) {
            while (p < len) {
                uint64_t v = read_varint(sl, len, &p);
                if (es->n_lbls < 4 && (v >> 1) < hx->n_labels) es->lbls[es->n_lbls++] = (uint16_t)(v >> 1);
                if (v & 1) break;
            }
        }
        if ((es->mask & 8) && p < len) { es->syntax = sl[p++]; es->has_syntax = 1; }
        if ((es->mask & 16) && p < len) p++;
        if (es->mask & 32) { es->is_phrase = 1; ns++; break; }
        ns++;
    }
    return ns;
}

static int hx_parse_prons(const Hamlex *hx, const uint8_t *raw, size_t len, PronList *lists, int max_l, const uint8_t *ph_id_fn(const char *s, void *ctx), void *ctx) {
    int nl = 0; size_t l0 = 0;
    while (l0 <= len && nl < max_l) {
        size_t l1 = l0; while (l1 < len && raw[l1] != 0) l1++;
        PronList *pl = &lists[nl]; memset(pl, 0, sizeof(*pl));
        size_t v0 = l0;
        while (v0 <= l1 && pl->n_vars < 6) {
            size_t v1 = v0; while (v1 < l1 && raw[v1] != 1) v1++;
            PronVar *pv = &pl->vars[pl->n_vars]; memset(pv, 0, sizeof(*pv));
            size_t s0 = v0;
            while (s0 <= v1 && pv->n_syls < 16) {
                size_t s1 = s0; while (s1 < v1 && raw[s1] != 3) s1++;
                if (s1 > s0) {
                    Syl *sy = &pv->syls[pv->n_syls]; sy->n_phs = 0; sy->stress = 100;
                    for (size_t k = s0; k < s1 && sy->n_phs < 16; k++) {
                        int idx = (int)raw[k] - 3;
                        if (idx < 0 || (uint32_t)idx >= hx->n_syms) continue;
                        char sym[8]; strcpy(sym, hx->syms[idx]);
                        if (strcmp(sym, ".") == 0) continue;
                        size_t slen = strlen(sym);
                        if (slen && sym[slen - 1] == '"') { sy->stress = 101; sym[--slen] = '\0'; }
                        else if (slen && sym[slen - 1] == '%') { if (sy->stress != 101) sy->stress = 102; sym[--slen] = '\0'; }
                        else if (slen && sym[slen - 1] == '-') { sym[--slen] = '\0'; }
                        sy->phs[sy->n_phs++] = *ph_id_fn(sym, ctx);
                    }
                    if (sy->n_phs > 0) pv->n_syls++;
                }
                s0 = s1 + 1;
            }
            if (pv->n_syls > 0) pl->n_vars++;
            v0 = v1 + 1;
        }
        if (pl->n_vars > 0) nl++;
        l0 = l1 + 1;
    }
    return nl;
}

typedef struct {
    EliasFano ef;
    uint8_t enc_type, hash_type;
    const float *weights;
    const uint8_t *idx8;
    const uint16_t *idx16;
} FeatureIndexer;

typedef struct {
    char **classes;
    uint32_t n_classes;
    FeatureIndexer fi;
} MeSingleModel;

typedef struct {
    MarisaLevel *trie;
    const uint8_t *me_base, *mvec;
    uint32_t cnt;
    MeSingleModel *models;
    uint8_t *loaded;
} MaxEnt;

static void maxent_init(MaxEnt *me, BlobView bv) {
    memset(me, 0, sizeof(*me));
    const uint8_t *hit = NULL;
    for (size_t i = 4; i + 4 <= bv.size; i++) {
        if (memcmp(bv.data + i, "ME00", 4) == 0) { hit = bv.data + i - 4; break; }
    }
    if (!hit) return;
    me->me_base = hit;
    const uint8_t *root = hit + rd_u32(hit);
    size_t p = (size_t)(fb_uoff(root, fb_slot(root, 0, NULL)) + 4 - hit);
    me->trie = marisa_parse(hit, &p, 1);
    me->mvec = fb_uoff(root, fb_slot(root, 1, NULL));
    me->cnt = rd_u32(me->mvec);
    me->models = xcalloc(me->cnt, sizeof(MeSingleModel));
    me->loaded = xcalloc(me->cnt, 1);
}

static MeSingleModel *me_get(MaxEnt *me, uint32_t mid) {
    if (!me->loaded[mid]) {
        const uint8_t *off = me->mvec + 4 + mid * 4 + rd_u32(me->mvec + 4 + mid * 4);
        const uint8_t *cvec = fb_uoff(off, fb_slot(off, 0, NULL));
        MeSingleModel *sm = &me->models[mid];
        sm->n_classes = rd_u32(cvec);
        sm->classes = xcalloc(sm->n_classes, sizeof(char *));
        for (uint32_t j = 0; j < sm->n_classes; j++) {
            const uint8_t *sp = cvec + 4 + j * 4 + rd_u32(cvec + 4 + j * 4);
            sm->classes[j] = xstrdup_n((const char *)(sp + 4), rd_u32(sp));
        }
        const uint8_t *fit = fb_uoff(off, fb_slot(off, 1, NULL));
        const uint8_t *efv = fb_uoff(fit, fb_slot(fit, 0, NULL));
        ef_init(&sm->fi.ef, efv + 4, rd_u32(efv));
        sm->fi.enc_type = fb_u8(fit, 1, 1);
        sm->fi.hash_type = fb_u8(fit, 3, 0);
        const uint8_t *wt = fb_uoff(fit, fb_slot(fit, 2, NULL));
        const uint8_t *w0 = fb_uoff(wt, fb_slot(wt, 0, NULL));
        sm->fi.weights = (const float *)(w0 + 4);
        uint16_t s1 = fb_slot(wt, 1, NULL);
        if (s1 && sm->fi.enc_type == 2) sm->fi.idx8 = fb_uoff(wt, s1) + 4;
        else if (s1 && sm->fi.enc_type == 3) sm->fi.idx16 = (const uint16_t *)(fb_uoff(wt, s1) + 4);
        me->loaded[mid] = 1;
    }
    return &me->models[mid];
}

static float fi_weight(const FeatureIndexer *fi, const char *key) {
    size_t kl = strlen(key);
    uint32_t fp = fi->hash_type == 1 ? xxh32((const uint8_t *)key, kl, 0) :
                  (fi->hash_type == 2 ? xxh3_64_u32((const uint8_t *)key, kl) :
                                        farmhash32((const uint8_t *)key, kl));
    uint64_t pos = ef_lower_bound(&fi->ef, fp);
    if (pos < fi->ef.size && ef_get(&fi->ef, pos) == fp) {
        size_t wi = (size_t)pos;
        if (fi->idx8) wi = fi->idx8[pos];
        else if (fi->idx16) wi = fi->idx16[pos];
        return rd_f32(&fi->weights[wi]);
    }
    return 0.0f;
}

static const char *me_classify(MaxEnt *me, const char *q, char (*feats)[128], int nf) {
    int32_t mid = marisa_lookup(me->trie, q, strlen(q));
    if (mid < 0) return NULL;
    MeSingleModel *sm = me_get(me, (uint32_t)mid);
    if (sm->n_classes == 1) return sm->classes[0];
    if (sm->n_classes == 2) {
        double sc = fi_weight(&sm->fi, "");
        for (int i = 0; i < nf; i++) sc += fi_weight(&sm->fi, feats[i]);
        return sc > 0.0 ? sm->classes[0] : sm->classes[1];
    }
    uint32_t bc = 0; double bs = -1e30;
    for (uint32_t c = 0; c < sm->n_classes; c++) {
        char buf[160];
        snprintf(buf, sizeof(buf), "%u:", c);
        double sc = fi_weight(&sm->fi, buf);
        for (int i = 0; i < nf; i++) {
            snprintf(buf, sizeof(buf), "%u:%s", c, feats[i]);
            sc += fi_weight(&sm->fi, buf);
        }
        if (sc >= bs) { bs = sc; bc = c; }
    }
    return sm->classes[bc];
}

typedef struct { MaxEnt me; int use_ctx, use_cap, use_pos, use_cpos, use_foc; } HomographModel;
static void hcm_init(HomographModel *hm, BlobView bv) {
    memset(hm, 0, sizeof(*hm));
    if (!bv.data) return;
    const uint8_t *root = bv.data + rd_u32(bv.data);
    const uint8_t *cfg = fb_uoff(root, fb_slot(root, 0, NULL));
    hm->use_ctx = fb_u8(cfg, 1, 1); hm->use_cap = fb_u8(cfg, 2, 1);
    hm->use_pos = fb_u8(cfg, 3, 0); hm->use_cpos = fb_u8(cfg, 4, 0); hm->use_foc = fb_u8(cfg, 5, 0);
    maxent_init(&hm->me, bv);
}

static const char *hcm_resolve(HomographModel *hm, int idx, const char **rtoks, const char **ltoks, const char **fpos, int nt) {
    if (!hm->me.trie || marisa_lookup(hm->me.trie, ltoks[idx], strlen(ltoks[idx])) < 0) return NULL;
    char feats[24][128]; int nf = 0;
    const char *wl1 = idx > 0 ? ltoks[idx - 1] : "", *wl2 = idx > 1 ? ltoks[idx - 2] : "";
    const char *wr1 = idx + 1 < nt ? ltoks[idx + 1] : "", *wr2 = idx + 2 < nt ? ltoks[idx + 2] : "";
    if (hm->use_foc) snprintf(feats[nf++], 128, "W:%s", ltoks[idx]);
    if (hm->use_ctx) {
        snprintf(feats[nf++], 128, "WL1:%s", wl1); snprintf(feats[nf++], 128, "WL2:%s", wl2);
        snprintf(feats[nf++], 128, "WL2:%s_WL1:%s", wl2, wl1);
        snprintf(feats[nf++], 128, "WR1:%s", wr1); snprintf(feats[nf++], 128, "WR2:%s", wr2);
        snprintf(feats[nf++], 128, "WR1:%s_WR2:%s", wr1, wr2);
        snprintf(feats[nf++], 128, "WL1:%s_WR1:%s", wl1, wr1);
    }
    if (hm->use_cap) {
        int has_u = 0, has_l = 0, first_u = 0, cnt = 0;
        for (const char *p = rtoks[idx]; *p; p++) {
            if (isalpha((unsigned char)*p)) {
                int u = isupper((unsigned char)*p) != 0;
                if (cnt == 0) first_u = u;
                if (u) has_u = 1; else has_l = 1;
                cnt++;
            }
        }
        if (cnt > 0) {
            if (has_u && !has_l) snprintf(feats[nf++], 128, "C:upper");
            else if (first_u && has_l && !strpbrk(rtoks[idx] + 1, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")) snprintf(feats[nf++], 128, "C:first");
            else if (has_u) snprintf(feats[nf++], 128, "C:mixed");
        }
    }
    if (hm->use_pos && fpos) snprintf(feats[nf++], 128, "T:%s", fpos[idx]);
    return me_classify(&hm->me, ltoks[idx], feats, nf);
}

/* ------------------------------------------------------------------------- */
/* Stage C: SAFT Portable Morphology Tagger (en_morphology)                  */
/* ------------------------------------------------------------------------- */
typedef struct {
    char pos[16], fpos[16];
} SaftLabel;

typedef struct {
    float *emb[7];
    uint32_t rows[7], cols[7];
    const float *hw0, *hb0, *hw1, *hb1, *smw, *smb;
    uint32_t h0_in, h0_out, h1_out, n_labels;
    SaftLabel labels[64];
} SaftTagger;

static void saft_decode_f1(const uint8_t *mv, size_t len, float **out_ptr, uint32_t *r_out, uint32_t *c_out, const float **f32_out) {
    PbIter it = {mv, len, 0}; PbField f;
    uint32_t rows = 0, cols = 0, qt = 0; const uint8_t *rb = NULL, *sb = NULL;
    while (pb_next(&it, &f)) {
        if (f.fn == 1 && f.wt == 0) rows = (uint32_t)f.var;
        else if (f.fn == 2 && f.wt == 0) cols = (uint32_t)f.var;
        else if ((f.fn == 3 || f.fn == 7) && f.wt == 2) rb = f.bytes;
        else if (f.fn == 4 && f.wt == 0) qt = (uint32_t)f.var;
        else if (f.fn == 8 && f.wt == 2) sb = f.bytes;
    }
    *r_out = rows; *c_out = cols;
    if (f32_out) { *f32_out = (const float *)rb; return; }
    float *mat = xmalloc((size_t)rows * cols * sizeof(float));
    if (qt == 1 && sb) {
        for (uint32_t r = 0; r < rows; r++) {
            float sc = bf16_to_f32(rd_u16(sb + r * 2));
            for (uint32_t c = 0; c < cols; c++) mat[r * cols + c] = (float)((int)rb[r * cols + c] - 128) * sc;
        }
    } else if (rb) {
        memcpy(mat, rb, (size_t)rows * cols * sizeof(float));
    }
    *out_ptr = mat;
}

static void saft_init(SaftTagger *st, BlobView bv) {
    memset(st, 0, sizeof(*st));
    if (!bv.data) return;
    size_t p = 25;
    uint32_t hl = rd_u32(bv.data + p); p += 4;
    PbIter hit = {bv.data + p, hl, 0}; PbField hf;
    uint32_t align = 16, bsz[8] = {0}; int nb = 0;
    while (pb_next(&hit, &hf)) {
        if (hf.fn == 3) align = (uint32_t)hf.var;
        else if (hf.fn == 4 && hf.wt == 2 && nb < 8) {
            PbIter sit = {hf.bytes, hf.blen, 0}; PbField sf;
            while (pb_next(&sit, &sf)) if (sf.fn == 1) bsz[nb] = (uint32_t)sf.var;
            nb++;
        }
    }
    p += hl;
    uint32_t dl = rd_u32(bv.data + p); p += 4 + dl;
    const uint8_t *blobs[8];
    for (int i = 0; i < nb; i++) {
        p = (p + align - 1) & ~(size_t)(align - 1);
        blobs[i] = bv.data + p; p += bsz[i];
    }
    const uint8_t *b0 = blobs[0]; size_t b0l = bsz[0];
    for (size_t q = 0; q + 6 < b0l; q++) {
        if (b0[q] == '\n' && b0[q + 1] == 3 && memcmp(b0 + q + 2, "POS\x12", 4) == 0 && st->n_labels < 64) {
            size_t r = q + 6; uint8_t l1 = b0[r++];
            SaftLabel *sl = &st->labels[st->n_labels++];
            size_t c1 = l1 < 15 ? l1 : 15; memcpy(sl->pos, b0 + r, c1); sl->pos[c1] = '\0';
            for (size_t k = r; k + 7 < b0l && k < q + 40; k++) {
                if (b0[k] == '\n' && b0[k + 1] == 4 && memcmp(b0 + k + 2, "fPOS\x12", 5) == 0) {
                    uint8_t l2 = b0[k + 7];
                    size_t c2 = l2 < 15 ? l2 : 15; memcpy(sl->fpos, b0 + k + 8, c2); sl->fpos[c2] = '\0';
                    break;
                }
            }
        }
    }
    PbIter nit = {blobs[1], bsz[1], 0}; PbField nf;
    int e_idx = 0, hw_idx = 0, hb_idx = 0;
    uint32_t r_tmp, c_tmp;
    while (pb_next(&nit, &nf)) {
        if (nf.wt != 2) continue;
        if (nf.fn == 1 && e_idx < 7) { saft_decode_f1(nf.bytes, nf.blen, &st->emb[e_idx], &st->rows[e_idx], &st->cols[e_idx], NULL); e_idx++; }
        else if (nf.fn == 2 && hw_idx == 0) { saft_decode_f1(nf.bytes, nf.blen, NULL, &st->h0_in, &st->h0_out, &st->hw0); hw_idx++; }
        else if (nf.fn == 2 && hw_idx == 1) { saft_decode_f1(nf.bytes, nf.blen, NULL, &r_tmp, &st->h1_out, &st->hw1); hw_idx++; }
        else if (nf.fn == 3 && hb_idx == 0) { saft_decode_f1(nf.bytes, nf.blen, NULL, &r_tmp, &c_tmp, &st->hb0); hb_idx++; }
        else if (nf.fn == 3 && hb_idx == 1) { saft_decode_f1(nf.bytes, nf.blen, NULL, &r_tmp, &c_tmp, &st->hb1); hb_idx++; }
        else if (nf.fn == 4) { saft_decode_f1(nf.bytes, nf.blen, NULL, &r_tmp, &c_tmp, &st->smw); }
        else if (nf.fn == 5) { saft_decode_f1(nf.bytes, nf.blen, NULL, &r_tmp, &c_tmp, &st->smb); }
    }
}

static uint32_t saft_cap_cat(const char *tok, int idx) {
    int has_u = 0, has_l = 0;
    for (const char *p = tok; *p; p++) {
        if (isupper((unsigned char)*p)) has_u = 1;
        else if (islower((unsigned char)*p)) has_l = 1;
    }
    if (!has_u && !has_l) return 4;
    if (!has_u && has_l) return 0;
    if (has_u && !has_l) return 1;
    return idx == 0 ? 3 : 2;
}

static void saft_add_ngrams(float *dst, const float *tbl, uint32_t dim, uint32_t cols, const char *tok, int n) {
    char buf[256];
    size_t tl = strlen(tok);
    if (tl > 250) tl = 250;
    buf[0] = '^'; memcpy(buf + 1, tok, tl); buf[1 + tl] = '$';
    size_t bl = tl + 2;
    if ((int)bl < n) {
        uint32_t id = saft_hash32((const uint8_t *)buf, bl, 0xBEEFu) % dim;
        for (uint32_t c = 0; c < cols; c++) dst[c] += tbl[id * cols + c];
    } else {
        for (size_t i = 0; i <= bl - (size_t)n; i++) {
            uint32_t id = saft_hash32((const uint8_t *)(buf + i), (size_t)n, 0xBEEFu) % dim;
            for (uint32_t c = 0; c < cols; c++) dst[c] += tbl[id * cols + c];
        }
    }
}

static void saft_mlp_layer(const float *x, const float *w, const float *b, float *y, uint32_t in_d, uint32_t out_d, int relu) {
    for (uint32_t j = 0; j < out_d; j++) y[j] = rd_f32(&b[j]);
    for (uint32_t i = 0; i < in_d; i++) {
        float xi = x[i];
        const float *wi = w + (size_t)i * out_d;
        for (uint32_t j = 0; j < out_d; j++) y[j] += xi * rd_f32(&wi[j]);
    }
    if (relu) for (uint32_t j = 0; j < out_d; j++) if (y[j] < 0.0f) y[j] = 0.0f;
}

static void saft_tag(const SaftTagger *st, const char **toks, int nt, const char **pos_out, const char **fpos_out) {
    if (!st->n_labels || nt <= 0) return;
    float *X = xmalloc(st->h0_in * sizeof(float));
    float *h0 = xmalloc(st->h0_out * sizeof(float));
    float *h1 = xmalloc(st->h1_out * sizeof(float));
    float *lg = xmalloc(st->n_labels * sizeof(float));
    static const int off8[8] = {0, -1, -2, -3, -4, 1, 2, 3};
    static const int off3[3] = {0, -1, 1};
    static const int off7[7] = {0, -1, 1, -2, 2, -3, 3};
    static const int cpos[18] = {0,1,2,3,4,5,6,7,8,-1,-2,-3,-4,-5,-6,-7,-8,-9};

    for (int i = 0; i < nt; i++) {
        memset(X, 0, st->h0_in * sizeof(float));
        size_t col = 0;
        for (int k = 0; k < 8; k++) {
            int j = i + off8[k];
            if (j >= 0 && j < nt) saft_add_ngrams(X + col, st->emb[0], 500, 24, toks[j], 2);
            else for (uint32_t c = 0; c < 24; c++) X[col + c] += st->emb[0][500 * 24 + c];
            col += 24;
        }
        for (int k = 0; k < 3; k++) {
            int j = i + off3[k];
            uint32_t cid = (j >= 0 && j < nt) ? saft_cap_cat(toks[j], j) : 5;
            memcpy(X + col, st->emb[1] + cid * 4, 4 * sizeof(float));
            col += 4;
        }
        for (int k = 0; k < 8; k++) {
            int j = i + off8[k];
            if (j >= 0 && j < nt) {
                uint32_t wid = saft_hash32((const uint8_t *)toks[j], strlen(toks[j]), 0xBEEFu) % 10000;
                memcpy(X + col, st->emb[2] + wid * 8, 8 * sizeof(float));
            }
            col += 8;
        }
        const char *cur = toks[i];
        int has_d = 0, has_hy = 0, all_p = (*cur != '\0');
        for (const char *p = cur; *p; p++) {
            if (*p >= '0' && *p <= '9') has_d = 1;
            if (*p == '-') has_hy = 1;
            if (isalnum((unsigned char)*p)) all_p = 0;
        }
        uint32_t qc = (strcmp(cur, "\"") == 0) ? 1 : (strcmp(cur, "'") == 0 ? 3 : 0);
        uint32_t oth[4] = {(uint32_t)has_d, (uint32_t)has_hy, (uint32_t)all_p, qc};
        for (int k = 0; k < 4; k++) { memcpy(X + col, st->emb[3] + oth[k] * 4, 4 * sizeof(float)); col += 4; }
        for (int k = 0; k < 8; k++) {
            int j = i + off8[k];
            if (j >= 0 && j < nt) saft_add_ngrams(X + col, st->emb[4], 4000, 24, toks[j], 4);
            else for (uint32_t c = 0; c < 24; c++) X[col + c] += st->emb[4][4000 * 24 + c];
            col += 24;
        }
        for (int k = 0; k < 8; k++) {
            int j = i + off8[k];
            if (j >= 0 && j < nt) saft_add_ngrams(X + col, st->emb[5], 2000, 24, toks[j], 3);
            else for (uint32_t c = 0; c < 24; c++) X[col + c] += st->emb[5][2000 * 24 + c];
            col += 24;
        }
        for (int k = 0; k < 7; k++) {
            int j = i + off7[k];
            if (j >= 0 && j < nt) {
                const uint8_t *s = (const uint8_t *)toks[j];
                size_t sl = strlen(toks[j]);
                /* UTF-8 character offsets */
                size_t c_start[128], c_len[128], nc = 0, p = 0;
                while (p < sl && nc < 128) {
                    size_t cl = 1;
                    if ((s[p] & 0xE0) == 0xC0) cl = 2;
                    else if ((s[p] & 0xF0) == 0xE0) cl = 3;
                    else if ((s[p] & 0xF8) == 0xF0) cl = 4;
                    if (p + cl > sl) cl = sl - p;
                    c_start[nc] = p; c_len[nc] = cl; nc++; p += cl;
                }
                for (int cp_i = 0; cp_i < 18; cp_i++) {
                    int ci = cpos[cp_i] >= 0 ? cpos[cp_i] : (int)nc + cpos[cp_i];
                    if (ci >= 0 && (size_t)ci < nc) {
                        uint32_t h = saft_hash32(s + c_start[ci], c_len[ci], 0xBEEFu) % 256;
                        memcpy(X + col, st->emb[6] + h * 4, 4 * sizeof(float));
                    }
                    col += 4;
                }
            } else {
                col += 18 * 4;
            }
        }
        saft_mlp_layer(X, st->hw0, st->hb0, h0, st->h0_in, st->h0_out, 1);
        saft_mlp_layer(h0, st->hw1, st->hb1, h1, st->h0_out, st->h1_out, 1);
        saft_mlp_layer(h1, st->smw, st->smb, lg, st->h1_out, st->n_labels, 0);
        uint32_t best = 0;
        for (uint32_t c = 1; c < st->n_labels; c++) if (lg[c] > lg[best]) best = c;
        pos_out[i] = st->labels[best].pos;
        fpos_out[i] = st->labels[best].fpos;
    }
    free(X); free(h0); free(h1); free(lg);
}

static uint8_t fpos_to_syntax(const char *fp) {
    if (!fp) return 2;
    if (!strcmp(fp,"WDT")||!strcmp(fp,"WP")||!strcmp(fp,"WP$")||!strcmp(fp,"DT")||!strcmp(fp,"EX")) return 8;
    if (!strcmp(fp,"IN")||!strcmp(fp,"CC")||!strcmp(fp,"TO")||!strcmp(fp,"PRP")||!strcmp(fp,"PRP$")||
        !strcmp(fp,"PDT")||!strcmp(fp,"MD")||!strcmp(fp,"RP")||!strcmp(fp,"POS")) return 1;
    return 2;
}

/* ------------------------------------------------------------------------- */
/* Non-Geo AmbiguityClassifier + POSIX Regex Engine + RegexpRewriter         */
/* ------------------------------------------------------------------------- */
static char *re2_to_ere(const char *pat, int *icase_out, int *grp_map_pos, int *n_grp_before) {
    size_t cap = strlen(pat) * 4 + 32, len = 0;
    char *out = xmalloc(cap);
    *icase_out = 0;
    int gcnt = 0;
    for (const char *p = pat; *p; ) {
        if (len + 64 >= cap) { cap *= 2; out = xrealloc(out, cap); }
        if (strncmp(p, "(?i:", 4) == 0) {
            *icase_out = 1;
            if (*(p + 4) == ')') { p += 5; continue; }
            out[len++] = '('; gcnt++; p += 4; continue;
        }
        if (strncmp(p, "(?:", 3) == 0) { out[len++] = '('; gcnt++; p += 3; continue; }
        if (strncmp(p, "[[:alpha:]]", 11) == 0) { memcpy(out + len, "[A-Za-z]", 8); len += 8; p += 11; continue; }
        if (strncmp(p, "[[:^alpha:]]", 12) == 0) { memcpy(out + len, "[^A-Za-z]", 9); len += 9; p += 12; continue; }
        if (strncmp(p, "[[:digit:]]", 11) == 0 || strncmp(p, "[[:digit]]", 10) == 0) {
            memcpy(out + len, "[0-9]", 5); len += 5; p += (p[9] == ':' ? 11 : 10); continue;
        }
        if (strncmp(p, "[[:upper:]]", 11) == 0) { memcpy(out + len, "[A-Z]", 5); len += 5; p += 11; continue; }
        if (strncmp(p, "[[:lower:]]", 11) == 0) { memcpy(out + len, "[a-z]", 5); len += 5; p += 11; continue; }
        if (strncmp(p, "[[:word:]]", 10) == 0) { memcpy(out + len, "[A-Za-z0-9_]", 12); len += 12; p += 10; continue; }
        if (strncmp(p, "[[:punct:]]", 11) == 0) {
            const char *rep = "[!\"#$%&'()*+,\\-./:;<=>?@[\\]^_`{|}~]";
            size_t rl = strlen(rep); memcpy(out + len, rep, rl); len += rl; p += 11; continue;
        }
        if (*p == '\\' && p[1]) {
            if (p[1] == 'd') { memcpy(out + len, "[0-9]", 5); len += 5; p += 2; continue; }
            if (p[1] == 'D') { memcpy(out + len, "[^0-9]", 6); len += 6; p += 2; continue; }
            if (p[1] == 'S') { memcpy(out + len, "[^ \t\n\r]", 7); len += 7; p += 2; continue; }
            if (p[1] == 's') { memcpy(out + len, "[ \t\n\r]", 6); len += 6; p += 2; continue; }
            if (p[1] == 'W') { memcpy(out + len, "[^A-Za-z0-9_]", 13); len += 13; p += 2; continue; }
            if (p[1] == 'w') { memcpy(out + len, "[A-Za-z0-9_]", 12); len += 12; p += 2; continue; }
            if (p[1] == 'p' && p[2] == 'L') { memcpy(out + len, "[A-Za-z]", 8); len += 8; p += 3; continue; }
            if (p[1] == 'P' && p[2] == 'L') { memcpy(out + len, "[^A-Za-z]", 9); len += 9; p += 3; continue; }
            if (p[1] == 'p' && p[2] == 'N') { memcpy(out + len, "[0-9]", 5); len += 5; p += 3; continue; }
            if (p[1] == 'p' && p[2] == 'P') { memcpy(out + len, "[[:punct:]]", 11); len += 11; p += 3; continue; }
            if (p[1] == 'z') { out[len++] = '$'; p += 2; continue; }
            if (p[1] == 'b') { p += 2; continue; } /* strip \b fallback */
            out[len++] = *p++; out[len++] = *p++; continue;
        }
        if (*p == '(') gcnt++;
        out[len++] = *p++;
    }
    out[len] = '\0';
    if (n_grp_before) *n_grp_before = gcnt;
    (void)grp_map_pos;
    return out;
}

typedef struct {
    char **keys; int n_keys;
    char *target; int is_grammar, is_def, sent_init, sent_final, prev_nnp, next_nnp, is_nnp;
    char **subp, **next_w, **prev_w, **adj_w, **next_sem, **prev_sem, **case_nm, **pos_cat, **pos_tag, **re_nm, **re_sm;
    int n_subp, n_nw, n_pw, n_aw, n_ns, n_ps, n_cn, n_pc, n_pt, n_rn, n_rs;
} DisambigRule;

typedef struct { const char *key; int rule_idx; } DisambigIdx;
typedef struct {
    DisambigRule *rules;
    int n_rules;
    DisambigIdx *idx;
    int n_idx;
    FarArchive map_far;
} Disambiguator;

static int dis_idx_cmp(const void *a, const void *b) {
    return strcmp(((const DisambigIdx *)a)->key, ((const DisambigIdx *)b)->key);
}

static void add_str_list(char ***arr, int *cnt, const uint8_t *b, size_t n) {
    *arr = xrealloc(*arr, (size_t)(*cnt + 1) * sizeof(char *));
    (*arr)[(*cnt)++] = xstrdup_n((const char *)b, n);
}

static void disambig_init(Disambiguator *da, BlobView rules_bv, BlobView map_bv) {
    memset(da, 0, sizeof(*da));
    far_load(&da->map_far, map_bv);
    if (!rules_bv.data) return;
    int cap = 1024;
    da->rules = xmalloc((size_t)cap * sizeof(DisambigRule));
    PbIter it = {rules_bv.data, rules_bv.size, 0}; PbField f;
    while (pb_next(&it, &f)) {
        if (f.fn != 1 || f.wt != 2) continue;
        DisambigRule r; memset(&r, 0, sizeof(r));
        int is_geo = 0;
        PbIter rit = {f.bytes, f.blen, 0}; PbField rf;
        while (pb_next(&rit, &rf)) {
            if (rf.fn == 1 && rf.wt == 2) add_str_list(&r.keys, &r.n_keys, rf.bytes, rf.blen);
            else if (rf.fn == 2 && rf.wt == 2) {
                PbIter eit = {rf.bytes, rf.blen, 0}; PbField ef;
                while (pb_next(&eit, &ef)) if (ef.wt == 2) {
                    PbIter sit = {ef.bytes, ef.blen, 0}; PbField sf;
                    while (pb_next(&sit, &sf)) {
                        if (sf.fn == 1 && sf.wt == 2) { free(r.target); r.target = xstrdup_n((const char *)sf.bytes, sf.blen); r.is_grammar = 1; }
                        else if (sf.fn == 2 && sf.wt == 2) { free(r.target); r.target = xstrdup_n((const char *)sf.bytes, sf.blen); r.is_grammar = 0; }
                    }
                }
            }
            else if (rf.fn == 4 && rf.wt == 0) r.is_def = rf.var != 0;
            else if (rf.fn == 5 && rf.wt == 2) {
                PbIter sit = {rf.bytes, rf.blen, 0}; PbField sf;
                while (pb_next(&sit, &sf)) if (sf.fn == 1 && sf.wt == 2) add_str_list(&r.subp, &r.n_subp, sf.bytes, sf.blen);
            }
            else if (rf.fn == 6 && rf.wt == 2) add_str_list(&r.next_w, &r.n_nw, rf.bytes, rf.blen);
            else if (rf.fn == 7 && rf.wt == 2) add_str_list(&r.prev_w, &r.n_pw, rf.bytes, rf.blen);
            else if (rf.fn == 8 && rf.wt == 2) add_str_list(&r.adj_w, &r.n_aw, rf.bytes, rf.blen);
            else if (rf.fn == 9 && rf.wt == 2) add_str_list(&r.next_sem, &r.n_ns, rf.bytes, rf.blen);
            else if (rf.fn == 10 && rf.wt == 2) add_str_list(&r.prev_sem, &r.n_ps, rf.bytes, rf.blen);
            else if (rf.fn == 13 && rf.wt == 0) r.sent_init = rf.var != 0;
            else if (rf.fn == 14 && rf.wt == 0) r.sent_final = rf.var != 0;
            else if (rf.fn == 16 && rf.wt == 2) add_str_list(&r.case_nm, &r.n_cn, rf.bytes, rf.blen);
            else if (rf.fn == 17 && rf.wt == 0) r.prev_nnp = rf.var != 0;
            else if (rf.fn == 18 && rf.wt == 0) r.next_nnp = rf.var != 0;
            else if (rf.fn == 19 && rf.wt == 2) add_str_list(&r.pos_cat, &r.n_pc, rf.bytes, rf.blen);
            else if (rf.fn == 20 || rf.fn == 21) is_geo = 1;
            else if (rf.fn == 25 && rf.wt == 2) add_str_list(&r.re_nm, &r.n_rn, rf.bytes, rf.blen);
            else if (rf.fn == 26 && rf.wt == 2) add_str_list(&r.re_sm, &r.n_rs, rf.bytes, rf.blen);
            else if (rf.fn == 27 && rf.wt == 0) r.is_nnp = rf.var != 0;
            else if (rf.fn == 29 && rf.wt == 2) add_str_list(&r.pos_tag, &r.n_pt, rf.bytes, rf.blen);
        }
        if (is_geo || !r.target) { free(r.target); continue; }
        for (int k = 0; k < r.n_keys; k++) {
            for (char *q = r.keys[k]; *q; q++) *q = (char)tolower((unsigned char)*q);
        }
        if (da->n_rules == cap) { cap *= 2; da->rules = xrealloc(da->rules, (size_t)cap * sizeof(DisambigRule)); }
        da->rules[da->n_rules++] = r;
    }
    int tot_k = 0;
    for (int i = 0; i < da->n_rules; i++) tot_k += da->rules[i].n_keys;
    da->idx = xmalloc((size_t)(tot_k ? tot_k : 1) * sizeof(DisambigIdx));
    for (int i = 0; i < da->n_rules; i++) {
        for (int k = 0; k < da->rules[i].n_keys; k++) {
            da->idx[da->n_idx++] = (DisambigIdx){da->rules[i].keys[k], i};
        }
    }
    qsort(da->idx, (size_t)da->n_idx, sizeof(DisambigIdx), dis_idx_cmp);
}

static int str_in_arr(const char *s, char **arr, int n) {
    if (!s || !*s) return 0;
    for (int i = 0; i < n; i++) if (strcmp(s, arr[i]) == 0) return 1;
    return 0;
}

static int disambig_match_re(const char *pat, const char *utt, const char *foc) {
    size_t fl = strlen(foc), pl = strlen(pat);
    char *sub = xmalloc(pl + fl * 4 + 16);
    size_t len = 0;
    for (size_t i = 0; i < pl; ) {
        if (pat[i] == '<') {
            const char *e = strchr(pat + i, '>');
            if (e) { memcpy(sub + len, foc, fl); len += fl; i = (size_t)(e - pat + 1); continue; }
        }
        sub[len++] = pat[i++];
    }
    sub[len] = '\0';
    int ic = 0; char *ere = re2_to_ere(sub, &ic, NULL, NULL);
    free(sub);
    regex_t rx; int ok = 0;
    if (regcomp(&rx, ere, REG_EXTENDED | REG_NOSUB | (ic ? REG_ICASE : 0)) == 0) {
        ok = (regexec(&rx, utt, 0, NULL, 0) == 0);
        regfree(&rx);
    }
    free(ere);
    return ok;
}

static const char *disambig_resolve(const Disambiguator *da, HomographModel *hcm, int idx,
                                    const char **rtoks, const char **ltoks, const char **sems,
                                    const char **pos_c, const char **fpos, int nt, int *is_gram_out) {
    const char *key = ltoks[idx];
    const DisambigRule *cands[64]; int nc = 0;
    if (da->n_idx > 0) {
        int lo = 0, hi = da->n_idx;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (strcmp(da->idx[mid].key, key) < 0) lo = mid + 1; else hi = mid;
        }
        for (int p = lo; p < da->n_idx && strcmp(da->idx[p].key, key) == 0 && nc < 64; p++) {
            cands[nc++] = &da->rules[da->idx[p].rule_idx];
        }
    }
    if (nc > 0) {
        const char *pw = idx > 0 ? ltoks[idx - 1] : "", *nw = idx + 1 < nt ? ltoks[idx + 1] : "";
        const char *ps = idx > 0 ? sems[idx - 1] : "", *ns = idx + 1 < nt ? sems[idx + 1] : "";
        const char *fp_cur = (fpos && fpos[idx]) ? fpos[idx] : "NN";
        const char *pc_cur = (pos_c && pos_c[idx]) ? pos_c[idx] : "X";
        int pnnp = idx > 0 && fpos && fpos[idx - 1] && (!strcmp(fpos[idx - 1], "NNP") || !strcmp(fpos[idx - 1], "NNPS"));
        int nnnp = idx + 1 < nt && fpos && fpos[idx + 1] && (!strcmp(fpos[idx + 1], "NNP") || !strcmp(fpos[idx + 1], "NNPS"));
        size_t ulen = 0;
        for (int i = 0; i < nt; i++) ulen += strlen(rtoks[i]) + 2;
        char *ul = xmalloc(ulen + 1), *ur = xmalloc(ulen + 1);
        ul[0] = '\0'; ur[0] = '\0';
        for (int i = 0; i < nt; i++) {
            if (i) { strcat(ul, " "); strcat(ur, " "); }
            strcat(ul, ltoks[i]); strcat(ur, rtoks[i]);
        }
        #define D_RET(r_ptr) do { free(ul); free(ur); *is_gram_out = (r_ptr)->is_grammar; return (r_ptr)->target; } while (0)
        for (int i = 0; i < nc; i++) for (int p = 0; p < cands[i]->n_subp; p++) {
            if (strstr(ul, cands[i]->subp[p])) D_RET(cands[i]);
        }
        for (int i = 0; i < nc; i++) if (str_in_arr(ns, cands[i]->next_sem, cands[i]->n_ns) || str_in_arr(ps, cands[i]->prev_sem, cands[i]->n_ps)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if (str_in_arr(nw, cands[i]->next_w, cands[i]->n_nw) || str_in_arr(pw, cands[i]->prev_w, cands[i]->n_pw) ||
                                         str_in_arr(pw, cands[i]->adj_w, cands[i]->n_aw) || str_in_arr(nw, cands[i]->adj_w, cands[i]->n_aw)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if ((cands[i]->sent_init && idx == 0) || (cands[i]->sent_final && idx == nt - 1)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if ((cands[i]->prev_nnp && pnnp) || (cands[i]->next_nnp && nnnp)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if (str_in_arr(rtoks[idx], cands[i]->case_nm, cands[i]->n_cn)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if (str_in_arr(pc_cur, cands[i]->pos_cat, cands[i]->n_pc)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) if (str_in_arr(fp_cur, cands[i]->pos_tag, cands[i]->n_pt)) D_RET(cands[i]);
        for (int i = 0; i < nc; i++) {
            for (int r = 0; r < cands[i]->n_rn; r++) if (disambig_match_re(cands[i]->re_nm[r], ul, key)) D_RET(cands[i]);
            for (int r = 0; r < cands[i]->n_rs; r++) if (disambig_match_re(cands[i]->re_sm[r], ur, rtoks[idx])) D_RET(cands[i]);
        }
        for (int i = 0; i < nc; i++) if (cands[i]->is_nnp && (!strcmp(fp_cur, "NNP") || !strcmp(fp_cur, "NNPS"))) D_RET(cands[i]);
        free(ul); free(ur);
        #undef D_RET
    }
    const char *ml = hcm_resolve(hcm, idx, rtoks, ltoks, fpos, nt);
    if (ml) { *is_gram_out = 0; return ml; }
    for (int i = 0; i < nc; i++) if (cands[i]->is_def) { *is_gram_out = cands[i]->is_grammar; return cands[i]->target; }
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* Stage D: Punctuation Normalization, RegexpRewriter, Roman, Verbalizer     */
/* ------------------------------------------------------------------------- */
typedef struct { char *k, *v; } StrKV;
typedef struct {
    StrKV *punct; int n_punct;
    struct { regex_t rx; int ok, g_mid, g_right; char *repl; char *mref[2]; int nm; } *rules;
    int n_rules;
    struct { char *name; StrKV *pairs; int np; } maps[8];
    int n_maps;
} Rewriter;

static void rewriter_add_pb(Rewriter *rw, BlobView rw_bv);
static void rewriter_init(Rewriter *rw, BlobView punct_bv, BlobView rw_bv) {
    memset(rw, 0, sizeof(*rw));
    if (punct_bv.data) {
        PbIter it = {punct_bv.data, punct_bv.size, 0}; PbField f;
        while (pb_next(&it, &f)) if (f.fn == 1 && f.wt == 2) {
            PbIter sit = {f.bytes, f.blen, 0}; PbField sf;
            const uint8_t *kb = NULL, *vb = NULL; size_t kl = 0, vl = 0;
            while (pb_next(&sit, &sf)) {
                if (sf.fn == 1 && sf.wt == 2) { kb = sf.bytes; kl = sf.blen; }
                else if (sf.fn == 2 && sf.wt == 2) { vb = sf.bytes; vl = sf.blen; }
            }
            if (kb) {
                rw->punct = xrealloc(rw->punct, (size_t)(rw->n_punct + 1) * sizeof(StrKV));
                rw->punct[rw->n_punct].k = xstrdup_n((const char *)kb, kl);
                rw->punct[rw->n_punct].v = vb ? xstrdup_n((const char *)vb, vl) : xstrdup_n("", 0);
                rw->n_punct++;
            }
        }
    }
    rewriter_add_pb(rw, rw_bv);
}
static void rewriter_add_pb(Rewriter *rw, BlobView rw_bv) {
    if (!rw_bv.data) return;
    PbIter it = {rw_bv.data, rw_bv.size, 0}; PbField f;
    while (pb_next(&it, &f)) {
        if (f.fn == 2 && f.wt == 2 && rw->n_maps < 8) {
            PbIter sit = {f.bytes, f.blen, 0}; PbField sf;
            int mi = rw->n_maps++;
            while (pb_next(&sit, &sf)) {
                if (sf.fn == 1 && sf.wt == 2) rw->maps[mi].name = xstrdup_n((const char *)sf.bytes, sf.blen);
                else if (sf.fn == 2 && sf.wt == 2) {
                    PbIter pit = {sf.bytes, sf.blen, 0}; PbField pf;
                    const uint8_t *kb = NULL, *vb = NULL; size_t kl = 0, vl = 0;
                    while (pb_next(&pit, &pf)) {
                        if (pf.fn == 1 && pf.wt == 2) { kb = pf.bytes; kl = pf.blen; }
                        else if (pf.fn == 2 && pf.wt == 2) { vb = pf.bytes; vl = pf.blen; }
                    }
                    if (kb && vb) {
                        rw->maps[mi].pairs = xrealloc(rw->maps[mi].pairs, (size_t)(rw->maps[mi].np + 1) * sizeof(StrKV));
                        rw->maps[mi].pairs[rw->maps[mi].np].k = xstrdup_n((const char *)kb, kl);
                        rw->maps[mi].pairs[rw->maps[mi].np].v = xstrdup_n((const char *)vb, vl);
                        rw->maps[mi].np++;
                    }
                }
            }
        } else if (f.fn == 4 && f.wt == 2) {
            PbIter git = {f.bytes, f.blen, 0}; PbField gf;
            while (pb_next(&git, &gf)) if (gf.fn == 2 && gf.wt == 2) {
                PbIter rit = {gf.bytes, gf.blen, 0}; PbField rf;
                char *lp = xstrdup_n("", 0), *mp = xstrdup_n("", 0), *rp = xstrdup_n("", 0), *rep = NULL;
                char *mrefs[2] = {NULL, NULL}; int nm = 0, has_rep = 0;
                while (pb_next(&rit, &rf)) {
                    if (rf.fn == 1 && rf.wt == 2) { free(lp); lp = xstrdup_n((const char *)rf.bytes, rf.blen); }
                    else if (rf.fn == 2 && rf.wt == 2) { free(mp); mp = xstrdup_n((const char *)rf.bytes, rf.blen); }
                    else if (rf.fn == 3 && rf.wt == 2) { free(rp); rp = xstrdup_n((const char *)rf.bytes, rf.blen); }
                    else if (rf.fn == 4 && rf.wt == 2) { free(rep); rep = xstrdup_n((const char *)rf.bytes, rf.blen); has_rep = 1; }
                    else if (rf.fn == 6 && rf.wt == 2) {
                        PbIter mit = {rf.bytes, rf.blen, 0}; PbField mf;
                        while (pb_next(&mit, &mf)) if (mf.wt == 2 && nm < 2) mrefs[nm++] = xstrdup_n((const char *)mf.bytes, mf.blen);
                    }
                }
                int ic1 = 0, ic2 = 0, ic3 = 0, gl = 0, gm = 0, gr = 0;
                char *el = re2_to_ere(lp, &ic1, NULL, &gl), *em = re2_to_ere(mp, &ic2, NULL, &gm), *er = re2_to_ere(rp, &ic3, NULL, &gr);
                size_t tot = strlen(el) + strlen(em) + strlen(er) + 16;
                char *full = xmalloc(tot);
                snprintf(full, tot, "(%s)(%s)(%s)", el, em, er);
                rw->rules = xrealloc(rw->rules, (size_t)(rw->n_rules + 1) * sizeof(*rw->rules));
                int ri = rw->n_rules++;
                memset(&rw->rules[ri], 0, sizeof(rw->rules[ri]));
                rw->rules[ri].g_mid = 2 + gl;
                rw->rules[ri].g_right = 3 + gl + gm;
                rw->rules[ri].repl = has_rep ? rep : NULL;
                rw->rules[ri].mref[0] = mrefs[0]; rw->rules[ri].mref[1] = mrefs[1]; rw->rules[ri].nm = nm;
                rw->rules[ri].ok = (regcomp(&rw->rules[ri].rx, full, REG_EXTENDED | ((ic1||ic2||ic3) ? REG_ICASE : 0)) == 0);
                free(lp); free(mp); free(rp); free(el); free(em); free(er); free(full);
                if (!has_rep) free(rep);
            }
        }
    }
}

static char *rewriter_apply(const Rewriter *rw, const char *in) {
    char *cur = xstrdup_n(in, strlen(in));
    for (int i = 0; i < rw->n_punct; i++) {
        size_t kl = strlen(rw->punct[i].k), vl = strlen(rw->punct[i].v);
        if (!kl) continue;
        char *hit;
        while ((hit = strstr(cur, rw->punct[i].k)) != NULL) {
            size_t cl = strlen(cur), pre = (size_t)(hit - cur);
            char *nxt = xmalloc(cl - kl + vl + 1);
            memcpy(nxt, cur, pre); memcpy(nxt + pre, rw->punct[i].v, vl);
            strcpy(nxt + pre + vl, hit + kl);
            free(cur); cur = nxt;
        }
    }
    for (int i = 0; i < rw->n_rules; i++) {
        if (!rw->rules[i].ok) continue;
        regmatch_t pm[32];
        size_t off = 0;
        while (regexec(&rw->rules[i].rx, cur + off, 32, pm, 0) == 0) {
            int gm = rw->rules[i].g_mid;
            if (gm >= 32 || pm[gm].rm_so < 0 || pm[0].rm_eo == pm[0].rm_so) break;
            size_t ms = off + (size_t)pm[gm].rm_so, me = off + (size_t)pm[gm].rm_eo;
            const char *rep = rw->rules[i].repl;
            char tmp_rep[128];
            if (!rep) {
                size_t ml = me - ms;
                if (ml >= sizeof(tmp_rep)) ml = sizeof(tmp_rep) - 1;
                memcpy(tmp_rep, cur + ms, ml); tmp_rep[ml] = '\0';
                for (int r = 0; r < rw->rules[i].nm; r++) {
                    if (strcmp(rw->rules[i].mref[r], "drop_periods") == 0) {
                        char *d = tmp_rep;
                        for (char *s = tmp_rep; *s; s++) if (*s != '.') *d++ = *s;
                        *d = '\0';
                    } else {
                        for (int mi = 0; mi < rw->n_maps; mi++) {
                            if (rw->maps[mi].name && strcmp(rw->maps[mi].name, rw->rules[i].mref[r]) == 0) {
                                for (int pi = 0; pi < rw->maps[mi].np; pi++) {
                                    if (strcmp(tmp_rep, rw->maps[mi].pairs[pi].k) == 0) {
                                        snprintf(tmp_rep, sizeof(tmp_rep), "%s", rw->maps[mi].pairs[pi].v); break;
                                    }
                                }
                            }
                        }
                    }
                }
                rep = tmp_rep;
            }
            size_t rl = strlen(rep), cl = strlen(cur);
            char *nxt = xmalloc(cl - (me - ms) + rl + 1);
            memcpy(nxt, cur, ms); memcpy(nxt + ms, rep, rl); strcpy(nxt + ms + rl, cur + me);
            free(cur); cur = nxt;
            off = ms + rl;
        }
    }
    return cur;
}

typedef struct {
    FarArchive far;
    const SplitFst *roman_fst;
    StrKV *prev_ctx, *next_ctx;
    int n_pc, n_nc;
} RomanCtx;

static void roman_init(RomanCtx *rc, BlobView far_bv, BlobView ctx_bv) {
    memset(rc, 0, sizeof(*rc));
    far_load(&rc->far, far_bv);
    rc->roman_fst = far_get(&rc->far, "ROMAN_NUMERAL");
    if (!ctx_bv.data) return;
    PbIter it = {ctx_bv.data, ctx_bv.size, 0}; PbField f;
    while (pb_next(&it, &f)) if (f.fn == 1 && f.wt == 2) {
        PbIter sit = {f.bytes, f.blen, 0}; PbField sf;
        char *ws[64]; int nw = 0, rt = 1, ph = 0;
        while (pb_next(&sit, &sf)) {
            if ((sf.fn == 1 || sf.fn == 9) && sf.wt == 2 && nw < 64) ws[nw++] = xstrdup_lower_n((const char *)sf.bytes, sf.blen);
            else if (sf.fn == 2 && sf.wt == 0) rt = (int)sf.var;
            else if (sf.fn == 5 && sf.wt == 0) ph = (int)sf.var;
        }
        for (int i = 0; i < nw; i++) {
            if (ph == 2) {
                rc->next_ctx = xrealloc(rc->next_ctx, (size_t)(rc->n_nc + 1) * sizeof(StrKV));
                rc->next_ctx[rc->n_nc++] = (StrKV){ws[i], rt == 2 ? "2" : "1"};
            } else {
                rc->prev_ctx = xrealloc(rc->prev_ctx, (size_t)(rc->n_pc + 1) * sizeof(StrKV));
                rc->prev_ctx[rc->n_pc++] = (StrKV){ws[i], rt == 2 ? "2" : "1"};
            }
        }
    }
}

static int roman_classify(const RomanCtx *rc, const char *tok, const char *pt, const char *nt, int *is_ord_out) {
    size_t tl = strlen(tok);
    if (!tl || tl > 12 || !rc->roman_fst) return -1;
    for (size_t i = 0; i < tl; i++) if (!strchr("IVXLCDM", tok[i])) return -1;
    char *pl = xstrdup_lower_n(pt, strlen(pt)), *nl = xstrdup_lower_n(nt, strlen(nt));
    int rt = 0;
    for (int i = 0; i < rc->n_pc; i++) if (strcmp(pl, rc->prev_ctx[i].k) == 0) { rt = rc->prev_ctx[i].v[0] - '0'; break; }
    if (!rt) for (int i = 0; i < rc->n_nc; i++) if (strcmp(nl, rc->next_ctx[i].k) == 0) { rt = rc->next_ctx[i].v[0] - '0'; break; }
    int ok = 1;
    if (strcmp(tok, "I") == 0) {
        ok = (!strcmp(pl,"chapter")||!strcmp(pl,"part")||!strcmp(pl,"act")||!strcmp(pl,"scene")||!strcmp(pl,"book")||!strcmp(pl,"war")||!strcmp(pl,"king")||!strcmp(pl,"queen")||!strcmp(pl,"pope")||!strcmp(pl,"world"));
    } else if (tl == 1 && !rt) ok = 0;
    int val = -1; char out[32];
    if (ok && fst_compose_shortest(rc->roman_fst, (const uint8_t *)tok, (uint32_t)tl, out, sizeof(out))) {
        val = atoi(out);
        if (val <= 0 || val > 3999) val = -1;
    }
    *is_ord_out = (rt == 2 || !strcmp(pl,"king") || !strcmp(pl,"queen") || !strcmp(pl,"prince") || !strcmp(pl,"pope") || !strcmp(pl,"henry") || !strcmp(pl,"louis"));
    free(pl); free(nl);
    return val;
}

typedef struct { char **words; char *sem; char *punct; } NormTok;

static const char *ONES[20] = {"zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"};
static const char *TENS[10] = {"","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"};
static const char *ORD1[20] = {"zeroth","first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth","eleventh","twelfth","thirteenth","fourteenth","fifteenth","sixteenth","seventeenth","eighteenth","nineteenth"};
static const char *ORDT[10] = {"","","twentieth","thirtieth","fortieth","fiftieth","sixtieth","seventieth","eightieth","ninetieth"};
static const char *MONTHS[13] = {"","january","february","march","april","may","june","july","august","september","october","november","december"};
static const char *ONES_NL[20] = {"nul","een","twee","drie","vier","vijf","zes","zeven","acht","negen","tien","elf","twaalf","dertien","veertien","vijftien","zestien","zeventien","achttien","negentien"};
static const char *TENS_NL[10] = {"","","twintig","dertig","veertig","vijftig","zestig","zeventig","tachtig","negentig"};
static const char *MONTHS_NL[13] = {"","januari","februari","maart","april","mei","juni","juli","augustus","september","oktober","november","december"};

static void push_w(NormTok *nt, int *cap, int *nw, const char *w) {
    if (*nw == *cap) { *cap = *cap ? *cap * 2 : 8; nt->words = xrealloc(nt->words, (size_t)*cap * sizeof(char *)); }
    nt->words[(*nw)++] = xstrdup_n(w, strlen(w));
}
static void emit_int(long long n, NormTok *nt, int *cap, int *nw) {
    if (n < 0) { push_w(nt, cap, nw, "minus"); emit_int(-n, nt, cap, nw); return; }
    if (n < 20) { push_w(nt, cap, nw, ONES[n]); return; }
    if (n < 100) { push_w(nt, cap, nw, TENS[n / 10]); if (n % 10) push_w(nt, cap, nw, ONES[n % 10]); return; }
    if (n < 1000) { push_w(nt, cap, nw, ONES[n / 100]); push_w(nt, cap, nw, "hundred"); if (n % 100) emit_int(n % 100, nt, cap, nw); return; }
    static const long long sv[4] = {1000000000000LL, 1000000000LL, 1000000LL, 1000LL};
    static const char *sn[4] = {"trillion", "billion", "million", "thousand"};
    for (int i = 0; i < 4; i++) if (n >= sv[i]) { emit_int(n / sv[i], nt, cap, nw); push_w(nt, cap, nw, sn[i]); if (n % sv[i]) emit_int(n % sv[i], nt, cap, nw); return; }
}
static void emit_ord(long long n, NormTok *nt, int *cap, int *nw) {
    if (n < 20) { push_w(nt, cap, nw, ORD1[n]); return; }
    if (n < 100) { if (n % 10 == 0) push_w(nt, cap, nw, ORDT[n / 10]); else { push_w(nt, cap, nw, TENS[n / 10]); push_w(nt, cap, nw, ORD1[n % 10]); } return; }
    if (n < 1000) { push_w(nt, cap, nw, ONES[n / 100]); if (n % 100 == 0) push_w(nt, cap, nw, "hundredth"); else { push_w(nt, cap, nw, "hundred"); emit_ord(n % 100, nt, cap, nw); } return; }
    static const long long sv[4] = {1000000000000LL, 1000000000LL, 1000000LL, 1000LL};
    static const char *snt[4] = {"trillionth", "billionth", "millionth", "thousandth"};
    static const char *sn[4] = {"trillion", "billion", "million", "thousand"};
    for (int i = 0; i < 4; i++) if (n >= sv[i]) { emit_int(n / sv[i], nt, cap, nw); if (n % sv[i] == 0) push_w(nt, cap, nw, snt[i]); else { push_w(nt, cap, nw, sn[i]); emit_ord(n % sv[i], nt, cap, nw); } return; }
}
static void emit_year(int y, NormTok *nt, int *cap, int *nw) {
    if ((y >= 1100 && y <= 1999) || (y >= 2010 && y <= 2099)) {
        int hi = y / 100, lo = y % 100;
        emit_int(hi, nt, cap, nw);
        if (lo == 0) push_w(nt, cap, nw, "hundred");
        else if (lo < 10) { push_w(nt, cap, nw, "o_letter"); push_w(nt, cap, nw, ONES[lo]); }
        else emit_int(lo, nt, cap, nw);
    } else emit_int(y, nt, cap, nw);
}
static void emit_int_nl(long long n, NormTok *nt, int *cap, int *nw) {
    if (n < 0) { push_w(nt, cap, nw, "min"); emit_int_nl(-n, nt, cap, nw); return; }
    if (n == 1) { push_w(nt, cap, nw, "een_number"); return; }
    if (n < 20) { push_w(nt, cap, nw, ONES_NL[n]); return; }
    if (n < 100) {
        long long q = n / 10, r = n % 10;
        if (r == 0) push_w(nt, cap, nw, TENS_NL[q]);
        else {
            char b[64];
            snprintf(b, sizeof(b), "%s%s%s", ONES_NL[r], (r == 2 || r == 3) ? "\xc3\xabn" : "en", TENS_NL[q]);
            push_w(nt, cap, nw, b);
        }
        return;
    }
    if (n < 1000) {
        if (n / 100 == 1) push_w(nt, cap, nw, "honderd");
        else { push_w(nt, cap, nw, ONES_NL[n / 100]); push_w(nt, cap, nw, "honderd"); }
        if (n % 100) emit_int_nl(n % 100, nt, cap, nw);
        return;
    }
    static const long long sv[4] = {1000000000000LL, 1000000000LL, 1000000LL, 1000LL};
    static const char *sn[4] = {"biljoen", "miljard", "miljoen", "duizend"};
    for (int i = 0; i < 4; i++) if (n >= sv[i]) {
        if (!(sv[i] == 1000 && n / sv[i] == 1)) emit_int_nl(n / sv[i], nt, cap, nw);
        push_w(nt, cap, nw, sn[i]);
        if (n % sv[i]) emit_int_nl(n % sv[i], nt, cap, nw);
        return;
    }
}
static void emit_ord_nl(long long n, NormTok *nt, int *cap, int *nw) {
    if (n == 0) { push_w(nt, cap, nw, "nulde"); return; }
    if (n == 1) { push_w(nt, cap, nw, "eerste"); return; }
    if (n == 2) { push_w(nt, cap, nw, "tweede"); return; }
    if (n == 3) { push_w(nt, cap, nw, "derde"); return; }
    if (n == 8) { push_w(nt, cap, nw, "achtste"); return; }
    int prev = *nw; emit_int_nl(n, nt, cap, nw);
    if (*nw > prev) {
        char *w = nt->words[*nw - 1];
        const char *base = strcmp(w, "een_number") == 0 ? "een" : w;
        char b[96]; snprintf(b, sizeof(b), "%s%s", base, (n % 100) < 20 ? "de" : "ste");
        free(w); nt->words[*nw - 1] = xstrdup_n(b, strlen(b));
    }
}
static void emit_year_nl(int y, NormTok *nt, int *cap, int *nw) {
    if (y >= 1100 && y <= 1999) {
        emit_int_nl(y / 100, nt, cap, nw); push_w(nt, cap, nw, "honderd");
        if (y % 100) emit_int_nl(y % 100, nt, cap, nw);
    } else emit_int_nl(y, nt, cap, nw);
}
static void emit_digits(const char *s, int zero_oh, NormTok *nt, int *cap, int *nw) {
    for (; *s; s++) {
        if (*s == '0') push_w(nt, cap, nw, zero_oh ? "o_letter" : "zero");
        else if (*s >= '1' && *s <= '9') push_w(nt, cap, nw, ONES[*s - '0']);
        else if (isalpha((unsigned char)*s)) { char b[16]; snprintf(b, sizeof(b), "%c_letter", tolower((unsigned char)*s)); push_w(nt, cap, nw, b); }
    }
}
static int match_unit(const char *s, int is_nl, const char **sg, const char **pl, size_t *ulen) {
    static const struct { const char *u, *sg, *pl, *nsg, *npl; } UT[] = {
        {"km/h","kilometer per hour","kilometers per hour","kilometer per uur","kilometer per uur"},
        {"km/u","kilometer per hour","kilometers per hour","kilometer per uur","kilometer per uur"},
        {"khz","kilohertz","kilohertz","kilohertz","kilohertz"},{"mhz","megahertz","megahertz","megahertz","megahertz"},
        {"ghz","gigahertz","gigahertz","gigahertz","gigahertz"},{"hz","hertz","hertz","hertz","hertz"},
        {"kg","kilogram","kilograms","kilogram","kilogram"},{"mg","milligram","milligrams","milligram","milligram"},
        {"km","kilometer","kilometers","kilometer","kilometer"},{"cm","centimeter","centimeters","centimeter","centimeter"},
        {"mm","millimeter","millimeters","millimeter","millimeter"},{"mi","mile","miles","mijl","mijl"},
        {"yd","yard","yards","yard","yard"},{"ft","foot","feet","voet","voet"},{"in","inch","inches","inch","inch"},
        {"lbs","pound","pounds","pond","pond"},{"lb","pound","pounds","pond","pond"},
        {"oz","ounce","ounces","ons","ons"},{"ml","milliliter","milliliters","milliliter","milliliter"},
        {"mph","mile per hour","miles per hour","mijl per uur","mijl per uur"},
        {"kb","kilobyte","kilobytes","kilobyte","kilobyte"},{"mb","megabyte","megabytes","megabyte","megabyte"},
        {"gb","gigabyte","gigabytes","gigabyte","gigabyte"},{"tb","terabyte","terabytes","terabyte","terabyte"},
        {"ms","millisecond","milliseconds","milliseconde","milliseconden"},
        {"sec","second","seconds","seconde","seconden"},{"min","minute","minutes","minuut","minuten"},
        {"hrs","hour","hours","uur","uur"},{"hr","hour","hours","uur","uur"},{"uur","hour","hours","uur","uur"},
        {"\xc2\xb0""f","degree fahrenheit","degrees fahrenheit","graad fahrenheit","graden fahrenheit"},
        {"\xc2\xb0""c","degree celsius","degrees celsius","graad celsius","graden celsius"},
        {"\xc2\xb0","degree","degrees","graad","graden"},{"%","percent","percent","procent","procent"},
        {"g","gram","grams","gram","gram"},{"m","meter","meters","meter","meter"},
        {"l","liter","liters","liter","liter"},{"s","second","seconds","seconde","seconden"}
    };
    for (size_t i = 0; i < sizeof(UT)/sizeof(UT[0]); i++) {
        size_t l = strlen(UT[i].u);
        int match = 1;
        for (size_t k = 0; k < l; k++) if (tolower((unsigned char)s[k]) != (unsigned char)UT[i].u[k]) { match = 0; break; }
        if (match && !isalpha((unsigned char)s[l])) { *sg = is_nl ? UT[i].nsg : UT[i].sg; *pl = is_nl ? UT[i].npl : UT[i].pl; *ulen = l; return 1; }
    }
    return 0;
}

static long long parse_num_commas(const char *s, size_t n) {
    long long v = 0; int neg = (n && s[0] == '-');
    for (size_t i = neg ? 1 : 0; i < n; i++) if (isdigit((unsigned char)s[i])) v = v * 10 + (s[i] - '0');
    return neg ? -v : v;
}

static inline int utf8_latin2_alpha(const char *p) {
    unsigned char b0 = (unsigned char)p[0], b1 = (unsigned char)p[1];
    return (b0 >= 0xC3 && b0 <= 0xCB && b1 >= 0x80);
}
static int semiotic_normalize(const Rewriter *rw, const RomanCtx *rc, const char *lang, const char *text, NormTok **out_toks) {
    int is_nl = (strncmp(lang, "nl", 2) == 0);
    char *rw_txt = rewriter_apply(rw, text);
    int cap = 64, nt = 0;
    NormTok *arr = xcalloc((size_t)cap, sizeof(NormTok));
    const char *p = rw_txt;
    #define ADD_NT(w_fn, sem_s) do { \
        NormTok _nt = {NULL, xstrdup_n(sem_s, strlen(sem_s)), NULL}; int _c = 0, _n = 0; \
        w_fn; \
        for (int _k = 0; _k < _n; _k++) { \
            if (nt == cap) { cap *= 2; arr = xrealloc(arr, (size_t)cap * sizeof(NormTok)); } \
            arr[nt].words = xmalloc(sizeof(char *)); arr[nt].words[0] = _nt.words[_k]; \
            arr[nt].sem = xstrdup_n(_nt.sem, strlen(_nt.sem)); arr[nt].punct = NULL; nt++; \
        } \
        free(_nt.words); free(_nt.sem); \
    } while (0)

    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        /* Money */
        if (*p == '$' || strncmp(p, "US$", 3) == 0 || strncmp(p, "\xe2\x82\xac", 3) == 0 || strncmp(p, "\xc2\xa3", 2) == 0 || strncmp(p, "\xc2\xa5", 2) == 0) {
            const char *sgu = "dollar", *plu = is_nl ? "dollar" : "dollars", *sgc = "cent", *plc = is_nl ? "cent" : "cents";
            if (strncmp(p, "\xe2\x82\xac", 3) == 0) { sgu="euro"; plu=is_nl?"euro":"euros"; p += 3; }
            else if (strncmp(p, "\xc2\xa3", 2) == 0) { sgu=is_nl?"pond":"pound"; plu=is_nl?"pond":"pounds"; sgc="penny"; plc="pence"; p += 2; }
            else if (strncmp(p, "\xc2\xa5", 2) == 0) { sgu="yen"; plu="yen"; p += 2; }
            else if (strncmp(p, "US$", 3) == 0) p += 3;
            else p += 1;
            while (*p == ' ') p++;
            if (isdigit((unsigned char)*p)) {
                const char *ip = p;
                while (isdigit((unsigned char)*p) || (((*p == ',' && !is_nl) || (*p == '.' && is_nl)) && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]))) p++;
                long long dv = parse_num_commas(ip, (size_t)(p - ip));
                long long cv = -1;
                if ((*p == '.' || (is_nl && *p == ',')) && isdigit((unsigned char)p[1])) {
                    p++; int d0 = p[0] - '0', d1 = isdigit((unsigned char)p[1]) ? (p[1] - '0') : 0;
                    cv = d0 * 10 + d1;
                    while (isdigit((unsigned char)*p)) p++;
                }
                NormTok _nt = {NULL, xstrdup_n("money", 5), NULL}; int _c = 0, _n = 0;
                if (is_nl) {
                    if (dv > 0 || cv <= 0) { emit_int_nl(dv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, dv == 1 ? sgu : plu); }
                    if (cv > 0) { if (dv > 0) push_w(&_nt, &_c, &_n, "en"); emit_int_nl(cv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, cv == 1 ? sgc : plc); }
                } else {
                    if (dv > 0 || cv <= 0) { emit_int(dv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, dv == 1 ? sgu : plu); }
                    if (cv > 0) { if (dv > 0) push_w(&_nt, &_c, &_n, "and"); emit_int(cv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, cv == 1 ? sgc : plc); }
                }
                for (int k = 0; k < _n; k++) {
                    if (nt == cap) { cap *= 2; arr = xrealloc(arr, (size_t)cap * sizeof(NormTok)); }
                    arr[nt].words = xmalloc(sizeof(char *)); arr[nt].words[0] = _nt.words[k];
                    arr[nt].sem = xstrdup_n("money", 5); arr[nt].punct = NULL; nt++;
                }
                free(_nt.words); free(_nt.sem); continue;
            }
        }
        /* Date YYYY-MM-DD, DD-MM-YYYY, or MM/DD/YYYY */
        int mo, dy, yr, consumed = 0;
        if (sscanf(p, "%4d-%2d-%2d%n", &yr, &mo, &dy, &consumed) == 3 && consumed >= 8 && yr > 999 && !isdigit((unsigned char)p[consumed])) {
            p += consumed;
            ADD_NT({
                if (is_nl) { emit_int_nl(dy, &_nt, &_c, &_n); if (mo>=1&&mo<=12) push_w(&_nt, &_c, &_n, MONTHS_NL[mo]); emit_year_nl(yr, &_nt, &_c, &_n); }
                else { if (mo >= 1 && mo <= 12) push_w(&_nt, &_c, &_n, MONTHS[mo]); emit_ord(dy, &_nt, &_c, &_n); emit_year(yr, &_nt, &_c, &_n); }
            }, "date");
            continue;
        }
        if (sscanf(p, "%2d-%2d-%4d%n", &dy, &mo, &yr, &consumed) == 3 && consumed >= 8 && yr > 999 && !isdigit((unsigned char)p[consumed])) {
            p += consumed;
            ADD_NT({
                if (is_nl) { emit_int_nl(dy, &_nt, &_c, &_n); if (mo>=1&&mo<=12) push_w(&_nt, &_c, &_n, MONTHS_NL[mo]); emit_year_nl(yr, &_nt, &_c, &_n); }
                else { if (mo >= 1 && mo <= 12) push_w(&_nt, &_c, &_n, MONTHS[mo]); emit_ord(dy, &_nt, &_c, &_n); emit_year(yr, &_nt, &_c, &_n); }
            }, "date");
            continue;
        }
        if (sscanf(p, "%2d/%2d/%4d%n", &mo, &dy, &yr, &consumed) == 3 && consumed >= 6 && p[consumed - 1] != '/' && !isdigit((unsigned char)p[consumed])) {
            p += consumed;
            if (is_nl) { int tmp = mo; mo = dy; dy = tmp; }
            if (yr < 100) yr += (yr < 50 ? 2000 : 1900);
            ADD_NT({
                if (is_nl) { emit_int_nl(dy, &_nt, &_c, &_n); if (mo>=1&&mo<=12) push_w(&_nt, &_c, &_n, MONTHS_NL[mo]); emit_year_nl(yr, &_nt, &_c, &_n); }
                else { if (mo >= 1 && mo <= 12) push_w(&_nt, &_c, &_n, MONTHS[mo]); emit_ord(dy, &_nt, &_c, &_n); emit_year(yr, &_nt, &_c, &_n); }
            }, "date");
            continue;
        }
        /* Time HH:MM [am|pm] */
        int hr, mn;
        if (sscanf(p, "%2d:%2d%n", &hr, &mn, &consumed) == 2 && p[consumed] != ':' && !isdigit((unsigned char)p[consumed])) {
            p += consumed; const char *q = p; while (*q == ' ') q++;
            int per = 0;
            if ((q[0]=='a'||q[0]=='A') && (q[1]=='m'||q[1]=='M') && !isalpha((unsigned char)q[2])) { per = 1; p = q + 2; }
            else if ((q[0]=='p'||q[0]=='P') && (q[1]=='m'||q[1]=='M') && !isalpha((unsigned char)q[2])) { per = 2; p = q + 2; }
            else if (strncasecmp(q, "a.m.", 4) == 0) { per = 1; p = q + 4; }
            else if (strncasecmp(q, "p.m.", 4) == 0) { per = 2; p = q + 4; }
            ADD_NT({
                if (is_nl) {
                    emit_int_nl(hr, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, "uur");
                    if (mn > 0) { if (mn < 10) { push_w(&_nt, &_c, &_n, "nul"); push_w(&_nt, &_c, &_n, ONES_NL[mn]); } else emit_int_nl(mn, &_nt, &_c, &_n); }
                } else {
                    emit_int(hr, &_nt, &_c, &_n);
                    if (mn == 0) { if (!per) push_w(&_nt, &_c, &_n, "o'clock"); }
                    else if (mn < 10) { push_w(&_nt, &_c, &_n, "o_letter"); push_w(&_nt, &_c, &_n, ONES[mn]); }
                    else emit_int(mn, &_nt, &_c, &_n);
                    if (per == 1) { push_w(&_nt, &_c, &_n, "a_letter"); push_w(&_nt, &_c, &_n, "m_letter"); }
                    else if (per == 2) { push_w(&_nt, &_c, &_n, "p_letter"); push_w(&_nt, &_c, &_n, "m_letter"); }
                }
            }, "time");
            continue;
        }
        /* Numbers, Fractions, Decimals, Ordinals, Measures */
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)p[1]))) {
            long long wv = 0, num = 0, den = 0; int has_w = 0, is_frac = 0, is_dec = 0, is_ord = 0;
            const char *ns = p;
            if (sscanf(p, "%lld %lld/%lld%n", &wv, &num, &den, &consumed) == 3 && den > 0 && !isdigit((unsigned char)p[consumed])) {
                is_frac = 1; has_w = 1; p += consumed;
            } else if (sscanf(p, "%lld/%lld%n", &num, &den, &consumed) == 2 && den > 0 && !isdigit((unsigned char)p[consumed])) {
                is_frac = 1; p += consumed;
            } else {
                const char *d0 = p; if (*p == '-') p++;
                while (isdigit((unsigned char)*p) || (!is_nl && *p == ',' && isdigit((unsigned char)p[1]))) p++;
                if ((*p == '.' || (is_nl && *p == ',')) && isdigit((unsigned char)p[1])) {
                    is_dec = 1; p++; while (isdigit((unsigned char)*p)) p++;
                } else if (!is_nl && ((p[0]=='s'&&p[1]=='t')||(p[0]=='n'&&p[1]=='d')||(p[0]=='r'&&p[1]=='d')||(p[0]=='t'&&p[1]=='h')) && !isalpha((unsigned char)p[2])) {
                    is_ord = 1; p += 2;
                } else if (is_nl) {
                    if (p[0]=='s'&&p[1]=='t'&&p[2]=='e'&&!isalpha((unsigned char)p[3])) { is_ord = 1; p += 3; }
                    else if (p[0]=='d'&&p[1]=='e'&&!isalpha((unsigned char)p[2])) { is_ord = 1; p += 2; }
                    else if (p[0]=='e'&&!isalpha((unsigned char)p[1])) { is_ord = 1; p += 1; }
                }
                wv = parse_num_commas(d0, (size_t)(p - d0));
            }
            const char *uq = p; while (*uq == ' ') uq++;
            const char *usg = NULL, *upl = NULL; size_t ulen = 0;
            if (match_unit(uq, is_nl, &usg, &upl, &ulen)) {
                p = uq + ulen;
                ADD_NT({
                    if (is_frac) {
                        if (is_nl) {
                            if (has_w) { emit_int_nl(wv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, "en"); }
                            emit_int_nl(num, &_nt, &_c, &_n);
                            if (den == 2) push_w(&_nt, &_c, &_n, num == 1 ? "half" : "halve");
                            else if (den == 4) push_w(&_nt, &_c, &_n, "kwart");
                            else emit_ord_nl(den, &_nt, &_c, &_n);
                            push_w(&_nt, &_c, &_n, "van"); push_w(&_nt, &_c, &_n, "een"); push_w(&_nt, &_c, &_n, usg);
                        } else {
                            if (has_w) { emit_int(wv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, "and"); }
                            emit_int(num, &_nt, &_c, &_n);
                            if (den == 2) push_w(&_nt, &_c, &_n, num == 1 ? "half" : "halves");
                            else if (den == 4) push_w(&_nt, &_c, &_n, num == 1 ? "quarter" : "quarters");
                            else emit_ord(den, &_nt, &_c, &_n);
                            push_w(&_nt, &_c, &_n, "of"); push_w(&_nt, &_c, &_n, "a_determiner"); push_w(&_nt, &_c, &_n, usg);
                        }
                    } else {
                        if (is_dec) {
                            const char *dot = strpbrk(ns, ".,");
                            if (is_nl) {
                                emit_int_nl(parse_num_commas(ns, (size_t)(dot - ns)), &_nt, &_c, &_n);
                                push_w(&_nt, &_c, &_n, "komma");
                            } else {
                                emit_int(parse_num_commas(ns, (size_t)(dot - ns)), &_nt, &_c, &_n);
                                push_w(&_nt, &_c, &_n, "point");
                            }
                            char fp[64]; size_t fl = (size_t)(uq - dot - 1); while (fl && dot[1 + fl - 1] == ' ') fl--;
                            if (fl > 63) fl = 63; memcpy(fp, dot + 1, fl); fp[fl] = '\0';
                            if (is_nl && fl == 2 && fp[0] != '0') emit_int_nl(atoi(fp), &_nt, &_c, &_n);
                            else if (is_nl) for (size_t k=0;k<fl;k++) { if (isdigit((unsigned char)fp[k])) push_w(&_nt, &_c, &_n, ONES_NL[fp[k]-'0']); }
                            else emit_digits(fp, 1, &_nt, &_c, &_n);
                        } else {
                            if (is_nl) emit_int_nl(wv, &_nt, &_c, &_n); else emit_int(wv, &_nt, &_c, &_n);
                        }
                        const char *u_str = (!is_dec && wv == 1) ? usg : upl;
                        char ubuf[64]; snprintf(ubuf, sizeof(ubuf), "%s", u_str);
                        for (char *tok = strtok(ubuf, " "); tok; tok = strtok(NULL, " ")) push_w(&_nt, &_c, &_n, tok);
                    }
                }, "measure");
                continue;
            }
            if (is_frac) {
                ADD_NT({
                    if (is_nl) {
                        if (has_w) { emit_int_nl(wv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, "en"); }
                        emit_int_nl(num, &_nt, &_c, &_n);
                        if (den == 2) push_w(&_nt, &_c, &_n, num == 1 ? "half" : "halve");
                        else if (den == 4) push_w(&_nt, &_c, &_n, "kwart");
                        else emit_ord_nl(den, &_nt, &_c, &_n);
                    } else {
                        if (has_w) { emit_int(wv, &_nt, &_c, &_n); push_w(&_nt, &_c, &_n, "and"); }
                        emit_int(num, &_nt, &_c, &_n);
                        if (den == 2) push_w(&_nt, &_c, &_n, num == 1 ? "half" : "halves");
                        else if (den == 4) push_w(&_nt, &_c, &_n, num == 1 ? "quarter" : "quarters");
                        else emit_ord(den, &_nt, &_c, &_n);
                    }
                }, "fraction");
                continue;
            }
            if (is_dec) {
                ADD_NT({
                    const char *dot = strpbrk(ns, ".,");
                    if (is_nl) {
                        emit_int_nl(parse_num_commas(ns, (size_t)(dot - ns)), &_nt, &_c, &_n);
                        push_w(&_nt, &_c, &_n, "komma");
                    } else {
                        emit_int(parse_num_commas(ns, (size_t)(dot - ns)), &_nt, &_c, &_n);
                        push_w(&_nt, &_c, &_n, "point");
                    }
                    char fp[64]; size_t fl = (size_t)(p - dot - 1); if (fl > 63) fl = 63;
                    memcpy(fp, dot + 1, fl); fp[fl] = '\0';
                    if (is_nl && fl == 2 && fp[0] != '0') emit_int_nl(atoi(fp), &_nt, &_c, &_n);
                    else if (is_nl) for (size_t k=0;k<fl;k++) { if (isdigit((unsigned char)fp[k])) push_w(&_nt, &_c, &_n, ONES_NL[fp[k]-'0']); }
                    else emit_digits(fp, 1, &_nt, &_c, &_n);
                }, "decimal");
                continue;
            }
            if (is_ord) { ADD_NT({ if (is_nl) emit_ord_nl(wv, &_nt, &_c, &_n); else emit_ord(wv, &_nt, &_c, &_n); }, "ordinal"); continue; }
            ADD_NT({ if (is_nl) emit_int_nl(wv, &_nt, &_c, &_n); else emit_int(wv, &_nt, &_c, &_n); }, "cardinal");
            continue;
        }
        /* Words & Abbreviations & Roman Numerals (with UTF-8 Latin letters + Dutch leading ') */
        if (isalpha((unsigned char)*p) || utf8_latin2_alpha(p) || (is_nl && *p == '\'' && (isalpha((unsigned char)p[1]) || utf8_latin2_alpha(p + 1)))) {
            const char *s = p;
            if (*p == '\'') p++;
            while (*p) {
                if (isalnum((unsigned char)*p)) p++;
                else if (utf8_latin2_alpha(p)) p += 2;
                else if ((*p == '-' || *p == '\'') && (isalnum((unsigned char)p[1]) || utf8_latin2_alpha(p + 1))) p++;
                else break;
            }
            if (*p == '.' && (size_t)(p - s) <= 6) {
                char ab[16]; size_t al = (size_t)(p - s) + 1;
                for (size_t i = 0; i < al - 1; i++) ab[i] = (char)tolower((unsigned char)s[i]);
                ab[al - 1] = '.'; ab[al] = '\0';
                static const struct { const char *k, *v, *nv; } AB[] = {
                    {"dr.","doctor","dokter"},{"mr.","mister","meester"},{"mrs.","missus","mevrouw"},
                    {"ms.","miz","mevrouw"},{"prof.","professor","professor"},{"sr.","senior","senior"},
                    {"jr.","junior","junior"},{"ave.","avenue","avenue"},{"blvd.","boulevard","boulevard"},
                    {"rd.","road","road"},{"vs.","versus","versus"},{"st.","saint","sint"},
                    {"nr.","number","nummer"},{"no.","number","nummer"},{"bv.","by","bijvoorbeeld"},
                    {"bijv.","by","bijvoorbeeld"},{"enz.","etc","enzovoort"},{"ca.","circa","circa"}
                };
                const char *hit = NULL;
                for (size_t i = 0; i < sizeof(AB)/sizeof(AB[0]); i++) if (strcmp(ab, AB[i].k) == 0) { hit = is_nl ? AB[i].nv : AB[i].v; break; }
                if (hit) {
                    p++;
                    ADD_NT({ push_w(&_nt, &_c, &_n, hit); }, "abbreviation");
                    continue;
                }
            }
            char *w = xstrdup_n(s, (size_t)(p - s));
            const char *prev_w = nt > 0 ? arr[nt - 1].words[0] : "";
            int is_ord = 0, rval = roman_classify(rc, w, prev_w, "", &is_ord);
            if (rval > 0) {
                ADD_NT({
                    if (is_nl) { if (is_ord) emit_ord_nl(rval, &_nt, &_c, &_n); else emit_int_nl(rval, &_nt, &_c, &_n); }
                    else { if (is_ord) emit_ord(rval, &_nt, &_c, &_n); else emit_int(rval, &_nt, &_c, &_n); }
                }, is_ord ? "ordinal" : "cardinal");
            } else {
                ADD_NT({ push_w(&_nt, &_c, &_n, w); }, "word");
            }
            free(w); continue;
        }
        /* Punctuation (including multi-byte UTF-8 ellipsis / em-dash) */
        char pc[8] = {0}; size_t pcl = 1;
        unsigned char p0 = (unsigned char)*p;
        if ((p0 & 0xE0) == 0xC0 && p[1]) pcl = 2;
        else if ((p0 & 0xF0) == 0xE0 && p[1] && p[2]) pcl = 3;
        else if ((p0 & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) pcl = 4;
        memcpy(pc, p, pcl); p += pcl;
        if (pc[0] == '&') { ADD_NT({ push_w(&_nt, &_c, &_n, is_nl ? "en" : "and"); }, "connector"); }
        else if (pc[0] == '=') { ADD_NT({ push_w(&_nt, &_c, &_n, is_nl ? "is" : "equals"); }, "connector"); }
        else if (pc[0] == '#') { ADD_NT({ push_w(&_nt, &_c, &_n, "#"); }, "symbol"); }
        else if (nt > 0 && !arr[nt - 1].punct) arr[nt - 1].punct = xstrdup_n(pc, pcl);
    }
    free(rw_txt);
    *out_toks = arr;
    return nt;
    #undef ADD_NT
}

/* ------------------------------------------------------------------------- */
/* SentenceBoundarySplitter (SBM0), AffixWordSplitter, G2P, Syllabifier      */
/* ------------------------------------------------------------------------- */
typedef struct { MaxEnt me; } SbmSplitter;

static void sbm_init(SbmSplitter *sb, BlobView bv) {
    memset(sb, 0, sizeof(*sb));
    if (bv.data) maxent_init(&sb->me, bv);
}

static const char *sbm_tok_type(const char *t) {
    if (!*t) return "nocase";
    size_t n = strlen(t);
    if (n >= 4 && isalpha((unsigned char)t[0]) && t[1] == '.' && isalpha((unsigned char)t[2]) && t[3] == '.') {
        int ok = 1;
        for (size_t i = 0; i < n; i += 2) {
            if (!isalpha((unsigned char)t[i]) || (i + 1 < n && t[i + 1] != '.')) { ok = 0; break; }
        }
        if (ok) return "initialism";
    }
    int all_d = 1, has_a = 0, all_u = 1, all_l = 1, first_u = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)t[i];
        if (!isdigit(c)) all_d = 0;
        if (isalpha(c)) {
            if (!has_a) first_u = isupper(c) != 0;
            has_a = 1;
            if (!isupper(c)) all_u = 0;
            if (!islower(c)) all_l = 0;
        }
    }
    if (all_d) return "number";
    if (!has_a) return "nocase";
    if (all_u) return "all_caps";
    if (all_l) return "lowercase";
    if (first_u) {
        int rest_l = 1;
        for (size_t i = 1; i < n; i++) if (isalpha((unsigned char)t[i]) && !islower((unsigned char)t[i])) rest_l = 0;
        if (rest_l) return "titlecase";
    }
    return "mixedcase";
}

static int sbm_split(SbmSplitter *sb, const char *text, char ***sents_out) {
    size_t len = strlen(text);
    char **out = NULL; int ns = 0;
    if (!sb->me.trie) {
        out = xmalloc(sizeof(char *)); out[0] = xstrdup_n(text, len); *sents_out = out; return 1;
    }
    size_t p = 0;
    while (p < len) {
        while (p < len && isspace((unsigned char)text[p])) p++;
        if (p >= len) break;
        size_t chunk_end = p;
        while (chunk_end < len) {
            if (text[chunk_end] == '\n' && chunk_end + 1 < len && text[chunk_end + 1] == '\n') break;
            if (text[chunk_end] == '\r' && chunk_end + 3 < len && memcmp(text + chunk_end, "\r\n\r\n", 4) == 0) break;
            chunk_end++;
        }
        size_t s_start = p, i = p;
        while (i < chunk_end) {
            int is_term = (text[i] == '.' || text[i] == '!' || text[i] == '?');
            int is_ell = (i + 3 <= chunk_end && memcmp(text + i, "\xe2\x80\xa6", 3) == 0);
            if (is_term || is_ell) {
                size_t ps = i;
                while (i < chunk_end) {
                    if (text[i] == '.' || text[i] == '!' || text[i] == '?') i++;
                    else if (i + 3 <= chunk_end && memcmp(text + i, "\xe2\x80\xa6", 3) == 0) i += 3;
                    else break;
                }
                size_t pe = i;
                while (i < chunk_end && strchr("\"')]}", text[i])) i++;
                if (i < chunk_end && isspace((unsigned char)text[i])) {
                    size_t li = ps;
                    while (li > s_start && !isspace((unsigned char)text[li - 1])) li--;
                    char ltok[48], rtok[48], ponly[16], pstr[16], plast[2] = {text[i - 1], '\0'};
                    size_t ll = ps - li < 47 ? ps - li : 47; memcpy(ltok, text + li, ll); ltok[ll] = '\0';
                    size_t ri = i; while (ri < chunk_end && isspace((unsigned char)text[ri])) ri++;
                    size_t rj = ri; while (rj < chunk_end && !isspace((unsigned char)text[rj])) rj++;
                    while (rj > ri && strchr(".,!?;:\"')]}", text[rj - 1])) rj--;
                    size_t rl = rj - ri < 47 ? rj - ri : 47; memcpy(rtok, text + ri, rl); rtok[rl] = '\0';
                    size_t pl1 = pe - ps < 15 ? pe - ps : 15; memcpy(ponly, text + ps, pl1); ponly[pl1] = '\0';
                    size_t pl2 = i - ps < 15 ? i - ps : 15; memcpy(pstr, text + ps, pl2); pstr[pl2] = '\0';
                    const char *lt = sbm_tok_type(ltok), *rt = sbm_tok_type(rtok);
                    char feats[10][128]; int nf = 0;
                    snprintf(feats[nf++], 128, "punctuation:%s", ponly);
                    snprintf(feats[nf++], 128, "punctuation_last:%s", plast);
                    snprintf(feats[nf++], 128, "left_context:%s", ltok);
                    snprintf(feats[nf++], 128, "right_context:%s", rtok);
                    snprintf(feats[nf++], 128, "left_context_type:%s", lt);
                    snprintf(feats[nf++], 128, "right_context_type:%s", rt);
                    snprintf(feats[nf++], 128, "left_context_type:%s_right_context_type:%s", lt, rt);
                    snprintf(feats[nf++], 128, "left_context_type:%s_punctuation:%s_right_context_type:%s", lt, ponly, rt);
                    snprintf(feats[nf++], 128, "left_context:%s_punctuation:%s_right_context_type:%s", ltok, ponly, rt);
                    if (strcmp(pstr, ponly) != 0) snprintf(feats[nf++], 128, "punctuation:%s", pstr);
                    const char *cls = me_classify(&sb->me, "model1", feats, nf);
                    if (cls && strcmp(cls, "sentence") == 0) {
                        size_t se = i;
                        while (se > s_start && isspace((unsigned char)text[se - 1])) se--;
                        if (se > s_start) {
                            out = xrealloc(out, (size_t)(ns + 1) * sizeof(char *));
                            out[ns++] = xstrdup_n(text + s_start, se - s_start);
                        }
                        while (i < chunk_end && isspace((unsigned char)text[i])) i++;
                        s_start = i;
                    }
                    continue;
                }
            }
            i++;
        }
        size_t se = chunk_end;
        while (se > s_start && isspace((unsigned char)text[se - 1])) se--;
        if (se > s_start) {
            out = xrealloc(out, (size_t)(ns + 1) * sizeof(char *));
            out[ns++] = xstrdup_n(text + s_start, se - s_start);
        }
        p = chunk_end;
        while (p < len && (text[p] == '\n' || text[p] == '\r')) p++;
    }
    *sents_out = out;
    return ns;
}

/* Phonology Lookup & Cluster Bitmasks */
static uint8_t ph_id_by_name(const VpackCtx *vp, const char *s) {
    for (uint32_t i = 0; i < vp->meta->n_ph; i++) {
        if (strcmp(vp->phonemes[i].sym, s) == 0) return (uint8_t)i;
    }
    return 0;
}
static const uint8_t *hx_ph_cb(const char *s, void *ctx) {
    static uint8_t res;
    res = ph_id_by_name((const VpackCtx *)ctx, s);
    return &res;
}

static int legal_cluster(const VpackCtx *vp, uint8_t kind1, uint8_t kind2, int allow_ex, const uint8_t *phs, int n) {
    if (n == 0) return 1;
    if (n > 4) return 0;
    for (uint32_t i = 0; i < vp->meta->n_cl; i++) {
        const VpackCluster *cl = &vp->clusters[i];
        if (cl->kind != kind1 && !(allow_ex && cl->kind == kind2)) continue;
        if (cl->len != (uint8_t)n) continue;
        int ok = 1;
        for (int k = 0; k < n; k++) if (!((cl->masks[k] >> phs[k]) & 1ULL)) { ok = 0; break; }
        if (ok) return 1;
    }
    return 0;
}

static int syllabify_phones(const VpackCtx *vp, const uint8_t *phs, int n, PronVar *pv_out) {
    if (n <= 0) { pv_out->n_syls = 0; return 1; }
    Syl rev[16]; int ns = 0, i = n - 1;
    while (i >= 0 && ns < 16) {
        uint8_t coda_rev[8]; int nc = 0;
        while (i >= 0) {
            uint8_t p = phs[i];
            if ((vp->meta->vow_mask >> p) & 1ULL) break;
            if ((vp->meta->nuc_mask >> p) & 1ULL) break;
            if (nc < 8) coda_rev[nc++] = p;
            i--;
        }
        if (i < 0) return 0;
        uint8_t coda[8];
        for (int k = 0; k < nc; k++) coda[k] = coda_rev[nc - 1 - k];
        if (nc && !legal_cluster(vp, 2, 3, 1, coda, nc)) return 0;
        uint8_t nuc = phs[i--];
        uint8_t onset_rev[8]; int no = 0, best_ol = 0, has_vl = 0;
        for (int j = i; j >= 0; j--) {
            uint8_t p = phs[j];
            if ((vp->meta->nuc_mask >> p) & 1ULL) has_vl = 1;
            if ((vp->meta->vow_mask >> p) & 1ULL) break;
            if (no < 8) onset_rev[no++] = p;
            uint8_t cand[8];
            for (int k = 0; k < no; k++) cand[k] = onset_rev[no - 1 - k];
            if (legal_cluster(vp, 0, 1, 1, cand, no)) best_ol = no;
        }
        Syl *sy = &rev[ns++]; sy->n_phs = 0; sy->stress = 0;
        if (!has_vl) {
            for (int k = 0; k <= i && sy->n_phs < 15; k++) sy->phs[sy->n_phs++] = phs[k];
            i = -1;
        } else {
            for (int k = i + 1 - best_ol; k <= i && sy->n_phs < 15; k++) sy->phs[sy->n_phs++] = phs[k];
            i -= best_ol;
        }
        sy->phs[sy->n_phs++] = nuc;
        for (int k = 0; k < nc && sy->n_phs < 16; k++) sy->phs[sy->n_phs++] = coda[k];
    }
    pv_out->n_syls = (uint8_t)ns;
    for (int k = 0; k < ns; k++) pv_out->syls[k] = rev[ns - 1 - k];
    return 1;
}

static void assign_stress(const VpackCtx *vp, PronVar *pv) {
    int n = pv->n_syls;
    if (n <= 0) return;
    uint8_t nucs[16];
    char pstr[256]; pstr[0] = '\0';
    for (int i = 0; i < n; i++) {
        nucs[i] = 0;
        for (int k = 0; k < pv->syls[i].n_phs; k++) {
            uint8_t p = pv->syls[i].phs[k];
            if ((vp->meta->vow_mask >> p) & 1ULL) nucs[i] = p;
            if (pstr[0]) strncat(pstr, " ", sizeof(pstr) - strlen(pstr) - 1);
            strncat(pstr, vp->phonemes[p].sym, sizeof(pstr) - strlen(pstr) - 1);
        }
    }
    int cp = -1; size_t pl = strlen(pstr);
    for (uint32_t i = 0; i < vp->meta->n_sr; i++) {
        uint32_t idx = vp->stress_ranges[i].idx;
        if ((int)idx + 1 >= n) continue;
        int tgt = n - 1 - (int)idx;
        if (!((vp->meta->unred_mask >> nucs[tgt]) & 1ULL)) continue;
        const char *suf = vp->str_pool + vp->stress_ranges[i].suf_off;
        size_t sl = strlen(suf);
        if (pl >= sl && strcmp(pstr + pl - sl, suf) == 0) { cp = tgt; break; }
    }
    if (cp < 0) {
        int pc = vp->meta->def_prim_pos;
        int st = pc > 0 ? 0 : (n + pc > 0 ? n + pc : 0), step = pc > 0 ? 1 : -1;
        for (int k = 0; k < n; k++) {
            int idx = (st + k * step + n * 4) % n;
            uint64_t bit = 1ULL << nucs[idx];
            if ((vp->meta->unred_mask & bit) && !(vp->meta->red_mask & bit)) { cp = idx; break; }
        }
    }
    if (cp < 0) cp = 0;
    for (int i = 0; i < n; i++) {
        if (i == cp) pv->syls[i].stress = (uint8_t)vp->meta->prim_st;
        else if ((vp->meta->red_mask >> nucs[i]) & 1ULL) pv->syls[i].stress = (uint8_t)vp->meta->red_st;
        else pv->syls[i].stress = (uint8_t)vp->meta->sec_st;
    }
}

/* G2P FST + Bitmask Phonotactic DFA */
typedef struct {
    SplitFst fst;
    int32_t dfa_trans[64][64];
    uint8_t dfa_final[64];
    int n_dfa;
    uint8_t osym_ph[64];
} G2pEngine;

static void g2p_init(G2pEngine *g, const VpackCtx *vp, BlobView bv) {
    memset(g, 0, sizeof(*g));
    if (!bv.data) return;
    split_fst_init(&g->fst, bv.data, 0);
    for (uint32_t i = 0; i < g->fst.n_osym && i < 64; i++) {
        g->osym_ph[i] = ph_id_by_name(vp, g->fst.osymbols[i]);
    }
    /* NFA over states 0..32 (start=0, final=8): onset -> nuc -> coda loop */
    uint64_t nfa_eps[32] = {0};
    uint64_t nfa_sym[32][64] = {{0}};
    int nxt = 9;
    for (uint32_t i = 0; i < vp->meta->n_cl; i++) {
        const VpackCluster *cl = &vp->clusters[i];
        int s0 = (cl->kind < 2) ? 1 : 6, s1 = (cl->kind < 2) ? 2 : 7;
        int cur = s0;
        for (int k = 0; k < cl->len; k++) {
            int dst = (k == cl->len - 1) ? s1 : nxt++;
            if (dst >= 32) { nxt = 31; dst = 31; }
            for (uint32_t p = 0; p < vp->meta->n_ph; p++) {
                if ((cl->masks[k] >> p) & 1ULL) nfa_sym[cur][p] |= (1ULL << dst);
            }
            cur = dst;
        }
    }
    for (uint32_t p = 0; p < vp->meta->n_ph; p++) {
        if ((vp->meta->nuc_mask >> p) & 1ULL) nfa_sym[3][p] |= (1ULL << 4);
    }
    nfa_eps[0] |= (1ULL << 1) | (1ULL << 3) | (1ULL << 8);
    nfa_eps[2] |= (1ULL << 3);
    nfa_eps[4] |= (1ULL << 6) | (1ULL << 0) | (1ULL << 8);
    nfa_eps[7] |= (1ULL << 0) | (1ULL << 8);

    uint64_t sets[64]; int ns = 0;
    #define EPS_CLOS(init_m, out_m) do { \
        uint64_t _m = (init_m), _prev = 0; \
        while (_m != _prev) { _prev = _m; for (int _u = 0; _u < 32; _u++) if ((_m >> _u) & 1ULL) _m |= nfa_eps[_u]; } \
        (out_m) = _m; \
    } while (0)
    EPS_CLOS(1ULL, sets[0]); ns = 1;
    memset(g->dfa_trans, -1, sizeof(g->dfa_trans));
    for (int q = 0; q < ns; q++) {
        uint64_t cs = sets[q];
        if ((cs >> 8) & 1ULL) g->dfa_final[q] = 1;
        for (uint32_t p = 0; p < vp->meta->n_ph; p++) {
            uint64_t tgt = 0;
            for (int u = 0; u < 32; u++) if ((cs >> u) & 1ULL) tgt |= nfa_sym[u][p];
            if (!tgt) continue;
            uint64_t nx; EPS_CLOS(tgt, nx);
            int id = -1;
            for (int k = 0; k < ns; k++) if (sets[k] == nx) { id = k; break; }
            if (id < 0 && ns < 64) { id = ns; sets[ns++] = nx; }
            g->dfa_trans[q][p] = id;
        }
    }
    g->n_dfa = ns;
    #undef EPS_CLOS
}

static int g2p_pronounce(const G2pEngine *g, const VpackCtx *vp, const char *word, PronVar *pv_out) {
    if (!g->fst.numstates) return 0;
    uint32_t in_ids[64]; int n_in = 0;
    for (const unsigned char *p = (const unsigned char *)word; *p && n_in < 64; ) {
        size_t cl = 1;
        if ((*p & 0xE0) == 0xC0) cl = 2;
        else if ((*p & 0xF0) == 0xE0) cl = 3;
        else if ((*p & 0xF8) == 0xF0) cl = 4;
        char ch[8] = {0};
        for (size_t k = 0; k < cl && p[k]; k++) ch[k] = (cl == 1) ? (char)tolower(p[k]) : (char)p[k];
        if (cl == 2 && (unsigned char)ch[0] == 0xC3) {
            unsigned char c1 = (unsigned char)ch[1];
            if ((c1 >= 0x80 && c1 <= 0x96) || (c1 >= 0x98 && c1 <= 0x9E)) ch[1] = (char)(c1 + 0x20);
        }
        for (uint32_t i = 0; i < g->fst.n_isym; i++) {
            if (strcmp(g->fst.isymbols[i], ch) == 0) { in_ids[n_in++] = i; break; }
        }
        for (size_t k = 0; k < cl && *p; k++) p++;
    }
    if (n_in == 0) return 0;
    typedef struct { float cost; uint16_t pos; int16_t ds; int64_t fs; uint8_t phs[48]; uint8_t nph; } GNode;
    size_t cap = 256, sz = 0, vcap = 512, vn = 0;
    GNode *hp = xmalloc(cap * sizeof(GNode));
    typedef struct { uint16_t pos; int16_t ds; int64_t fs; float c; } GVis;
    GVis *vis = xmalloc(vcap * sizeof(GVis));
    hp[sz++] = (GNode){0.0f, 0, 0, g->fst.start, {0}, 0};
    uint8_t best_ph[48]; int best_n = 0, pops = 0;
    while (sz > 0 && pops++ < 25000) {
        GNode cur = hp[0]; hp[0] = hp[--sz];
        size_t idx = 0;
        while (1) {
            size_t l = idx * 2 + 1, r = l + 1, m = idx;
            if (l < sz && hp[l].cost < hp[m].cost) m = l;
            if (r < sz && hp[r].cost < hp[m].cost) m = r;
            if (m == idx) break;
            GNode t = hp[idx]; hp[idx] = hp[m]; hp[m] = t; idx = m;
        }
        if (cur.pos == n_in && g->dfa_final[cur.ds]) {
            float fw = split_fst_final(&g->fst, cur.fs);
            if (!isinf(fw)) { memcpy(best_ph, cur.phs, cur.nph); best_n = cur.nph; break; }
        }
        int seen = 0;
        for (size_t i = 0; i < vn; i++) {
            if (vis[i].pos == cur.pos && vis[i].ds == cur.ds && vis[i].fs == cur.fs) {
                if (cur.cost >= vis[i].c - 1e-6f) { seen = 1; break; }
                vis[i].c = cur.cost; seen = 2; break;
            }
        }
        if (seen == 1) continue;
        if (seen == 0) {
            if (vn == vcap) { vcap *= 2; vis = xrealloc(vis, vcap * sizeof(GVis)); }
            vis[vn++] = (GVis){cur.pos, cur.ds, cur.fs, cur.cost};
        }
        uint64_t a0 = ef_get(&g->fst.state_offsets, (uint64_t)cur.fs);
        uint64_t a1 = ef_get(&g->fst.state_offsets, (uint64_t)cur.fs + 1);
        for (uint64_t a = a0; a < a1; a++) {
            uint32_t il = (uint32_t)sa_get(&g->fst.ilabel_sr, (uint32_t)a);
            uint16_t npos = cur.pos;
            if (il == 0) {}
            else if (cur.pos < n_in && il == in_ids[cur.pos]) npos++;
            else continue;
            uint32_t ol = g->fst.has_ol ? (uint32_t)sa_get(&g->fst.olabel_sr, (uint32_t)a) : il;
            int16_t nds = cur.ds;
            uint8_t ph = 0;
            if (ol > 0) {
                ph = g->osym_ph[ol];
                nds = (int16_t)g->dfa_trans[cur.ds][ph];
                if (nds < 0) continue;
            }
            float w = g->fst.has_w ? f16_to_f32((uint16_t)sa_get(&g->fst.weight_sr, (uint32_t)a)) : 0.0f;
            uint32_t r1 = bv_rank1(&g->fst.arc_bitmap, (uint32_t)a);
            int64_t ns = bv_bit(&g->fst.arc_bitmap, (uint32_t)a) ? (int64_t)(r1 + 1) : (int64_t)sa_get(&g->fst.nextstate_sr, (uint32_t)a - r1);
            if (sz == cap) { cap *= 2; hp = xrealloc(hp, cap * sizeof(GNode)); }
            GNode nx = cur; nx.cost += w; nx.pos = npos; nx.ds = nds; nx.fs = ns;
            if (ol > 0 && nx.nph < 48) nx.phs[nx.nph++] = ph;
            size_t j = sz++; hp[j] = nx;
            while (j > 0) {
                size_t p = (j - 1) >> 1;
                if (hp[p].cost <= hp[j].cost) break;
                GNode t = hp[p]; hp[p] = hp[j]; hp[j] = t; j = p;
            }
        }
    }
    free(hp); free(vis);
    if (best_n == 0) return 0;
    if (!syllabify_phones(vp, best_ph, best_n, pv_out)) {
        uint8_t leg[49]; leg[0] = vp->meta->def_vow_id; memcpy(leg + 1, best_ph, (size_t)best_n);
        if (!syllabify_phones(vp, leg, best_n + 1, pv_out)) {
            pv_out->n_syls = 1; pv_out->syls[0].n_phs = (uint8_t)(best_n < 16 ? best_n : 16);
            memcpy(pv_out->syls[0].phs, best_ph, pv_out->syls[0].n_phs); pv_out->syls[0].stress = 101;
            return 1;
        }
    }
    assign_stress(vp, pv_out);
    return 1;
}

/* Affix Splitter */
typedef struct { char *affix, *pron, *type; int is_sfx; } AffixRule;
typedef struct { FarArchive far; AffixRule *rules; int n_rules; } AffixSplitter;

static void affix_init(AffixSplitter *af, BlobView far_bv, BlobView pb_bv) {
    memset(af, 0, sizeof(*af));
    far_load(&af->far, far_bv);
    if (!pb_bv.data) return;
    PbIter it = {pb_bv.data, pb_bv.size, 0}; PbField f;
    while (pb_next(&it, &f)) if (f.fn == 1 && f.wt == 2) {
        AffixRule r = {NULL, NULL, NULL, 1};
        PbIter sit = {f.bytes, f.blen, 0}; PbField sf;
        while (pb_next(&sit, &sf)) {
            if (sf.fn == 1 && sf.wt == 2) r.affix = xstrdup_n((const char *)sf.bytes, sf.blen);
            else if (sf.fn == 2 && sf.wt == 2) r.pron = xstrdup_n((const char *)sf.bytes, sf.blen);
            else if (sf.fn == 3 && sf.wt == 0) r.is_sfx = (sf.var == 1);
            else if (sf.fn == 4 && sf.wt == 2) r.type = xstrdup_n((const char *)sf.bytes, sf.blen);
        }
        if (r.affix) {
            af->rules = xrealloc(af->rules, (size_t)(af->n_rules + 1) * sizeof(AffixRule));
            af->rules[af->n_rules++] = r;
        }
    }
}

static int affix_pronounce(const AffixSplitter *af, const Hamlex *hx, const VpackCtx *vp, const G2pEngine *g2p, const char *word, PronVar *pv_out, uint8_t *syn_out, int depth) {
    if (depth > 1 || !af->n_rules) return 0;
    size_t wl = strlen(word);
    for (int i = 0; i < af->n_rules; i++) {
        const AffixRule *r = &af->rules[i];
        size_t al = strlen(r->affix);
        if (!r->is_sfx) {
            while (al > 0 && r->affix[al - 1] == ' ') al--;
            if (al == 0 || wl <= al || strncmp(word, r->affix, al) != 0) continue;
            const char *stem = word + al;
            PronVar base_pv = {0}; uint8_t syn = 0; int found = 0;
            int32_t wid = marisa_lookup(hx->words_trie, stem, strlen(stem));
            if (wid >= 0) {
                uint32_t pid = (uint32_t)sa_get(&hx->word_to_pron, (uint32_t)wid);
                if (pid < hx->prons_trie->term.num_1s) {
                    uint8_t pk[512]; size_t pkl = marisa_key(hx->prons_trie, pid, pk);
                    PronList pls[4];
                    if (hx_parse_prons(hx, pk, pkl, pls, 4, hx_ph_cb, (void *)vp) > 0) {
                        base_pv = pls[0].vars[0]; found = 1;
                        EntrySub subs[4];
                        if (hx_decode_subs(hx, (uint32_t)wid, subs, 4, 0) > 0 && subs[0].has_syntax) syn = subs[0].syntax;
                    }
                }
            } else if (g2p && g2p_pronounce(g2p, vp, stem, &base_pv)) {
                found = 1;
            }
            if (!found || base_pv.n_syls == 0) continue;
            *pv_out = base_pv; *syn_out = syn;
            if (r->pron && *r->pron && pv_out->syls[0].n_phs < 15) {
                uint8_t ph = ph_id_by_name(vp, r->pron);
                memmove(&pv_out->syls[0].phs[1], &pv_out->syls[0].phs[0], pv_out->syls[0].n_phs);
                pv_out->syls[0].phs[0] = ph;
                pv_out->syls[0].n_phs++;
            }
            return 1;
        }
        if (wl <= al || strcmp(word + wl - al, r->affix) != 0) continue;
        char stem[128]; size_t sl = wl - al < 127 ? wl - al : 127;
        memcpy(stem, word, sl); stem[sl] = '\0';
        char cand[128]; strcpy(cand, stem);
        if (r->type) {
            char spn[64]; snprintf(spn, sizeof(spn), "%s_SPELLING", r->type);
            const SplitFst *sfst = far_get(&af->far, spn);
            if (sfst) {
                char out_s[128];
                if (fst_compose_shortest(sfst, (const uint8_t *)stem, (uint32_t)sl, out_s, sizeof(out_s))) strcpy(cand, out_s);
            }
        }
        const char *tries[2] = {cand, stem};
        for (int t = 0; t < 2; t++) {
            int32_t wid = marisa_lookup(hx->words_trie, tries[t], strlen(tries[t]));
            PronVar base_pv; int found = 0; uint8_t syn = 0;
            if (wid >= 0) {
                uint32_t pid = (uint32_t)sa_get(&hx->word_to_pron, (uint32_t)wid);
                if (pid < hx->prons_trie->term.num_1s) {
                    uint8_t pk[512]; size_t pkl = marisa_key(hx->prons_trie, pid, pk);
                    PronList pls[4];
                    if (hx_parse_prons(hx, pk, pkl, pls, 4, hx_ph_cb, (void *)vp) > 0) {
                        base_pv = pls[0].vars[0]; found = 1;
                        EntrySub subs[4];
                        if (hx_decode_subs(hx, (uint32_t)wid, subs, 4, 0) > 0 && subs[0].has_syntax) syn = subs[0].syntax;
                    }
                }
            } else if (affix_pronounce(af, hx, vp, g2p, tries[t], &base_pv, &syn, depth + 1)) {
                found = 1;
            }
            if (!found) continue;
            if (r->type) {
                char prn[64]; snprintf(prn, sizeof(prn), "%s_PRON", r->type);
                const SplitFst *pfst = far_get(&af->far, prn);
                if (pfst) {
                    char pbuf[256]; pbuf[0] = '\0';
                    for (int si = 0; si < base_pv.n_syls; si++) {
                        for (int pi = 0; pi < base_pv.syls[si].n_phs; pi++) {
                            if (pbuf[0]) strcat(pbuf, " ");
                            uint8_t ph = base_pv.syls[si].phs[pi];
                            strcat(pbuf, vp->phonemes[ph].sym);
                            if ((vp->meta->vow_mask >> ph) & 1ULL) {
                                if (base_pv.syls[si].stress == 101) strcat(pbuf, "\"");
                                else if (base_pv.syls[si].stress == 102) strcat(pbuf, "%");
                            } else if ((!strcmp(vp->phonemes[ph].sym,"@")||!strcmp(vp->phonemes[ph].sym,"@`")) && base_pv.syls[si].stress == 100) {
                                strcat(pbuf, "-");
                            }
                        }
                    }
                    char dummy[128];
                    if (!fst_compose_shortest(pfst, (const uint8_t *)pbuf, (uint32_t)strlen(pbuf), dummy, sizeof(dummy))) continue;
                }
            }
            *pv_out = base_pv; *syn_out = syn;
            if (r->pron && *r->pron) {
                char pcopy[64]; snprintf(pcopy, sizeof(pcopy), "%s", r->pron);
                int new_syl = (pcopy[0] == '.');
                char *sp = pcopy;
                for (char *tk = strtok(sp, " ."); tk; tk = strtok(NULL, " .")) {
                    size_t tl = strlen(tk); uint8_t st = 100;
                    if (tl && tk[tl - 1] == '"') { st = 101; tk[--tl] = '\0'; }
                    else if (tl && tk[tl - 1] == '%') { st = 102; tk[--tl] = '\0'; }
                    else if (tl && tk[tl - 1] == '-') tk[--tl] = '\0';
                    uint8_t ph = ph_id_by_name(vp, tk);
                    if (new_syl && pv_out->n_syls < 16) {
                        Syl *ns = &pv_out->syls[pv_out->n_syls++];
                        ns->n_phs = 1; ns->phs[0] = ph; ns->stress = st; new_syl = 0;
                    } else if (pv_out->n_syls > 0) {
                        Syl *ls = &pv_out->syls[pv_out->n_syls - 1];
                        if (ls->n_phs < 16) ls->phs[ls->n_phs++] = ph;
                    }
                }
            }
            return 1;
        }
    }
    return 0;
}

/* VariantSelector (VSM0 + variant_overrides_en_us.pb) */
typedef struct { char *word, *prev_w, *next_w; int variant; } VarOverride;
typedef struct {
    MaxEnt me; int use_syl, use_syn, use_wctx, use_s0, use_s1;
    VarOverride *ovr; int n_ovr;
} VariantModel;

static void vsm_init(VariantModel *vm, BlobView vsm_bv, BlobView ovr_bv) {
    memset(vm, 0, sizeof(*vm));
    if (vsm_bv.data) {
        const uint8_t *root = vsm_bv.data + rd_u32(vsm_bv.data);
        const uint8_t *cfg = fb_uoff(root, fb_slot(root, 0, NULL));
        vm->use_syl = fb_u8(cfg, 1, 1); vm->use_syn = fb_u8(cfg, 2, 1);
        vm->use_wctx = fb_u8(cfg, 3, 0); vm->use_s0 = fb_u8(cfg, 4, 0); vm->use_s1 = fb_u8(cfg, 5, 0);
        maxent_init(&vm->me, vsm_bv);
    }
    if (ovr_bv.data) {
        PbIter it = {ovr_bv.data, ovr_bv.size, 0}; PbField f;
        while (pb_next(&it, &f)) if (f.fn == 1 && f.wt == 2) {
            VarOverride o = {NULL, NULL, NULL, 0};
            PbIter sit = {f.bytes, f.blen, 0}; PbField sf;
            while (pb_next(&sit, &sf)) {
                if (sf.fn == 1 && sf.wt == 2) o.word = xstrdup_n((const char *)sf.bytes, sf.blen);
                else if (sf.fn == 6 && sf.wt == 2) o.next_w = xstrdup_n((const char *)sf.bytes, sf.blen);
                else if (sf.fn == 7 && sf.wt == 2) o.prev_w = xstrdup_n((const char *)sf.bytes, sf.blen);
                else if (sf.fn == 2 && sf.wt == 2) {
                    PbIter eit = {sf.bytes, sf.blen, 0}; PbField ef;
                    while (pb_next(&eit, &ef)) if (ef.wt == 2) {
                        PbIter rit = {ef.bytes, ef.blen, 0}; PbField rf;
                        while (pb_next(&rit, &rf)) if (rf.fn == 1 && rf.wt == 2) {
                            const uint8_t *dot = memchr(rf.bytes, '.', rf.blen);
                            if (dot) o.variant = atoi((const char *)dot + 1);
                        }
                    }
                }
            }
            if (o.word) { vm->ovr = xrealloc(vm->ovr, (size_t)(vm->n_ovr + 1) * sizeof(VarOverride)); vm->ovr[vm->n_ovr++] = o; }
        }
    }
}

static int vsm_select(VariantModel *vm, const VpackCtx *vp, const char *wid, int widx, const char **w_strs, const PronVar *w_pvs, int nw_cnt, const char *fpos) {
    const char *pw = widx > 0 ? w_strs[widx - 1] : "", *nw = widx + 1 < nw_cnt ? w_strs[widx + 1] : "";
    for (int i = 0; i < vm->n_ovr; i++) {
        if ((strcmp(vm->ovr[i].word, wid) == 0 || strcmp(vm->ovr[i].word, w_strs[widx]) == 0) &&
            (!vm->ovr[i].prev_w || strcmp(vm->ovr[i].prev_w, pw) == 0) &&
            (!vm->ovr[i].next_w || strcmp(vm->ovr[i].next_w, nw) == 0) &&
            (vm->ovr[i].prev_w || vm->ovr[i].next_w)) return vm->ovr[i].variant;
    }
    if (!vm->me.trie) return -1;
    const char *q = marisa_lookup(vm->me.trie, wid, strlen(wid)) >= 0 ? wid : (marisa_lookup(vm->me.trie, w_strs[widx], strlen(w_strs[widx])) >= 0 ? w_strs[widx] : NULL);
    if (!q) return -1;
    Syl fsyl[512]; int ns = 0, wfirst = -1;
    for (int i = 0; i < nw_cnt; i++) {
        if (i == widx) wfirst = ns;
        for (int s = 0; s < w_pvs[i].n_syls && ns < 512; s++) fsyl[ns++] = w_pvs[i].syls[s];
    }
    if (wfirst <= 0 || wfirst >= ns - 1) return -1;
    const Syl *sl = &fsyl[wfirst - 1], *sr = &fsyl[wfirst + 1];
    uint8_t pl = sl->phs[sl->n_phs - 1], pr = sr->phs[0];
    const char *pls = vp->phonemes[pl].sym, *prs = vp->phonemes[pr].sym;
    char feats[16][128]; int nf = 0;
    if (strcmp(pls, "sil") != 0) {
        snprintf(feats[nf++], 128, "PHONEME-L1:%s", pls);
        snprintf(feats[nf++], 128, "PHONEME-L1-VOWEL:%s", ((vp->meta->vow_mask >> pl) & 1ULL) ? "yes" : "no");
    }
    if (strcmp(prs, "sil") != 0) {
        snprintf(feats[nf++], 128, "PHONEME-R1:%s", prs);
        snprintf(feats[nf++], 128, "PHONEME-R1-VOWEL:%s", ((vp->meta->vow_mask >> pr) & 1ULL) ? "yes" : "no");
    }
    if (strcmp(pls, "sil") != 0 && strcmp(prs, "sil") != 0) snprintf(feats[nf++], 128, "PHONEME-L1:%s_PHONEME-R1:%s", pls, prs);
    if (wfirst == 1 && vm->use_s0) snprintf(feats[nf++], 128, "S-START:yes");
    if (wfirst >= ns - 2 && vm->use_s1) snprintf(feats[nf++], 128, "S-END:yes");
    if (vm->use_syn && fpos && *fpos) snprintf(feats[nf++], 128, "SYNTAX-TAG:%s", fpos);
    if (vm->use_wctx) {
        if (wfirst != 1) snprintf(feats[nf++], 128, "WORD-L1:%s", pw);
        if (wfirst < ns - 2) snprintf(feats[nf++], 128, "WORD-R1:%s", nw);
        if (wfirst != 1 && wfirst < ns - 2) snprintf(feats[nf++], 128, "WORD-L1:%s_WORD-R1:%s", pw, nw);
    }
    const char *cls = me_classify(&vm->me, q, feats, nf);
    if (!cls) return -1;
    const char *dot = strrchr(cls, '.');
    return dot ? atoi(dot + 1) : -1;
}

/* ------------------------------------------------------------------------- */
/* 84-Op TFLite Graph Engine with AVX2+FMA / ARMv8 NEON Hybrid INT8 Matmul   */
/* ------------------------------------------------------------------------- */
typedef struct { float *f; int32_t *i; int n_elems, shape[4], ndim, dtype; } RTensor;

static inline float sigmoidf_clamped(float x) {
    if (x < -60.0f) x = -60.0f; else if (x > 60.0f) x = 60.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float apply_act(float x, int act) {
    if (act == 0) return x;
    if (act == 1) return x > 0.0f ? x : 0.0f;
    if (act == 2) return x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
    if (act == 3) return x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
    return tanhf(x);
}

static void quant_row_asym(const float *row, int K, int8_t *xq, float *scale_out, int32_t *zp_out) {
    float rmin = 0.0f, rmax = 0.0f;
    for (int i = 0; i < K; i++) {
        if (row[i] < rmin) rmin = row[i];
        if (row[i] > rmax) rmax = row[i];
    }
    if (rmin == rmax) { *scale_out = 1.0f; *zp_out = 0; memset(xq, 0, (size_t)K); return; }
    double qs = ((double)rmax - (double)rmin) / 255.0;
    double err_min = 128.0 + fabs((double)rmin / qs), err_max = 127.0 + fabs((double)rmax / qs);
    double zp_d = (err_min < err_max) ? (-128.0 - (double)rmin / qs) : (127.0 - (double)rmax / qs);
    int32_t zp = zp_d <= -128.0 ? -128 : (zp_d >= 127.0 ? 127 : (int32_t)(zp_d >= 0.0 ? floor(zp_d + 0.5) : ceil(zp_d - 0.5)));
    float inv_s = (float)(1.0 / qs);
    *scale_out = (float)qs; *zp_out = zp;
    for (int i = 0; i < K; i++) {
        float v = row[i] * inv_s + (float)zp;
        int q = (int)(v >= 0.0f ? floorf(v + 0.5f) : ceilf(v - 0.5f));
        xq[i] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
}

static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int K) {
    int k = 0;
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (; k + 16 <= K; k += 16) {
        __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + k)));
        __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + k)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    __m128i hi = _mm256_extracti128_si256(acc, 1), lo = _mm256_castsi256_si128(acc);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    int32_t sum = _mm_cvtsi128_si32(s);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        int8x16_t va = vld1q_s8(a + k), vb = vld1q_s8(b + k);
        int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, p0);
        acc = vpadalq_s16(acc, p1);
    }
    int32_t sum = vaddvq_s32(acc);
#else
    int32_t sum = 0;
#endif
    for (; k < K; k++) sum += (int32_t)a[k] * (int32_t)b[k];
    return sum;
}

static inline void dot_i8_x4(const int8_t *a, const int8_t *b0, const int8_t *b1,
                             const int8_t *b2, const int8_t *b3, int K, int32_t out4[4]) {
    int k = 0;
#if defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (; k + 16 <= K; k += 16) {
        __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + k)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b0 + k)))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b1 + k)))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b2 + k)))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b3 + k)))));
    }
    __m256i s01 = _mm256_hadd_epi32(a0, a1), s23 = _mm256_hadd_epi32(a2, a3);
    __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    __m128i lo = _mm256_castsi256_si128(s0123), hi = _mm256_extracti128_si256(s0123, 1);
    __m128i tot = _mm_add_epi32(lo, hi);
    int32_t tmp[4]; _mm_storeu_si128((__m128i *)tmp, tot);
    out4[0] = tmp[0]; out4[1] = tmp[1]; out4[2] = tmp[2]; out4[3] = tmp[3];
#elif defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (; k + 16 <= K; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x8_t val = vget_low_s8(va), vah = vget_high_s8(va);
        int8x16_t vb0 = vld1q_s8(b0 + k), vb1 = vld1q_s8(b1 + k), vb2 = vld1q_s8(b2 + k), vb3 = vld1q_s8(b3 + k);
        a0 = vpadalq_s16(vpadalq_s16(a0, vmull_s8(val, vget_low_s8(vb0))), vmull_s8(vah, vget_high_s8(vb0)));
        a1 = vpadalq_s16(vpadalq_s16(a1, vmull_s8(val, vget_low_s8(vb1))), vmull_s8(vah, vget_high_s8(vb1)));
        a2 = vpadalq_s16(vpadalq_s16(a2, vmull_s8(val, vget_low_s8(vb2))), vmull_s8(vah, vget_high_s8(vb2)));
        a3 = vpadalq_s16(vpadalq_s16(a3, vmull_s8(val, vget_low_s8(vb3))), vmull_s8(vah, vget_high_s8(vb3)));
    }
    out4[0] = vaddvq_s32(a0); out4[1] = vaddvq_s32(a1); out4[2] = vaddvq_s32(a2); out4[3] = vaddvq_s32(a3);
#else
    out4[0] = out4[1] = out4[2] = out4[3] = 0;
#endif
    for (; k < K; k++) {
        int32_t ak = a[k];
        out4[0] += ak * b0[k]; out4[1] += ak * b1[k]; out4[2] += ak * b2[k]; out4[3] += ak * b3[k];
    }
}

static void hybrid_fc(const float *x, int B, int K, const int8_t *w8, const int32_t *rsums, float ws,
                      const float *bias, float *out, int N, int act, int use_hybrid) {
    int8_t xq_stk[2048];
    int8_t *xq = (K <= 2048) ? xq_stk : xmalloc((size_t)K);
    for (int b = 0; b < B; b++) {
        const float *xr = x + (size_t)b * K;
        float *orow = out + (size_t)b * N;
        if (use_hybrid) {
            float xs; int32_t zp;
            quant_row_asym(xr, K, xq, &xs, &zp);
            float eff = xs * ws;
            int n = 0;
            for (; n + 4 <= N; n += 4) {
                int32_t acc4[4];
                dot_i8_x4(xq, w8 + (size_t)n * K, w8 + (size_t)(n + 1) * K,
                          w8 + (size_t)(n + 2) * K, w8 + (size_t)(n + 3) * K, K, acc4);
                for (int j = 0; j < 4; j++) {
                    float v = (float)(acc4[j] - zp * rsums[n + j]) * eff + (bias ? bias[n + j] : 0.0f);
                    orow[n + j] = apply_act(v, act);
                }
            }
            for (; n < N; n++) {
                int32_t acc = dot_i8(xq, w8 + (size_t)n * K, K) - zp * rsums[n];
                orow[n] = apply_act((float)acc * eff + (bias ? bias[n] : 0.0f), act);
            }
        } else {
            for (int n = 0; n < N; n++) {
                const int8_t *wr = w8 + (size_t)n * K;
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += xr[k] * ((float)wr[k] * ws);
                orow[n] = apply_act(acc + (bias ? bias[n] : 0.0f), act);
            }
        }
    }
    if (xq != xq_stk) free(xq);
}

/* ------------------------------------------------------------------------- */
/* Cooley-Tukey Radix-2 1024-pt FFT & Vocaine DSP Vocoder + DRC              */
/* ------------------------------------------------------------------------- */
static float fft_tw_re[512], fft_tw_im[512];
static int fft_tw_ready = 0;
static void fft_init_tw(int n) {
    if (fft_tw_ready) return;
    for (int j = 0; j < n / 2; j++) {
        double a = -2.0 * M_PI * j / n;
        fft_tw_re[j] = (float)cos(a); fft_tw_im[j] = (float)sin(a);
    }
    fft_tw_ready = 1;
}

static void fft_radix2(float *re, float *im, int n, int inv) {
    fft_init_tw(n);
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int step = n / len, half = len >> 1;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = fft_tw_re[j * step];
                float wi = inv ? -fft_tw_im[j * step] : fft_tw_im[j * step];
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
            }
        }
    }
    if (inv) { float s = 1.0f / (float)n; for (int i = 0; i < n; i++) { re[i] *= s; im[i] *= s; } }
}

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static inline double rng_u01(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double rng_gauss(void) {
    double u1 = rng_u01(), u2 = rng_u01();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static float *vocode_frames(const float *frames, int F, const VpackMetaHdr *m, float gain,
                            float pf_beta, int mute_sil, int *n_samp_out) {
    int tf = (int)llround((double)m->trim_start / m->hop_sec);
    if (F > tf + 2) { frames += (size_t)tf * 49; F -= tf; }
    int sr = (int)m->sr, hop = (int)llround((double)sr * m->hop_sec), seg = 2 * hop, nfft = 1024, half = 513;
    float *y = xcalloc((size_t)F * hop + nfft, sizeof(float));
    double fhz[513], cos_m[513 * 40], win[512];
    double nyq = sr * 0.5, denom = log1p(nyq / 700.0);
    for (int i = 0; i < half; i++) {
        fhz[i] = nyq * i / (half - 1);
        double wt = M_PI * log1p(fhz[i] / 700.0) / denom;
        for (int k = 0; k < 40; k++) cos_m[i * 40 + k] = cos(wt * k);
    }
    for (int i = 0; i < seg && i < 512; i++) win[i] = 0.5 * (1.0 - cos(2.0 * M_PI * i / seg));
    double *nbuf = xmalloc(((size_t)F * hop + nfft) * sizeof(double));
    for (int i = 0; i < F * hop + nfft; i++) nbuf[i] = rng_gauss();
    static const double bc[7] = {250.0, 850.0, 1700.0, 2850.0, 4350.0, 6350.0, 9500.0};
    double hph[256];
    for (int i = 0; i < 256; i++) hph[i] = rng_u01() * 2.0 * M_PI;
    double uv_m = pow(10.0, (double)m->unvoiced_db / 20.0);
    float re[1024], im[1024];

    for (int t = 0; t < F; t++) {
        const float *c = frames + (size_t)t * 49;
        double mag[513], ap_s[513], sp_pre = 0.0, sp_pf = 0.0, ap_e[513], pf_e[513];
        for (int i = 0; i < half; i++) {
            double bl = c[0] + c[1] * cos_m[i * 40 + 1], hl = 0.0;
            for (int k = 2; k < 40; k++) hl += cos_m[i * 40 + k] * c[k];
            double lp = bl + hl, lf = bl + (1.0 + pf_beta) * hl;
            if (lp < -15.0) lp = -15.0; else if (lp > 15.0) lp = 15.0;
            if (lf < -15.0) lf = -15.0; else if (lf > 15.0) lf = 15.0;
            ap_e[i] = exp(lp); pf_e[i] = exp(lf);
            sp_pre += ap_e[i] * ap_e[i]; sp_pf += pf_e[i] * pf_e[i];
        }
        double eq = sqrt(sp_pre / (sp_pf + 1e-12));
        int voiced = c[48] > 0.0f;
        double mult = voiced ? 1.0 : uv_m;
        if (mute_sil && !voiced && c[0] < 3.6f) mult *= 0.05;
        for (int i = 0; i < half; i++) mag[i] = pf_e[i] * eq * mult;

        double bap[7];
        for (int b = 0; b < 7; b++) { double v = c[40 + b]; bap[b] = v < 0.0 ? 0.0 : (v > 0.99 ? 0.99 : v); }
        for (int i = 0; i < half; i++) {
            if (!voiced || fhz[i] > m->max_voiced_hz) { ap_s[i] = 1.0; continue; }
            double f = fhz[i];
            if (f <= bc[0]) ap_s[i] = bap[0];
            else if (f >= bc[6]) ap_s[i] = bap[6];
            else {
                int k = 0; while (k < 5 && bc[k + 1] < f) k++;
                ap_s[i] = bap[k] + (bap[k + 1] - bap[k]) * ((f - bc[k]) / (bc[k + 1] - bc[k]));
            }
        }
        memset(re, 0, sizeof(re)); memset(im, 0, sizeof(im));
        for (int i = 0; i < seg; i++) re[i] = (float)(nbuf[(size_t)t * hop + i] * win[i]);
        fft_radix2(re, im, nfft, 0);
        for (int i = 0; i < half; i++) {
            double sc = mag[i] * ap_s[i];
            re[i] *= (float)sc; im[i] *= (float)sc;
            if (i > 0 && i < nfft / 2) { re[nfft - i] = re[i]; im[nfft - i] = -im[i]; }
        }
        fft_radix2(re, im, nfft, 1);
        for (int i = 0; i < seg; i++) y[(size_t)t * hop + i] += (float)(re[i] * win[i]);

        if (voiced) {
            double f0 = exp(c[47]);
            if (f0 < 55.0) f0 = 55.0; else if (f0 > 480.0) f0 = 480.0;
            int nh = (int)(fmin(m->max_voiced_hz, sr * 0.48) / f0);
            if (nh > 255) nh = 255;
            double scl = sqrt(2.0 * f0 / sr);
            for (int k = 1; k <= nh; k++) {
                double fk = k * f0;
                double pos = fk / nyq * (half - 1);
                int idx = (int)pos; double fr = pos - idx;
                if (idx >= half - 1) idx = half - 2;
                double ak = mag[idx] + (mag[idx + 1] - mag[idx]) * fr;
                double apk = ap_s[idx] + (ap_s[idx + 1] - ap_s[idx]) * fr;
                double amp = ak * sqrt(fmax(0.0, 1.0 - apk * apk)) * scl;
                double pk = hph[k] + (rng_u01() * 2.0 - 1.0) * M_PI * apk * 0.5;
                double wstep = 2.0 * M_PI * fk / sr;
                double cc = cos(pk), sc = sin(pk), cw = cos(wstep), sw = sin(wstep);
                float *yt = y + (size_t)t * hop;
                for (int i = 0; i < seg; i++) {
                    yt[i] += (float)(amp * cc * win[i]);
                    double nc = cc * cw - sc * sw;
                    sc = sc * cw + cc * sw; cc = nc;
                }
                hph[k] = fmod(hph[k] + wstep * hop, 2.0 * M_PI);
            }
        } else {
            for (int k = 0; k < 256; k++) hph[k] = rng_u01() * 2.0 * M_PI;
        }
    }
    free(nbuf);
    int nsamp = F * hop;
    for (int i = 0; i < nsamp; i++) y[i] *= gain;
    *n_samp_out = nsamp;
    return y;
}

static void apply_drc(float *buf, int n, float target_gain, float sr) {
    static const double tg[5] = {1,2,3,4,5}, kd[5] = {-8.0,-8.0,-8.5,-9.0,-10.0};
    double kdb = kd[4];
    if (target_gain <= 1.0f) kdb = kd[0];
    else if (target_gain < 5.0f) {
        int i = (int)target_gain - 1;
        kdb = kd[i] + (kd[i + 1] - kd[i]) * (target_gain - tg[i]);
    }
    double thr = log(32767.0) + (log(10.0) / 20.0) * kdb;
    double atk = exp(-1.0 / (0.001 * sr)), rel = exp(-1.0 / (0.015 * sr)), slp = -6.0 / 7.0;
    double env = 0.0, gain = 1.0;
    for (int i = 0; i < n; i++) {
        double ax = fabs((double)buf[i]); if (ax < 0.032767) ax = 0.032767;
        double over = log(ax) - thr; if (over < 0.0) over = 0.0;
        double tgt = slp * over, coef = env < tgt ? atk : rel;
        double en = coef * env + (1.0 - coef) * tgt;
        gain *= exp(en - env); env = en;
        double y = buf[i] * gain;
        buf[i] = (float)(y < -32767.0 ? -32767.0 : (y > 32767.0 ? 32767.0 : y));
    }
}

/* ------------------------------------------------------------------------- */
/* Eigen 1D Cubic B-Spline (CUBIC_INTERPOLATE) & TFLite Graph Runner         */
/* ------------------------------------------------------------------------- */
static int bspline_span(double u, int deg, int n_ctrl, const double *knots) {
    if (u <= knots[deg]) return deg;
    if (u >= knots[n_ctrl]) return n_ctrl - 1;
    int lo = deg, hi = n_ctrl;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (knots[mid] <= u) lo = mid; else hi = mid;
    }
    return lo;
}

static void bspline_basis(double u, int span, int deg, const double *knots, double *N) {
    double left[8], right[8];
    N[0] = 1.0;
    for (int j = 1; j <= deg; j++) {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        double saved = 0.0;
        for (int r = 0; r < j; r++) {
            double denom = right[r + 1] + left[j - r];
            double tmp = (denom != 0.0) ? (N[r] / denom) : 0.0;
            N[r] = saved + right[r + 1] * tmp;
            saved = left[j - r] * tmp;
        }
        N[j] = saved;
    }
}

static void cubic_interpolate_eigen(const float *y, int n, int new_len, float *out) {
    if (n <= 1) {
        float v = (n == 1) ? y[0] : 0.0f;
        for (int j = 0; j < new_len; j++) out[j] = v;
        return;
    }
    int deg = n > 3 ? 3 : (n - 1);
    float *u = xmalloc((size_t)n * sizeof(float));
    float step = 1.0f / (float)(n - 1);
    for (int i = 0; i < n; i++) u[i] = (i == n - 1) ? 1.0f : (float)i * step;
    int n_knots = n + deg + 1;
    double *knots = xcalloc((size_t)n_knots, sizeof(double));
    for (int k = 0; k <= deg; k++) knots[k] = (double)u[0];
    for (int k = n; k < n_knots; k++) knots[k] = (double)u[n - 1];
    for (int j = 1; j < n - deg; j++) {
        double sum = 0.0;
        for (int k = 0; k < deg; k++) sum += (double)u[j + k];
        knots[j + deg] = sum / (double)deg;
    }
    double *A = xcalloc((size_t)n * n, sizeof(double));
    double *rhs = xmalloc((size_t)n * sizeof(double));
    double N[8];
    for (int i = 0; i < n; i++) {
        int sp = bspline_span((double)u[i], deg, n, knots);
        bspline_basis((double)u[i], sp, deg, knots, N);
        for (int k = 0; k <= deg; k++) A[(size_t)i * n + (sp - deg + k)] = N[k];
        rhs[i] = (double)y[i];
    }
    for (int col = 0; col < n; col++) {
        int piv = col;
        double best = fabs(A[(size_t)col * n + col]);
        for (int r = col + 1; r < n; r++) {
            double v = fabs(A[(size_t)r * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int c = col; c < n; c++) {
                double t = A[(size_t)col * n + c];
                A[(size_t)col * n + c] = A[(size_t)piv * n + c];
                A[(size_t)piv * n + c] = t;
            }
            double t = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = t;
        }
        double diag = A[(size_t)col * n + col];
        if (fabs(diag) < 1e-12) continue;
        for (int r = col + 1; r < n; r++) {
            double f = A[(size_t)r * n + col] / diag;
            if (f == 0.0) continue;
            for (int c = col; c < n; c++) A[(size_t)r * n + c] -= f * A[(size_t)col * n + c];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double sum = rhs[r];
        for (int c = r + 1; c < n; c++) sum -= A[(size_t)r * n + c] * rhs[c];
        double diag = A[(size_t)r * n + r];
        rhs[r] = (fabs(diag) > 1e-12) ? (sum / diag) : 0.0;
    }
    float estep = (new_len > 1) ? (1.0f / (float)(new_len - 1)) : 0.0f;
    for (int j = 0; j < new_len; j++) {
        float ue = (new_len == 1 || j == new_len - 1) ? 1.0f : (float)j * estep;
        int sp = bspline_span((double)ue, deg, n, knots);
        bspline_basis((double)ue, sp, deg, knots, N);
        double val = 0.0;
        for (int k = 0; k <= deg; k++) val += N[k] * rhs[sp - deg + k];
        out[j] = (float)val;
    }
    free(u); free(knots); free(A); free(rhs);
}
static void run_graph(const VpackCtx *vp, const RTensor *feeds, int n_feeds,
                      int use_hybrid, float **frames_out, int *n_frames_out, float **durs_out, int *n_ph_out) {
    BlobView gbv = vpack_find(vp, "graph"), wbv = vpack_find(vp, "weights");
    const VpackGraphHdr *gh = (const VpackGraphHdr *)gbv.data;
    size_t h_pad = 16 + ((((size_t)gh->n_inputs + gh->n_outputs) * 4 + 7) & ~(size_t)7);
    const VpackTensor *ts = (const VpackTensor *)(gbv.data + h_pad);
    const VpackOp *ops = (const VpackOp *)(ts + gh->n_tensors);
    const int32_t *iop = (const int32_t *)(ops + gh->n_ops);

    RTensor *env = xcalloc(gh->n_tensors, sizeof(RTensor));
    int32_t **rsums = xcalloc(gh->n_tensors, sizeof(int32_t *));
    for (uint32_t i = 0; i < gh->n_tensors; i++) {
        env[i].dtype = ts[i].dtype; env[i].ndim = ts[i].ndim;
        int ne = 1;
        for (int d = 0; d < ts[i].ndim; d++) { env[i].shape[d] = ts[i].shape[d]; ne *= ts[i].shape[d]; }
        env[i].n_elems = ne;
        if (ts[i].weight_size > 0) {
            const void *wp = wbv.data + ts[i].weight_off;
            if (ts[i].dtype == 0) { env[i].f = xmalloc((size_t)ne * 4); memcpy(env[i].f, wp, (size_t)ne * 4); }
            else if (ts[i].dtype == 1) { env[i].i = xmalloc((size_t)ne * 4); memcpy(env[i].i, wp, (size_t)ne * 4); }
            else if (ts[i].dtype == 2 && ts[i].ndim == 2) {
                int N = ts[i].shape[0], K = ts[i].shape[1];
                const int8_t *w8 = (const int8_t *)wp;
                rsums[i] = xmalloc((size_t)N * 4);
                for (int n = 0; n < N; n++) {
                    int32_t s = 0; for (int k = 0; k < K; k++) s += w8[(size_t)n * K + k];
                    rsums[i][n] = s;
                }
            }
        } else if (ts[i].is_var) {
            env[i].f = xcalloc((size_t)(ne > 0 ? ne : 1), sizeof(float));
        }
    }
    for (int f = 0; f < n_feeds; f++) {
        int tid = vp->meta->tensor_map[f];
        env[tid] = feeds[f];
    }

    for (uint32_t o = 0; o < gh->n_ops; o++) {
        const VpackOp *op = &ops[o];
        const int32_t *ins = iop + op->in_start, *outs = iop + op->out_start;
        RTensor *dst = &env[outs[0]];
        if (op->opcode <= 2) { /* ADD=0, SUB=1, MUL=2 */
            const RTensor *a = &env[ins[0]], *b = &env[ins[1]];
            int na = a->n_elems, nb = b->n_elems, n = na > nb ? na : nb;
            memcpy(dst->shape, na >= nb ? a->shape : b->shape, 16);
            dst->ndim = na >= nb ? a->ndim : b->ndim; dst->n_elems = n; dst->dtype = a->dtype;
            if (a->dtype == 1) {
                dst->i = xmalloc((size_t)n * 4);
                for (int k = 0; k < n; k++) {
                    int32_t va = a->i[k % na], vb = b->i[k % nb];
                    dst->i[k] = op->opcode == 0 ? va + vb : (op->opcode == 1 ? va - vb : va * vb);
                }
            } else {
                dst->f = xmalloc((size_t)n * 4);
                for (int k = 0; k < n; k++) {
                    float va = a->f[k % na], vb = b->f[k % nb];
                    float r = op->opcode == 0 ? va + vb : (op->opcode == 1 ? va - vb : va * vb);
                    dst->f[k] = apply_act(r, op->act);
                }
            }
        } else if (op->opcode == 3) { /* FULLY_CONNECTED */
            const RTensor *x = &env[ins[0]], *w = &env[ins[1]], *b = &env[ins[2]];
            int N = w->shape[0], K = w->shape[1], B = x->n_elems / K;
            memcpy(dst->shape, x->shape, 16); dst->ndim = x->ndim; dst->shape[dst->ndim - 1] = N;
            dst->n_elems = B * N; dst->dtype = 0; dst->f = xmalloc((size_t)B * N * 4);
            hybrid_fc(x->f, B, K, (const int8_t *)(wbv.data + ts[ins[1]].weight_off), rsums[ins[1]],
                      ts[ins[1]].quant_scale, b->f, dst->f, N, op->act, use_hybrid && op->asym_quant);
        } else if (op->opcode == 4) { /* GATHER */
            const RTensor *p = &env[ins[0]], *ix = &env[ins[1]];
            int row_sz = p->n_elems / p->shape[0];
            dst->ndim = p->ndim; memcpy(dst->shape, p->shape, 16); dst->shape[0] = ix->n_elems;
            dst->n_elems = ix->n_elems * row_sz; dst->dtype = p->dtype;
            if (p->dtype == 1) {
                dst->i = xmalloc((size_t)dst->n_elems * 4);
                for (int r = 0; r < ix->n_elems; r++) memcpy(dst->i + r * row_sz, p->i + ix->i[r] * row_sz, (size_t)row_sz * 4);
            } else {
                dst->f = xmalloc((size_t)dst->n_elems * 4);
                for (int r = 0; r < ix->n_elems; r++) memcpy(dst->f + r * row_sz, p->f + ix->i[r] * row_sz, (size_t)row_sz * 4);
            }
        } else if (op->opcode == 5) { /* CONCATENATION */
            const RTensor *a0 = &env[ins[0]];
            if (a0->dtype == 1) {
                int tot = 0; for (int i = 0; i < op->n_in; i++) tot += env[ins[i]].n_elems;
                dst->ndim = 1; dst->shape[0] = tot; dst->n_elems = tot; dst->dtype = 1; dst->i = xmalloc((size_t)tot * 4);
                int off = 0; for (int i = 0; i < op->n_in; i++) { memcpy(dst->i + off, env[ins[i]].i, (size_t)env[ins[i]].n_elems * 4); off += env[ins[i]].n_elems; }
            } else {
                int B = a0->shape[0], R = a0->ndim > 1 ? a0->shape[1] : 1, D = 0;
                for (int i = 0; i < op->n_in; i++) D += env[ins[i]].n_elems / (B * R);
                dst->ndim = a0->ndim; memcpy(dst->shape, a0->shape, 16); dst->shape[dst->ndim - 1] = D;
                dst->n_elems = B * R * D; dst->dtype = 0; dst->f = xmalloc((size_t)dst->n_elems * 4);
                for (int b = 0; b < B * R; b++) {
                    int off = 0;
                    for (int i = 0; i < op->n_in; i++) {
                        int di = env[ins[i]].n_elems / (B * R);
                        memcpy(dst->f + b * D + off, env[ins[i]].f + b * di, (size_t)di * 4);
                        off += di;
                    }
                }
            }
        } else if (op->opcode == 6) { /* TILE */
            const RTensor *a = &env[ins[0]], *rp = &env[ins[1]];
            int rep0 = rp->i[0], D = a->n_elems;
            dst->ndim = a->ndim; memcpy(dst->shape, a->shape, 16); dst->shape[0] = a->shape[0] * rep0;
            dst->n_elems = D * rep0; dst->dtype = 0; dst->f = xmalloc((size_t)dst->n_elems * 4);
            for (int r = 0; r < rep0; r++) memcpy(dst->f + r * D, a->f, (size_t)D * 4);
        } else if (op->opcode == 7) { /* SUM */
            const RTensor *a = &env[ins[0]]; int32_t s = 0;
            for (int k = 0; k < a->n_elems; k++) s += a->i[k];
            dst->ndim = 1; dst->shape[0] = 1; dst->n_elems = 1; dst->dtype = 1;
            dst->i = xmalloc(4); dst->i[0] = s;
        } else if (op->opcode == 8) { /* SHAPE */
            const RTensor *a = &env[ins[0]];
            dst->ndim = 1; dst->shape[0] = a->ndim; dst->n_elems = a->ndim; dst->dtype = 1;
            dst->i = xmalloc((size_t)a->ndim * 4);
            for (int d = 0; d < a->ndim; d++) dst->i[d] = a->shape[d];
        } else if (op->opcode == 9) { /* SPLIT_V */
            const RTensor *a = &env[ins[0]], *sz = &env[ins[1]];
            int rows = a->n_elems / a->shape[a->ndim - 1], D = a->shape[a->ndim - 1], off = 0;
            for (int o_i = 0; o_i < op->n_out; o_i++) {
                RTensor *do_ = &env[outs[o_i]]; int sd = sz->i[o_i];
                do_->ndim = a->ndim; memcpy(do_->shape, a->shape, 16); do_->shape[a->ndim - 1] = sd;
                do_->n_elems = rows * sd; do_->dtype = 0; do_->f = xmalloc((size_t)do_->n_elems * 4);
                for (int r = 0; r < rows; r++) memcpy(do_->f + r * sd, a->f + r * D + off, (size_t)sd * 4);
                off += sd;
            }
        } else if (op->opcode == 10) { /* UNROLL_BROADCAST_IDX */
            int N = env[ins[0]].n_elems, tot = 0;
            for (int i = 0; i < N; i++) {
                int c = op->n_in == 2 ? (env[ins[1]].i[i] - env[ins[0]].i[i]) : env[ins[0]].i[i];
                if (c > 0) tot += c;
            }
            dst->ndim = 1; dst->shape[0] = tot; dst->n_elems = tot; dst->dtype = 1; dst->i = xmalloc((size_t)tot * 4);
            int p = 0;
            for (int i = 0; i < N; i++) {
                int c = op->n_in == 2 ? (env[ins[1]].i[i] - env[ins[0]].i[i]) : env[ins[0]].i[i];
                for (int k = 0; k < c; k++) dst->i[p++] = i;
            }
        } else if (op->opcode == 11) { /* COARSE_CODING */
            const RTensor *ls = &env[ins[0]]; int k = env[ins[1]].i[0], tot = 0;
            for (int i = 0; i < ls->n_elems; i++) if (ls->i[i] > 0) tot += ls->i[i];
            dst->ndim = 3; dst->shape[0] = tot; dst->shape[1] = 1; dst->shape[2] = k;
            dst->n_elems = tot * k; dst->dtype = 0; dst->f = xcalloc((size_t)dst->n_elems, 4);
            int cur = 0;
            for (int i = 0; i < ls->n_elems; i++) {
                int L = ls->i[i]; if (L <= 0) continue;
                for (int r = 0; r < L; r++) {
                    if (k == 1) dst->f[cur++] = (float)r;
                    else {
                        double pos = (L == 1) ? 0.0 : (double)r / (double)(L - 1);
                        double sc = pos * (double)(k - 1);
                        for (int j = 0; j < k; j++) {
                            double df = sc - j;
                            dst->f[cur++] = fabs(df) < 2.0 ? (float)(0.5 * (1.0 + cos(M_PI * df / 2.0))) : 0.0f;
                        }
                    }
                }
            }
        } else if (op->opcode == 12) { /* FUSED_SEQ_LSTM (ifoc) */
            const RTensor *x = &env[ins[0]], *b = &env[ins[2]];
            int T = x->shape[0], Kx = x->shape[2], C = b->n_elems / 4;
            int P = (op->n_in > 4 && ins[4] >= 0) ? env[ins[4]].shape[0] : env[ins[3]].shape[1];
            dst->ndim = 3; dst->shape[0] = T; dst->shape[1] = 1; dst->shape[2] = P;
            dst->n_elems = T * P; dst->dtype = 0; dst->f = xmalloc((size_t)T * P * 4);
            float *xp = xmalloc((size_t)T * 4 * C * 4), *rp = xmalloc((size_t)4 * C * 4);
            float *h = xcalloc((size_t)P, 4), *c = xcalloc((size_t)C, 4), *m = xmalloc((size_t)C * 4);
            hybrid_fc(x->f, T, Kx, (const int8_t *)(wbv.data + ts[ins[1]].weight_off), rsums[ins[1]],
                      ts[ins[1]].quant_scale, b->f, xp, 4 * C, 0, use_hybrid);
            const int8_t *wr = (const int8_t *)(wbv.data + ts[ins[3]].weight_off);
            const int8_t *pw = (op->n_in > 4 && ins[4] >= 0) ? (const int8_t *)(wbv.data + ts[ins[4]].weight_off) : NULL;
            for (int t = 0; t < T; t++) {
                hybrid_fc(h, 1, P, wr, rsums[ins[3]], ts[ins[3]].quant_scale, NULL, rp, 4 * C, 0, use_hybrid);
                const float *xrow = xp + (size_t)t * 4 * C;
                for (int j = 0; j < C; j++) {
                    float gi = sigmoidf_clamped(xrow[j] + rp[j]);
                    float gf = sigmoidf_clamped(xrow[C + j] + rp[C + j]);
                    float go = sigmoidf_clamped(xrow[2 * C + j] + rp[2 * C + j]);
                    float gg = tanhf(xrow[3 * C + j] + rp[3 * C + j]);
                    c[j] = gf * c[j] + gi * gg;
                    m[j] = go * tanhf(c[j]);
                }
                if (pw) hybrid_fc(m, 1, C, pw, rsums[ins[4]], ts[ins[4]].quant_scale, NULL, h, P, 0, use_hybrid);
                else memcpy(h, m, (size_t)P * 4);
                memcpy(dst->f + (size_t)t * P, h, (size_t)P * 4);
            }
            free(xp); free(rp); free(h); free(c); free(m);
        } else if (op->opcode == 13) { /* UNIDIRECTIONAL_SEQUENCE_RNN */
            const RTensor *x = &env[ins[0]], *b = &env[ins[3]];
            int T = x->shape[0], Kx = x->shape[2], H = b->n_elems;
            dst->ndim = 3; dst->shape[0] = T; dst->shape[1] = 1; dst->shape[2] = H;
            dst->n_elems = T * H; dst->dtype = 0; dst->f = xmalloc((size_t)T * H * 4);
            float *xp = xmalloc((size_t)T * H * 4), *rp = xmalloc((size_t)H * 4), *h = xcalloc((size_t)H, 4);
            if (op->n_in > 4 && ins[4] >= 0 && env[ins[4]].f) memcpy(h, env[ins[4]].f, (size_t)H * 4);
            hybrid_fc(x->f, T, Kx, (const int8_t *)(wbv.data + ts[ins[1]].weight_off), rsums[ins[1]],
                      ts[ins[1]].quant_scale, b->f, xp, H, 0, use_hybrid && op->asym_quant);
            const int8_t *wr = (const int8_t *)(wbv.data + ts[ins[2]].weight_off);
            for (int t = 0; t < T; t++) {
                hybrid_fc(h, 1, H, wr, rsums[ins[2]], ts[ins[2]].quant_scale, NULL, rp, H, 0, use_hybrid && op->asym_quant);
                for (int j = 0; j < H; j++) h[j] = apply_act(xp[(size_t)t * H + j] + rp[j], op->act);
                memcpy(dst->f + (size_t)t * H, h, (size_t)H * 4);
            }
            free(xp); free(rp); free(h);
        } else if (op->opcode == 14) { /* MODIFY_AND_ROUND_DURATIONS */
            const RTensor *pr = &env[ins[0]], *ov = &env[ins[1]], *sc = &env[ins[2]], *fs = &env[ins[3]], *p2s = &env[ins[4]];
            int N = pr->n_elems, ns = 0;
            for (int i = 0; i < p2s->n_elems; i++) if (p2s->i[i] + 1 > ns) ns = p2s->i[i] + 1;
            RTensor *o0 = &env[outs[0]], *o1 = &env[outs[1]], *o2 = &env[outs[2]], *o3 = &env[outs[3]];
            o0->ndim = 3; o0->shape[0] = N; o0->shape[1] = 1; o0->shape[2] = 1; o0->n_elems = N; o0->f = xcalloc(N, 4);
            o1->ndim = 1; o1->shape[0] = N; o1->n_elems = N; o1->dtype = 1; o1->i = xcalloc(N, 4);
            o2->ndim = 3; o2->shape[0] = ns; o2->shape[1] = 1; o2->shape[2] = 1; o2->n_elems = ns; o2->f = xcalloc(ns, 4);
            o3->ndim = 1; o3->shape[0] = ns; o3->n_elems = ns; o3->dtype = 1; o3->i = xcalloc(ns, 4);
            double dt = fs->f[0], res = 0.0;
            for (int i = 0; i < N; i++) {
                double d = (ov->n_elems == N && ov->f[i] > 0.0f) ? ov->f[i] : pr->f[i];
                double s = (sc->n_elems == N) ? sc->f[i] : (sc->n_elems == 1 ? sc->f[0] : 1.0);
                double cl = res + d * s; if (cl < dt) cl = dt;
                int32_t nf = (int32_t)llround(cl / dt);
                float rf = (float)nf * (float)dt;
                o0->f[i] = rf; o1->i[i] = nf;
                o2->f[p2s->i[i]] += rf; o3->i[p2s->i[i]] += nf;
                res = cl - rf;
            }
        } else if (op->opcode == 15) { /* DURATIONS_TO_IDX */
            const RTensor *d = &env[ins[0]]; int N = d->n_elems, acc = 0;
            RTensor *o0 = &env[outs[0]], *o1 = &env[outs[1]];
            o0->ndim = 1; o0->shape[0] = N; o0->n_elems = N; o0->dtype = 1; o0->i = xmalloc((size_t)N * 4);
            o1->ndim = 1; o1->shape[0] = N; o1->n_elems = N; o1->dtype = 1; o1->i = xmalloc((size_t)N * 4);
            for (int i = 0; i < N; i++) { o0->i[i] = acc; acc += d->i[i]; o1->i[i] = acc; }
        } else if (op->opcode == 16) { /* SPLIT */
            const RTensor *ax_t = &env[ins[0]], *val = &env[ins[1]];
            int axis = ax_t->i[0]; if (axis < 0) axis += val->ndim;
            int n_out = op->n_out, outer = 1, inner = 1;
            for (int d = 0; d < axis; d++) outer *= val->shape[d];
            for (int d = axis + 1; d < val->ndim; d++) inner *= val->shape[d];
            int dim_sz = val->shape[axis], chunk = dim_sz / n_out;
            for (int o_i = 0; o_i < n_out; o_i++) {
                RTensor *do_ = &env[outs[o_i]];
                do_->ndim = val->ndim; memcpy(do_->shape, val->shape, 16); do_->shape[axis] = chunk;
                do_->n_elems = outer * chunk * inner; do_->dtype = val->dtype;
                if (val->dtype == 1) {
                    do_->i = xmalloc((size_t)do_->n_elems * 4);
                    for (int r = 0; r < outer; r++) memcpy(do_->i + r * chunk * inner, val->i + (r * dim_sz + o_i * chunk) * inner, (size_t)(chunk * inner) * 4);
                } else {
                    do_->f = xmalloc((size_t)do_->n_elems * 4);
                    for (int r = 0; r < outer; r++) memcpy(do_->f + r * chunk * inner, val->f + (r * dim_sz + o_i * chunk) * inner, (size_t)(chunk * inner) * 4);
                }
            }
        } else if (op->opcode == 17) { /* RESHAPE */
            const RTensor *x = &env[ins[0]];
            int tshp[4] = {0}, nd = 0;
            if (op->asym_quant == 1) {
                nd = op->keep_dims;
                const int32_t *ns = iop + op->out_start + op->n_out;
                for (int d = 0; d < nd && d < 4; d++) tshp[d] = ns[d];
            } else if (op->n_in >= 2 && ins[1] >= 0 && env[ins[1]].i) {
                nd = env[ins[1]].n_elems;
                for (int d = 0; d < nd && d < 4; d++) tshp[d] = env[ins[1]].i[d];
            }
            int neg_idx = -1, known = 1;
            for (int d = 0; d < nd; d++) { if (tshp[d] == -1) neg_idx = d; else known *= tshp[d]; }
            if (neg_idx >= 0 && known > 0) tshp[neg_idx] = x->n_elems / known;
            dst->ndim = nd; memcpy(dst->shape, tshp, 16); dst->n_elems = x->n_elems; dst->dtype = x->dtype;
            if (x->dtype == 1) { dst->i = xmalloc((size_t)x->n_elems * 4); memcpy(dst->i, x->i, (size_t)x->n_elems * 4); }
            else { dst->f = xmalloc((size_t)x->n_elems * 4); memcpy(dst->f, x->f, (size_t)x->n_elems * 4); }
        } else if (op->opcode == 18) { /* RANGE */
            const RTensor *st = &env[ins[0]], *lm = &env[ins[1]], *dl = &env[ins[2]];
            dst->ndim = 1; dst->dtype = st->dtype;
            if (st->dtype == 1) {
                int32_t s = st->i[0], l = lm->i[0], d = dl->i[0];
                int cnt = (d > 0 && l > s) ? ((l - s + d - 1) / d) : ((d < 0 && l < s) ? ((s - l - d - 1) / (-d)) : 0);
                dst->shape[0] = cnt; dst->n_elems = cnt; dst->i = xmalloc((size_t)(cnt > 0 ? cnt : 1) * 4);
                for (int k = 0; k < cnt; k++) dst->i[k] = s + k * d;
            } else {
                float s = st->f[0], l = lm->f[0], d = dl->f[0];
                int cnt = (d != 0.0f && (l - s) / d > 0.0f) ? (int)ceilf((l - s) / d) : 0;
                dst->shape[0] = cnt; dst->n_elems = cnt; dst->f = xmalloc((size_t)(cnt > 0 ? cnt : 1) * 4);
                for (int k = 0; k < cnt; k++) dst->f[k] = s + (float)k * d;
            }
        } else if (op->opcode == 19) { /* CUBIC_INTERPOLATE */
            const RTensor *x = &env[ins[0]], *rdim = &env[ins[1]];
            int T_in = x->shape[0], new_len = rdim->i[0];
            dst->ndim = 3; dst->shape[0] = new_len; dst->shape[1] = 1; dst->shape[2] = 1;
            dst->n_elems = new_len; dst->dtype = 0; dst->f = xmalloc((size_t)new_len * 4);
            cubic_interpolate_eigen(x->f, T_in, new_len, dst->f);
        }
    }

    int ac_tid = vp->meta->tensor_map[13], du_tid = vp->meta->tensor_map[14];
    *n_frames_out = env[ac_tid].shape[0];
    *frames_out = xmalloc((size_t)env[ac_tid].n_elems * 4);
    memcpy(*frames_out, env[ac_tid].f, (size_t)env[ac_tid].n_elems * 4);
    *n_ph_out = env[du_tid].n_elems;
    *durs_out = xmalloc((size_t)env[du_tid].n_elems * 4);
    memcpy(*durs_out, env[du_tid].f, (size_t)env[du_tid].n_elems * 4);

    for (uint32_t i = 0; i < gh->n_tensors; i++) {
        int is_feed = 0;
        for (int f = 0; f < n_feeds; f++) if (vp->meta->tensor_map[f] == (int32_t)i) is_feed = 1;
        if (!is_feed) { free(env[i].f); free(env[i].i); }
        free(rsums[i]);
    }
    free(env); free(rsums);
}

/* ------------------------------------------------------------------------- */
/* Feature Feed Builder & Main Synthesis Driver                              */
/* ------------------------------------------------------------------------- */
static int set_cat_col(const VpackCtx *vp, float *row, uint8_t fam, uint16_t fid, uint16_t ctx, const char *val) {
    for (uint32_t i = 0; i < vp->meta->n_slots; i++) {
        const VpackFeatSlot *sl = &vp->slots[i];
        if (sl->fam == fam && sl->kind == 1 && sl->fid == fid && sl->ctx == ctx) {
            const char *p = vp->str_pool + sl->val_off;
            uint32_t idx = 0; size_t vl = strlen(val);
            while (*p) {
                const char *sep = strchr(p, '\x01');
                size_t len = sep ? (size_t)(sep - p) : strlen(p);
                if (len == vl && memcmp(p, val, vl) == 0) { row[sl->col + idx] = 1.0f; return 1; }
                if (!sep) break;
                p = sep + 1; idx++;
            }
            return 0;
        }
    }
    return 0;
}
static void set_bin_col(const VpackCtx *vp, float *row, uint8_t fam, uint16_t fid, uint16_t ctx, int cond) {
    if (!cond) return;
    for (uint32_t i = 0; i < vp->meta->n_slots; i++) {
        const VpackFeatSlot *sl = &vp->slots[i];
        if (sl->fam == fam && sl->kind == 0 && sl->fid == fid && sl->ctx == ctx) { row[sl->col] = 1.0f; return; }
    }
}
static void set_scl_col(const VpackCtx *vp, float *row, uint8_t fam, uint16_t fid, uint16_t ctx, double val) {
    for (uint32_t i = 0; i < vp->meta->n_slots; i++) {
        const VpackFeatSlot *sl = &vp->slots[i];
        if (sl->fam == fam && sl->kind == 2 && sl->fid == fid && sl->ctx == ctx) { row[sl->col] = sigmoidf_clamped((float)val); return; }
    }
}

static const char *syn_name(uint8_t s) {
    if (s >= 16 || ((0x30FD >> s) & 1)) return "CONTENT";
    static const char *SN[17] = {"UNSPECIFIED","FUNCTION","CONTENT","NAME","PLACE","FOREIGN","FIRST_NAME","LAST_NAME","FUNCTION_NR","FUNCTION_AR","FOREIGN_FUNCTION_AR","SILENCE","SPELLING_EXCEPTION","LSEQ_EXCEPTION","LETTER","FOREIGN_LETTER","NON_PHONOTACTIC"};
    return SN[s];
}
static const char *punct_name(const char *t) {
    if (!t || !*t) return "OTHER";
    if (!strcmp(t, "...") || !strcmp(t, "\xe2\x80\xa6")) return "ELLIPSIS";
    if (!strcmp(t, "--") || !strcmp(t, "---") || !strcmp(t, "\xe2\x80\x94")) return "EM_DASH";
    if (!strcmp(t, ".")) return "PERIOD";
    if (!strcmp(t, ",")) return "COMMA";
    if (!strcmp(t, "\"")) return "DOUBLEQUOTE";
    if (!strcmp(t, "'")) return "SINGLEQUOTE";
    if (!strcmp(t, "!")) return "EXCLAIMATIONMARK";
    if (!strcmp(t, ":")) return "COLON";
    if (!strcmp(t, ";")) return "SEMICOLON";
    if (!strcmp(t, "?")) return "QUESTIONMARK";
    return "OTHER";
}

typedef struct { char *text; PronVar pv; uint8_t syntax; char *punct; } UtterWord;

static void write_wav(const char *path, const float *s, int n, uint32_t sr) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    uint32_t dbytes = (uint32_t)n * 2, rsz = 36 + dbytes;
    fwrite("RIFF", 1, 4, f); fwrite(&rsz, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
    uint32_t fsz = 16; uint16_t fmt = 1, ch = 1, ba = 2, bps = 16; uint32_t br = sr * 2;
    fwrite(&fsz, 4, 1, f); fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&sr, 4, 1, f);
    fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bps, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&dbytes, 4, 1, f);
    int16_t *pcm = xmalloc((size_t)n * 2);
    for (int i = 0; i < n; i++) {
        float v = s[i] * 32767.0f;
        pcm[i] = (int16_t)(v < -32768.0f ? -32768 : (v > 32767.0f ? 32767 : v));
    }
    fwrite(pcm, 2, (size_t)n, f);
    free(pcm); fclose(f);
}

int main(int argc, char **argv) {
    const char *vpack_path = NULL, *text = "hello world", *spk_arg = NULL, *out_path = "out_c.wav";
    float dur_scale = 1.0f, pf_ovr = -1.0f;
    int use_hyb = 1, use_drc = 1, use_norm = 1, to_stdout = 0, debug = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--text") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(argv[i], "--speaker") && i + 1 < argc) spk_arg = argv[++i];
        else if (!strcmp(argv[i], "--dur-scale") && i + 1 < argc) dur_scale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--pf-beta") && i + 1 < argc) pf_ovr = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--no-hybrid-quant")) use_hyb = 0;
        else if (!strcmp(argv[i], "--no-drc")) use_drc = 0;
        else if (!strcmp(argv[i], "--no-normalize")) use_norm = 0;
        else if (!strcmp(argv[i], "--stdout")) to_stdout = 1;
        else if (!strcmp(argv[i], "--debug-frontend")) debug = 1;
        else if (argv[i][0] != '-' && !vpack_path) vpack_path = argv[i];
        else { fprintf(stderr, "Usage: %s <en_us.vpack> --text '...' [--speaker hol] [--out out.wav | --stdout]\n", argv[0]); return 1; }
    }
    if (!vpack_path) { fprintf(stderr, "Usage: %s <en_us.vpack> --text '...'\n", argv[0]); return 1; }

    VpackCtx vp;
    if (vpack_open(&vp, vpack_path) != 0) { fprintf(stderr, "Failed to mmap %s\n", vpack_path); return 1; }
    const VpackMetaHdr *m = vp.meta;
    const VpackSpeaker *spk = &vp.speakers[m->def_spk_idx];
    if (spk_arg) for (uint32_t i = 0; i < m->n_spk; i++) if (!strcmp(vp.speakers[i].name, spk_arg)) { spk = &vp.speakers[i]; break; }
    float pf_beta = pf_ovr >= 0.0f ? pf_ovr : m->pf_beta;
    FILE *logf = to_stdout ? stderr : stdout;

    Hamlex hx; hamlex_init(&hx, vpack_find(&vp, "hlex"));
    HomographModel hcm; hcm_init(&hcm, vpack_find(&vp, "hcm"));
    VariantModel vsm; vsm_init(&vsm, vpack_find(&vp, "vsm"), vpack_find(&vp, "var_ovr_pb"));
    SbmSplitter sbm; sbm_init(&sbm, vpack_find(&vp, "sbm"));
    SaftTagger saft; saft_init(&saft, vpack_find(&vp, "morph"));
    Disambiguator dis; disambig_init(&dis, vpack_find(&vp, "disambig_pb"), vpack_find(&vp, "mapping_far"));
    Rewriter rw; rewriter_init(&rw, vpack_find(&vp, "punct_pb"), vpack_find(&vp, "rewrite_early_pb"));
    rewriter_add_pb(&rw, vpack_find(&vp, "rewrite_pb"));
    RomanCtx rc; roman_init(&rc, vpack_find(&vp, "roman_far"), vpack_find(&vp, "roman_ctx"));
    AffixSplitter af; affix_init(&af, vpack_find(&vp, "affixes_far"), vpack_find(&vp, "affixes_pb"));
    G2pEngine g2p; g2p_init(&g2p, &vp, vpack_find(&vp, "g2p"));

    char **sents = NULL; int nsents = sbm_split(&sbm, text, &sents);
    float *full_y = NULL; int tot_samp = 0;

    for (int si_s = 0; si_s < nsents; si_s++) {
        NormTok *ntoks = NULL;
        int ntok = semiotic_normalize(&rw, &rc, m->lang, sents[si_s], &ntoks);
        if (ntok == 0) continue;

        const char **rtoks = xmalloc((size_t)ntok * sizeof(char *)), **ltoks = xmalloc((size_t)ntok * sizeof(char *));
        const char **sems = xmalloc((size_t)ntok * sizeof(char *)), **chints = xcalloc((size_t)ntok, sizeof(char *));
        for (int i = 0; i < ntok; i++) {
            const char *w = ntoks[i].words[0], *us = strchr(w, '_');
            if (us) { chints[i] = w; rtoks[i] = xstrdup_n(w, (size_t)(us - w)); }
            else rtoks[i] = xstrdup_n(w, strlen(w));
            ltoks[i] = xstrdup_lower_n(rtoks[i], strlen(rtoks[i]));
            sems[i] = ntoks[i].sem;
        }
        const char **pcat = xcalloc((size_t)ntok, sizeof(char *)), **fpos = xcalloc((size_t)ntok, sizeof(char *));
        for (int i = 0; i < ntok; i++) { pcat[i] = "X"; fpos[i] = "NN"; }
        saft_tag(&saft, rtoks, ntok, pcat, fpos);

        PronVar *w_pvs = xcalloc((size_t)ntok, sizeof(PronVar));
        PronList *w_pls = xcalloc((size_t)ntok, sizeof(PronList));
        uint8_t *w_syns = xcalloc((size_t)ntok, 1);
        char **w_cids = xcalloc((size_t)ntok, sizeof(char *));
        for (int i = 0; i < ntok; i++) {
            int is_gram = 0;
            const char *cid = chints[i] ? chints[i] : disambig_resolve(&dis, &hcm, i, rtoks, ltoks, sems, pcat, fpos, ntok, &is_gram);
            if (is_gram && cid && !strcmp(cid, "LSEQ")) {
                PronVar lpv = {0};
                for (const char *q = rtoks[i]; *q && lpv.n_syls < 16; q++) {
                    if (!isalpha((unsigned char)*q)) continue;
                    char lb[16], lc[2] = {(char)tolower((unsigned char)*q), '\0'};
                    snprintf(lb, sizeof(lb), "%s_letter", lc);
                    int32_t wid = marisa_lookup(hx.words_trie, lc, 1);
                    if (wid >= 0) {
                        uint32_t pid = (uint32_t)sa_get(&hx.word_to_pron, (uint32_t)wid);
                        if (pid < hx.prons_trie->term.num_1s) {
                            uint8_t pk[512]; size_t pkl = marisa_key(hx.prons_trie, pid, pk);
                            PronList pls[6]; int nl = hx_parse_prons(&hx, pk, pkl, pls, 6, hx_ph_cb, &vp);
                            EntrySub subs[6]; int nsub = hx_decode_subs(&hx, (uint32_t)wid, subs, 6, 0);
                            for (int s_i = 0; s_i < nsub && s_i < nl; s_i++) {
                                if (subs[s_i].n_lbls && !strcmp(hx.labels[subs[s_i].lbls[0]], "letter")) {
                                    lpv.syls[lpv.n_syls++] = pls[s_i].vars[0].syls[0]; break;
                                }
                            }
                        }
                    }
                }
                if (lpv.n_syls > 0) { w_pvs[i] = lpv; w_syns[i] = 13; continue; }
            }
            char cid_base[128]; const char *lookup_w = ltoks[i];
            if (cid && strncasecmp(cid, ltoks[i], strlen(ltoks[i])) != 0) {
                const char *cus = strchr(cid, '_');
                size_t cl = cus ? (size_t)(cus - cid) : strlen(cid);
                if (cl >= sizeof(cid_base)) cl = sizeof(cid_base) - 1;
                memcpy(cid_base, cid, cl); cid_base[cl] = '\0';
                lookup_w = cid_base;
            }
            int32_t wid = marisa_lookup(hx.words_trie, lookup_w, strlen(lookup_w));
            if (wid >= 0) {
                PronList pls[6]; int nl = 0;
                uint32_t pid = (uint32_t)sa_get(&hx.word_to_pron, (uint32_t)wid);
                EntrySub subs[6]; int nsub = hx_decode_subs(&hx, (uint32_t)wid, subs, 6, 0);
                if (pid >= hx.prons_trie->term.num_1s) {
                    for (int s_i = 0; s_i < nsub; s_i++) if (subs[s_i].mask & 1) {
                        pid = (uint32_t)sa_get(&hx.word_to_pron, subs[s_i].ref_wid);
                        if (pid < hx.prons_trie->term.num_1s) break;
                    }
                }
                if (pid < hx.prons_trie->term.num_1s) {
                    uint8_t pk[512]; size_t pkl = marisa_key(hx.prons_trie, pid, pk);
                    nl = hx_parse_prons(&hx, pk, pkl, pls, 6, hx_ph_cb, &vp);
                }
                if (nl > 0) {
                    int l_idx = 0;
                    if (cid) {
                        const char *us = strrchr(cid, '_');
                        if (us) {
                            const char *lbl = us + 1;
                            for (int s_i = 0; s_i < nsub; s_i++) {
                                for (int li = 0; li < subs[s_i].n_lbls; li++) {
                                    if (!strcmp(hx.labels[subs[s_i].lbls[li]], lbl)) {
                                        if ((subs[s_i].mask & 1)) {
                                            uint32_t rpid = (uint32_t)sa_get(&hx.word_to_pron, subs[s_i].ref_wid);
                                            if (rpid < hx.prons_trie->term.num_1s) {
                                                uint8_t rpk[512]; size_t rpkl = marisa_key(hx.prons_trie, rpid, rpk);
                                                nl = hx_parse_prons(&hx, rpk, rpkl, pls, 6, hx_ph_cb, &vp);
                                                l_idx = (int)subs[s_i].ref_idx < nl ? (int)subs[s_i].ref_idx : 0;
                                            }
                                        } else l_idx = s_i < nl ? s_i : 0;
                                        if (subs[s_i].has_syntax) w_syns[i] = subs[s_i].syntax;
                                        goto got_hlex;
                                    }
                                }
                            }
                        }
                    }
                    if (nsub > 0 && subs[0].has_syntax) w_syns[i] = subs[0].syntax;
                    got_hlex:;
                    w_pls[i] = pls[l_idx];
                    w_pvs[i] = pls[l_idx].vars[0];
                    if (cid) w_cids[i] = xstrdup_n(cid, strlen(cid));
                }
            }
            if (w_pvs[i].n_syls == 0 && !affix_pronounce(&af, &hx, &vp, &g2p, ltoks[i], &w_pvs[i], &w_syns[i], 0)) {
                g2p_pronounce(&g2p, &vp, ltoks[i], &w_pvs[i]);
            }
            if (w_pvs[i].n_syls == 0 && strncmp(m->lang, "nl", 2) == 0 && ltoks[i][0] == '\'') {
                if (!strcmp(ltoks[i], "'t")) { w_pvs[i].n_syls=1; w_pvs[i].syls[0]=(Syl){{ph_id_by_name(&vp,"@"),ph_id_by_name(&vp,"t")},2,100}; w_syns[i]=9; }
                else if (!strcmp(ltoks[i], "'s")) { w_pvs[i].n_syls=1; w_pvs[i].syls[0]=(Syl){{ph_id_by_name(&vp,"s")},1,100}; w_syns[i]=9; }
                else if (!strcmp(ltoks[i], "'k")) { w_pvs[i].n_syls=1; w_pvs[i].syls[0]=(Syl){{ph_id_by_name(&vp,"k")},1,100}; w_syns[i]=9; }
            }
            if (w_pvs[i].n_syls == 0) {
                w_pvs[i].n_syls = 1; w_pvs[i].syls[0].n_phs = 1;
                w_pvs[i].syls[0].phs[0] = m->def_vow_id; w_pvs[i].syls[0].stress = 101;
            }
            if (w_syns[i] == 0) w_syns[i] = fpos_to_syntax(fpos[i]);
        }
        /* Pass 2: Variant selection with full utterance syllables + boundary silences */
        uint8_t sil_id = ph_id_by_name(&vp, "sil");
        PronVar sil_pv = {.n_syls = 1, .syls = {{.phs = {sil_id}, .n_phs = 1, .stress = 100}}};
        const char **v_strs = xmalloc((size_t)(ntok + 2) * sizeof(char *));
        PronVar *v_pvs = xmalloc((size_t)(ntok + 2) * sizeof(PronVar));
        v_strs[0] = "sil"; v_pvs[0] = sil_pv;
        for (int i = 0; i < ntok; i++) { v_strs[i + 1] = ltoks[i]; v_pvs[i + 1] = w_pvs[i]; }
        v_strs[ntok + 1] = "sil"; v_pvs[ntok + 1] = sil_pv;
        for (int i = 0; i < ntok; i++) {
            int var_idx = 0;
            if (w_pls[i].n_vars > 1) {
                int vi = vsm_select(&vsm, &vp, w_cids[i] ? w_cids[i] : ltoks[i], i + 1, v_strs, v_pvs, ntok + 2, fpos[i]);
                if (vi >= 0 && vi < w_pls[i].n_vars) var_idx = vi;
                else if (!strncmp(m->lang, "en", 2) && !strcmp(ltoks[i], "a")) var_idx = 1;
                else if (!strncmp(m->lang, "en", 2) && !strcmp(ltoks[i], "the") && i + 1 < ntok && w_pvs[i + 1].n_syls > 0) {
                    uint8_t np = w_pvs[i + 1].syls[0].phs[0];
                    var_idx = ((m->vow_mask >> np) & 1ULL) ? 0 : 1;
                }
                w_pvs[i] = w_pls[i].vars[var_idx];
                v_pvs[i + 1] = w_pvs[i];
            }
            if (debug) {
                fprintf(logf, "  [c-frontend] %-14s %s/%-4s sem=%-8s syn=%-10s var=%d/%d cid=%s\n",
                        rtoks[i], pcat[i], fpos[i], sems[i], syn_name(w_syns[i]), var_idx, w_pls[i].n_vars ? w_pls[i].n_vars : 1, w_cids[i] ? w_cids[i] : "-");
            }
        }
        free(v_strs); free(v_pvs); free(w_pls);

        /* Build all_words with sil boundaries + interior pauses */
        UtterWord *aw = xcalloc((size_t)(ntok * 2 + 4), sizeof(UtterWord));
        int W = 0;
        aw[W++] = (UtterWord){"sil", sil_pv, 11, "OTHER"};
        for (int i = 0; i < ntok; i++) {
            const char *pn = ntoks[i].punct ? punct_name(ntoks[i].punct) : "OTHER";
            aw[W++] = (UtterWord){(char *)ltoks[i], w_pvs[i], w_syns[i], (char *)pn};
            if (i < ntok - 1 && ntoks[i].punct && (!strcmp(pn,"COMMA")||!strcmp(pn,"SEMICOLON")||!strcmp(pn,"COLON")||!strcmp(pn,"EM_DASH"))) {
                aw[W++] = (UtterWord){"sil", sil_pv, 11, (char *)pn};
            }
        }
        const char *end_pn = aw[W - 1].punct;
        aw[W++] = (UtterWord){"sil", sil_pv, 11, (char *)end_pn};

        int32_t *ss = xmalloc((size_t)W * 4), *se = xmalloc((size_t)W * 4);
        int32_t *ps = xmalloc((size_t)W * 16 * 4), *pe = xmalloc((size_t)W * 16 * 4);
        typedef struct { uint8_t phs[16]; int n_phs, stress, wi, pos_w, n_sw; } FSyl;
        typedef struct { uint8_t ph; int si, wi, pos_s, n_ps; } FPh;
        FSyl *fs = xmalloc((size_t)W * 16 * sizeof(FSyl));
        FPh *fp = xmalloc((size_t)W * 64 * sizeof(FPh));
        int S = 0, P = 0;
        for (int wi = 0; wi < W; wi++) {
            ss[wi] = S;
            for (int si = 0; si < aw[wi].pv.n_syls; si++) {
                ps[S] = P;
                const Syl *sy = &aw[wi].pv.syls[si];
                fs[S].n_phs = sy->n_phs; fs[S].stress = sy->stress; fs[S].wi = wi; fs[S].pos_w = si; fs[S].n_sw = aw[wi].pv.n_syls;
                memcpy(fs[S].phs, sy->phs, sy->n_phs);
                for (int pi = 0; pi < sy->n_phs; pi++) fp[P++] = (FPh){sy->phs[pi], S, wi, pi, sy->n_phs};
                pe[S++] = P;
            }
            se[wi] = S;
        }

        int D_ph = m->fam_dims[0], D_sn = m->fam_dims[1], D_sy = m->fam_dims[2], D_wd = m->fam_dims[3];
        float *sx = xcalloc((size_t)D_sn, 4), *wx = xcalloc((size_t)W * D_wd, 4);
        float *yx = xcalloc((size_t)S * D_sy, 4), *px = xcalloc((size_t)P * D_ph, 4);
        int n_phr = 1; for (int wi = 1; wi < W - 1; wi++) if (!strcmp(aw[wi].text, "sil")) n_phr++;
        set_cat_col(&vp, sx, 3, 16, 0, spk->gender ? "male" : "female");
        set_cat_col(&vp, sx, 3, 94, 0, spk->name);
        set_scl_col(&vp, sx, 3, 36, 0, n_phr);

        for (int wi = 0; wi < W; wi++) {
            float *row = wx + (size_t)wi * D_wd;
            for (int c = 0; c < 3; c++) {
                int wj = wi + c;
                if (wj < W) {
                    const char *pp = !strcmp(aw[wj].text,"sil") ? "WORD_IS_SIL" : (wj > 0 && !strcmp(aw[wj-1].text,"sil") ? aw[wj-1].punct : "none");
                    const char *sp_s = !strcmp(aw[wj].text,"sil") ? "WORD_IS_SIL" : (wj+1 < W && !strcmp(aw[wj+1].text,"sil") ? aw[wj+1].punct : "none");
                    if (!set_cat_col(&vp, row, 5, 86, (uint16_t)c, pp)) set_cat_col(&vp, row, 5, 86, (uint16_t)c, "OTHER");
                    if (!set_cat_col(&vp, row, 5, 96, (uint16_t)c, sp_s)) set_cat_col(&vp, row, 5, 96, (uint16_t)c, "OTHER");
                    if (strcmp(aw[wj].text, "sil") != 0) set_cat_col(&vp, row, 5, 112, (uint16_t)c, syn_name(aw[wj].syntax));
                    set_scl_col(&vp, row, 5, 62, (uint16_t)c, aw[wj].pv.n_syls);
                } else set_scl_col(&vp, row, 5, 62, (uint16_t)c, 0);
            }
            int sb = 0, sa = 0, cb = 0, wb = 0, ca = 0, wa = 0, nc = 0, pc = 0;
            for (int k = 1; k < wi; k++) if (!strcmp(aw[k].text, "sil")) sb++;
            for (int k = wi + 1; k < W - 1; k++) if (!strcmp(aw[k].text, "sil")) sa++;
            if (strcmp(aw[wi].text, "sil") != 0) {
                for (int k = wi - 1; k > 0 && strcmp(aw[k].text, "sil") != 0; k--) {
                    wb++; if (!strcmp(syn_name(aw[k].syntax), "CONTENT")) { cb++; if (!pc) pc = wi - k; }
                }
                for (int k = wi + 1; k < W - 1 && strcmp(aw[k].text, "sil") != 0; k++) {
                    wa++; if (!strcmp(syn_name(aw[k].syntax), "CONTENT")) { ca++; if (!nc) nc = k - wi; }
                }
            }
            set_scl_col(&vp, row, 5, 39, 0, cb); set_scl_col(&vp, row, 5, 44, 0, sb); set_scl_col(&vp, row, 5, 49, 0, wb);
            set_scl_col(&vp, row, 5, 52, 0, ca); set_scl_col(&vp, row, 5, 57, 0, sa); set_scl_col(&vp, row, 5, 61, 0, wa);
            set_scl_col(&vp, row, 5, 75, 0, nc); set_scl_col(&vp, row, 5, 77, 0, pc);
        }

        for (int s_i = 0; s_i < S; s_i++) {
            float *row = yx + (size_t)s_i * D_sy;
            for (int c = 0; c < 3; c++) {
                int sj = s_i + c;
                if (sj < S) {
                    if (!(fs[sj].n_phs == 1 && fs[sj].phs[0] == sil_id)) {
                        char stb[16]; snprintf(stb, sizeof(stb), "%d", fs[sj].stress);
                        set_cat_col(&vp, row, 4, 95, (uint16_t)c, stb);
                        for (int k = 0; k < fs[sj].n_phs; k++) {
                            if ((m->vow_mask >> fs[sj].phs[k]) & 1ULL) {
                                set_cat_col(&vp, row, 4, 106, (uint16_t)c, vp.phonemes[fs[sj].phs[k]].sym); break;
                            }
                        }
                    }
                    set_scl_col(&vp, row, 4, 35, (uint16_t)c, fs[sj].n_phs);
                } else set_scl_col(&vp, row, 4, 35, (uint16_t)c, 0);
            }
            int stb = 0, sbc = 0, prs = 0, sta = 0, sac = 0, nxs = 0;
            if (!(fs[s_i].n_phs == 1 && fs[s_i].phs[0] == sil_id)) {
                for (int j = s_i - 1; j > 0 && !(fs[j].n_phs == 1 && fs[j].phs[0] == sil_id); j--) {
                    sbc++; if (fs[j].stress == 101) { stb++; if (!prs) prs = s_i - j; }
                }
                for (int j = s_i + 1; j < S - 1 && !(fs[j].n_phs == 1 && fs[j].phs[0] == sil_id); j++) {
                    sac++; if (fs[j].stress == 101) { sta++; if (!nxs) nxs = j - s_i; }
                }
            }
            set_scl_col(&vp, row, 4, 45, 0, stb); set_scl_col(&vp, row, 4, 46, 0, sbc);
            set_scl_col(&vp, row, 4, 48, 0, (fs[s_i].n_phs == 1 && fs[s_i].phs[0] == sil_id) ? 0 : fs[s_i].pos_w);
            set_scl_col(&vp, row, 4, 58, 0, sta); set_scl_col(&vp, row, 4, 59, 0, sac);
            set_scl_col(&vp, row, 4, 60, 0, (fs[s_i].n_phs == 1 && fs[s_i].phs[0] == sil_id) ? 0 : fs[s_i].n_sw - 1 - fs[s_i].pos_w);
            set_scl_col(&vp, row, 4, 67, 0, nxs); set_scl_col(&vp, row, 4, 71, 0, prs);
        }

        int *w_p0 = xmalloc((size_t)W * 4), *w_p1 = xmalloc((size_t)W * 4);
        for (int wi = 0; wi < W; wi++) { w_p0[wi] = P; w_p1[wi] = -1; }
        for (int pi = 0; pi < P; pi++) {
            if (pi < w_p0[fp[pi].wi]) w_p0[fp[pi].wi] = pi;
            if (pi > w_p1[fp[pi].wi]) w_p1[fp[pi].wi] = pi;
        }
        for (int pi = 0; pi < P; pi++) {
            float *row = px + (size_t)pi * D_ph;
            for (int c = 0; c < 3; c++) {
                int pj = pi + c;
                if (pj < P) {
                    const VpackPhoneme *pm = &vp.phonemes[fp[pj].ph];
                    set_bin_col(&vp, row, 1, 2, (uint16_t)c, (pm->flags >> 2) & 1);
                    set_bin_col(&vp, row, 1, 79, (uint16_t)c, !(pm->flags & 1) && fp[pj].ph != sil_id);
                    set_bin_col(&vp, row, 1, 91, (uint16_t)c, (pm->flags >> 3) & 1);
                    set_bin_col(&vp, row, 1, 92, (uint16_t)c, (pm->flags >> 4) & 1);
                    set_bin_col(&vp, row, 1, 104, (uint16_t)c, (pm->flags >> 1) & 1);
                    set_bin_col(&vp, row, 1, 105, (uint16_t)c, pm->flags & 1);
                    char buf[8];
                    if (pm->f2_21) { snprintf(buf, 8, "%u", pm->f2_21); set_cat_col(&vp, row, 1, 21, (uint16_t)c, buf); }
                    if (pm->f2_29) { snprintf(buf, 8, "%u", pm->f2_29); set_cat_col(&vp, row, 1, 29, (uint16_t)c, buf); }
                    if (pm->f2_31) { snprintf(buf, 8, "%u", pm->f2_31); set_cat_col(&vp, row, 1, 31, (uint16_t)c, buf); }
                    if (pm->f2_84) { snprintf(buf, 8, "%u", pm->f2_84); set_cat_col(&vp, row, 1, 84, (uint16_t)c, buf); }
                    if (pm->f2_85) { snprintf(buf, 8, "%u", pm->f2_85); set_cat_col(&vp, row, 1, 85, (uint16_t)c, buf); }
                    set_cat_col(&vp, row, 1, 32, (uint16_t)c, pm->sym);
                }
            }
            int is_s = (fp[pi].ph == sil_id);
            set_scl_col(&vp, row, 1, 42, 0, is_s ? 0 : fp[pi].pos_s);
            set_scl_col(&vp, row, 1, 43, 0, is_s ? 0 : pi - w_p0[fp[pi].wi]);
            set_scl_col(&vp, row, 1, 55, 0, is_s ? 0 : fp[pi].n_ps - 1 - fp[pi].pos_s);
            set_scl_col(&vp, row, 1, 56, 0, is_s ? 0 : w_p1[fp[pi].wi] - pi);
        }

        int32_t w0_i = 0, w1_i = W;
        float *dovr = xmalloc((size_t)P * 4), *dscl = xmalloc((size_t)P * 4), *sty = xcalloc(256, 4);
        for (int i = 0; i < P; i++) { dovr[i] = -1.0f; dscl[i] = dur_scale; }
        if (P > 0) dovr[P - 1] = 0.35f;

        RTensor feeds[13] = {
            {NULL, &w0_i, 1, {1}, 1, 1}, {NULL, &w1_i, 1, {1}, 1, 1},
            {NULL, ss, W, {W}, 1, 1}, {NULL, se, W, {W}, 1, 1},
            {NULL, ps, S, {S}, 1, 1}, {NULL, pe, S, {S}, 1, 1},
            {sx, NULL, D_sn, {1, 1, D_sn}, 3, 0}, {wx, NULL, W * D_wd, {W, 1, D_wd}, 3, 0},
            {sty, NULL, 256, {1, 1, 256}, 3, 0}, {yx, NULL, S * D_sy, {S, 1, D_sy}, 3, 0},
            {px, NULL, P * D_ph, {P, 1, D_ph}, 3, 0}, {dovr, NULL, P, {P, 1, 1}, 3, 0},
            {dscl, NULL, P, {P, 1, 1}, 3, 0},
        };
        float *frames = NULL, *durs = NULL; int n_frm = 0, n_ph = 0;
        run_graph(&vp, feeds, 13, use_hyb, &frames, &n_frm, &durs, &n_ph);
        float tot_s = 0.0f; for (int i = 0; i < n_ph; i++) tot_s += durs[i];
        fprintf(logf, "Synthesized %d phonemes, %d frames (%.3fs)\n", n_ph, n_frm, tot_s);

        int nsamp = 0;
        float *cy = vocode_frames(frames, n_frm, m, spk->output_gain, pf_beta, m->mute_sil, &nsamp);
        int gap = (si_s + 1 < nsents) ? (int)(m->sr * 0.20f) : 0;
        full_y = xrealloc(full_y, (size_t)(tot_samp + nsamp + gap) * 4);
        memcpy(full_y + tot_samp, cy, (size_t)nsamp * 4);
        if (gap) memset(full_y + tot_samp + nsamp, 0, (size_t)gap * 4);
        tot_samp += nsamp + gap;

        free(cy); free(frames); free(durs);
        free(ss); free(se); free(ps); free(pe); free(fs); free(fp); free(w_p0); free(w_p1);
        free(sx); free(wx); free(yx); free(px); free(dovr); free(dscl); free(sty); free(aw);
        for (int i = 0; i < ntok; i++) { free((void *)rtoks[i]); free((void *)ltoks[i]); free(w_cids[i]); }
        free(rtoks); free(ltoks); free(sems); free(chints); free(pcat); free(fpos); free(w_pvs); free(w_syns); free(w_cids);
    }

    if (tot_samp > 0) {
        if (use_drc && m->drc_type == 2) apply_drc(full_y, tot_samp, spk->output_gain, (float)m->sr);
        float mx = 0.0f;
        for (int i = 0; i < tot_samp; i++) { float a = fabsf(full_y[i]); if (a > mx) mx = a; }
        if (use_norm && mx > 0.0f) {
            float sc = 0.85f / mx; for (int i = 0; i < tot_samp; i++) full_y[i] *= sc;
        } else {
            for (int i = 0; i < tot_samp; i++) {
                float v = full_y[i] / 32768.0f;
                full_y[i] = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
            }
        }
        if (to_stdout) {
            fwrite(full_y, 4, (size_t)tot_samp, stdout); fflush(stdout);
        } else {
            write_wav(out_path, full_y, tot_samp, m->sr);
            fprintf(logf, "Wrote %s (%.2fs, %uHz mono PCM)\n", out_path, (double)tot_samp / m->sr, m->sr);
        }
    }
    free(full_y);
    return 0;
}
