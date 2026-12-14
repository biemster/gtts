# `en-us-x-multi` (`en_us_x_embedded_valerian_vocoded`) Architecture Specification

## 1. End-to-End Pipeline Overview

The voice pack (~20.1 MiB across 43 files) implements a two-stage embedded Google TTS system (`VOICE_en_us_x_embedded_valerian_vocoded_20241023_150714672716`) running at **24,000 Hz** with a **5 ms frame shift** (200 Hz frame rate, 120 samples/frame) and **17 selectable speakers** (`hol` default, plus `jmp`, `sfg`, `tfe`, `tme`, `iob`, `iod`, `iof`, `iog`, `ioh`, `ioj`, `iol`, `iom`, `iop`, `tpc`, `tpd`, `tpf`).

```text
Raw Text
  │
  ▼  [Frontend: en_us_x_embedded_valerian_vocoded.pipeline.pb]
  │  SentenceBoundary (sb_model.bin: SBM0/ME00)
  │  -> Rewrite (regexp_rewrite_embedded.pb, punctuation.pb)
  │  -> TextNorm / Verbalizer (OpenFst .far, lettuce_model.fb, en_morphology)
  │  -> Lexicon + Disambiguation (en_us.hlex.bin: TTS0, HCM0/VSM0, g2p_*.fst)
  │  -> OOV Loanwords (universal_carrier_pigeon_model.tflite)
  │
  ▼  [Linguistic Encoder: lstm_add_specification]
  │  AddSpecificationStream (burdock_model.params.pb + en_us_phonology.pb)
  │  Produces 13 time-major tensors (Sentence, Word, Syllable, Phoneme + boundaries)
  │
  ▼  [Acoustic & Prosody Model: chive_inference_stream]
  │  burdock_valerian_model.tflite (84 ops, 1.69 MiB weights, INT8 symmetric)
  │  Outputs [F, 1, 49] acoustic frames + [P, 1, 1] rounded durations
  │
  ▼  [Post-processing & DSP Vocoder]
  │  SilenceModificationStream (TRIM_START 0.015s = 3 frames)
  │  -> VocodingStream (Vocaine DSP: MCEP[40] + BAP[7] + logF0 + VUV)
  │  -> Speaker output_gain scaling
  ▼
24 kHz PCM Audio
```

---

## 2. Reversed Text Frontend: `en_us.hlex.bin` (`HamlexTtsLexiconDataFb`)

`en_us.hlex.bin` (`5,117,744 B`, FlatBuffer magic `TTS0`, root `0x1c`, vtable `@0x08` with 8 fields) is completely decoded and integrated in pure Python inside `gtts.py`:

- **Embedded `marisa::Trie` (`LoudsTrie`) Format:**
  - Standard `s-yata/marisa-trie` binary framing (`"We love Marisa.\0"`, `louds`/`term`/`link` `BitVector`s with `12 B` `RankIndex`, `bases`, `FlatVector` `extras`, `Tail`, recursive `next_trie_` levels using `ReverseKey` so `depth=0` is reversed on restore while `depth >= 1` is already forward leaf-to-root, `12 B` `Cache`, `num_l1`, `cfg`).
- **Root Table Fields:**
  - `field 0 / 1`: `"en"` / `"US"`.
  - `field 2` (`@0x31d774`, `EntryListMap`):
    - `f0` (`@0x342f18`, `1,697,816 B`): `Words` `marisa::Trie` (`653,376` terminal keys, depths `0..3`).
    - `f1` (`@0x33e714`, `18,427 B`): varint/bitmask-packed entry payloads (`mask` bits: `0=EntryReference` two varints, `2=WordLabels` sentinel-bit varint32 array, `3=Syntax` 1 byte, `4=LanguageOfOrigin` 1 byte, `5=PhrasePronunciations`; single-varint slice is an entry-ID alias). Multiple sub-entries can pack sequentially inside one offset span.
    - `f2` (`@0x31d784`, `135,045 B`): `ListOffsets` (`elias_fano::Decoder`, 9-byte `Options` header `03 01 c1 f0 27 fb 8f 01 00` -> `size=653,377`, `universe=18,427`, `low_bits=0`, `high_bits` `83,976 B`, `select1` `51,060 B`; `offset[i] = select1(i) - i`).
  - `field 3` (`@0x6b88`, `TtsLexiconPronunciationListDataFb` -> `PronunciationListDecoder`):
    - `f0` (`@0x181a60`, `1,686,792 B`): `Prons` `marisa::Trie` (`522,700` terminal keys, depths `0..4`).
    - `f1` (`@0x18195c`, `SmallStringVectorFb`): `59` `uint16` offsets + `116 B` UTF-8 string buffer defining **58 pronunciation symbols**: `['.', 'sil', '@-', 'n', ..., 'D']` (stress encoded directly in vowels via `"` = primary `101`, `%` = secondary `102`, `-` = unstressed `100`).
    - `f2` (`@0x6ba0`, `ShrunkArrayFb`): inline `16 B` `ShrunkArrayHeader` at `+0x04` (`width3=19`, `is_shared=0`) + `1,551,768 B` 19-bit packed array (`653,376` slots) mapping `word_id -> pron_id` (`522,700` = sentinel/none).
    - **Pronunciation Byte Encoding (`SymbolFinderVisitor` + `SymbolDecoderVisitor`):**
      - `0x00`: separates pronunciation lists (homographs, e.g. `read` -> `r\ E" d` | `r\ i:" d`)
      - `0x01`: separates pronunciation variants within a list (e.g. `the` -> `D i:"` vs `D @-`, `a` -> `eI"` vs `@-`)
      - `0x03`: syllable boundary (`syms[0] == '.'`)
      - `0x04`: `sil` (`syms[1]`)
      - `b >= 4`: `syms[b - 3]` (`add $0xfd`)
  - `field 4` (`@0x18fc`, `SparseIntToIntMapFb`): `f0` (`@0x4ecc`, `7,331 B` Elias-Fano keys) + `f1` (`@0x1908`, `ShrunkArrayFb` `width3=20`, `is_shared=0`, `13,736 B` values).
  - `field 5` (`@0x90`, `6,248 B`): `WordLabels` `marisa::Trie` (`457` keys, `tail=1,532 B`).
  - `field 6` (`@0x40`): `LanguageOfOrigin` `SmallStringVectorFb` (`de, el, es, fil, fr, hi, it, ms, nb, nl, pl, pt, sv`).
  - `field 7`: scalar `58`.

---

## 3. Phonology & `AddSpecification` Feature Layout (`burdock_model.params.pb`)

- **Phoneme Set (`en_us_phonology.pb`):** 40 speech phonemes + `sil` = **41 symbols** (Google X-SAMPA).
- **Verified Feature Column Ordering Rule (from live tensor dump & `burdock_model.params.pb`):**
  1. `Field 1 (9=0)` binary flags sorted by `field 13`
  2. `Field 2` categoricals sorted by `field 13`
  3. `Field 1 (9=1)` scalars at the tail, encoded as **`sigmoid(integer_value)`** (`0.5` for `0`, `0.7311` for `1`, etc.).
- **Verified Lookahead Context Window `(0, 1, 2)`:** `ctx=0` is current (`t`), `ctx=1` is next (`t+1`), `ctx=2` is next+1 (`t+2`), grouped contiguously inside each feature.

| Tensor | Stream | Dim `D` | Verified Layout |
|---|---|---:|---|
| `[6]` | Sentence (`12:3`) | **147** | `0..1` gender, `2..30` speaker, `31..145` intent tags, `146` `sigmoid(n_sentences)` |
| `[14]` | Word (`12:5`) | **105** | `0` flag (`13:247`), `1..39` pre-punct (`13:86`), `40..78` post-punct (`13:96`), `79..93` POS (`13:112`), `94..104` 11 `sigmoid` scalars |
| `[27]` | Syllable (`12:4`) | **68** | `0..8` stress (`13:95`), `9..56` vowel (`13:106`), `57..67` 11 `sigmoid` scalars (`n_phones(t..t+2)`, stress/word pos) |
| `[61]` | Phoneme (`12:1`) | **223** | `0..17` flags (`lax, cons, round, schwa, voiced, vowel` × 3), `18..35` `ph_21`, `36..44` `ph_29`, `45..59` `ph_31`, `60..182` `ph_32`, `183..203` `ph_84`, `204..218` `ph_85`, `219..222` `sigmoid([pos_in_syl, pos_in_word, rem_in_syl, rem_in_word])` |
| `[22]` | Style latent | **256** | Zeros in standard synthesis |
| `[0..5]` | Hierarchy | `[1]`/`[W]`/`[S]` | `INT32` start/end index spans |
| `[91],[92]` | Dur controls | `[P, 1, 1]` | `[91]` `-1.0` (no override) or `0.35s` on end `sil`; `[92]` `1.0` scale |

---

## 4. `burdock_valerian_model.tflite` & Verified Custom Ops

All 84 ops and 191 tensors are straight-line (no control flow), with 37 symmetric single-scale `INT8` weights (`zero_point=0`) and `FLOAT32` activations/biases.

- **`COARSE_CODING` (`CoarseCodeBatch(L, k, out)` @ `0x942630`):**
  - `pos = 0.0` if `L == 1` else `i / (L - 1)` for `i in 0..L-1`.
  - `diff = pos * (k - 1) - j`; for `|diff| < 2.0`, `0.5 * (1.0 + cos(pi * diff / 2.0))`, else `0.0`.
- **`FUSED_SEQ_LSTM` (`0x93a160..0x93be60`):**
  - Gate order is **`ifoc`** (`q0=i (sig), q1=f (sig), q2=o (sig), q3=g (tanh)`).
  - Ops #37, #76, #77 apply `proj_w [P, C]` after `o * tanh(c)`.
  - Vendor uses `HybridFullyConnected` (dynamic INT8 input quantization); `FLOAT32` matmul matches to `rmse = 0.0024` (`logF0`) and `0.0236` (`[190]`).
- **`MODIFY_AND_ROUND_DURATIONS` (`0x9429d0`):**
  - Residual-accumulating `roundf(max(res + eff, dt) / dt)` (`dt = 0.005s`), returning `[94]` phone sec, `[95]` phone frames (`INT32`), `[96]` syl sec, `[97]` syl frames (`INT32`).
- **`UNIDIRECTIONAL_SEQUENCE_RNN` (ops #54, #57, #78):** Linear (`FusedActivationFunction = 0`) AR smoothers.

---

## 5. `Vocaine` DSP Vocoder (`[190]` -> 24 kHz PCM)

Frame vector `[F, 1, 49]` channels: `0..39` MCEP, `40..46` 7-band linear BAP, `47` `ln(F0)` (`Hz`), `48` `VUV` (centered around **`0.0`**, `[-1.1, +1.1]`).
Disassembly of `Vocaine` (`0x6953b0`, `0x692280`, `0x692540`, `0x692790`, `0x68b8e0`, `0x690310`) verified:
- **Frequency Warping (`MelFrequencyWarper::Initialize` @ `0x6953b0`):**
  - Branches at `sr > 22050.0 Hz`: for `24,000 Hz`, ignores `alpha = 0.46` in `burdock_frame_config.pb` and uses **`FrequencyScaleType::MEL (1)`**:
    `w_tilde(f) = pi * ln(1 + f / 700) / ln(1 + (sr / 2) / 700)`.
- **MCEP & Postfilter (`SampleMcepSpectraAtHarmonicFrequenciesAndPostFilter` @ `0x692540`):**
  - `log_H_pre = c[0] + c[1]*cos(w_tilde) + sum_{k=2}^{39} c[k]*cos(k*w_tilde)`
  - `log_H_pf  = c[0] + c[1]*cos(w_tilde) + (1 + 0.221581) * sum_{k=2}^{39} c[k]*cos(k*w_tilde)`
  - Scaled by RMS energy ratio `sqrt(sum exp(pre)^2 / sum exp(pf)^2)`.
- **Harmonic + Aperiodic Synthesis (`ProcessVoiced` + `DspEngine::SynthesizePeriod`):**
  - Voiced harmonics sampled at `k * f0` up to `maximum_voiced_frequency = 7000 Hz`, mixed with `±pi * ap` phase dispersion and noise above `7000 Hz` / on unvoiced frames.
  - Phase 0 matches `hol.wav` within `~1.3–2.8 dB` across `0–3500 Hz` (`[20.4, 16.3, 4.5, -5.3]` vs `[21.7, 19.1, 4.7, -4.0] dB`).

---

## 6. Vendor Components Not Yet Reversed (Next Targets)

1. **Remaining Text Frontend (`en_us_x_embedded_valerian_vocoded.pipeline.pb`):**
   - **MaxEnt Classifiers (`ME00` + `marisa::Trie`):** `sb_model.bin` (`48,704 B`, `SBM0`), `homographs_model_en_us_embedded.bin` (`398,448 B`, `HCM0`) + `disambiguation_rules_en_us.pb` (`317,058 B`), `variant_selection_model_en_us_embedded.bin` (`221,608 B`, `VSM0`) + `variant_overrides_en_us.pb` (`1,525 B`).
   - **OOV Pronunciation & Syllabification/Stress:** `g2p_m3_syls0_stress0_en-US.fst` (`694,160 B`, `split_compactor_standard_flt16_weight_comp_tropical`), `affixes_en_us_android.far` (`36,782 B`), `DefaultStresser`, `MaxOnsetSyllabifier`.
   - **Text Normalization / Verbalization / POS:** `regexp_rewrite_embedded.pb`, `punctuation.pb`, `lettuce_model.fb` (`1,935,664 B`), `lettuce_classify_embedded_us_generated_android.far` (`2,923,593 B`), `verbalize_embedded_android.far` (`2,342,559 B`), `roman_numeral_android.far`, `en_morphology` (`2,753,822 B` SAFT), `en_us_pronounce.far`, `universal_carrier_pigeon_model.tflite` (optional multilingual loanwords).
2. **Minor Phase-1/2 Parity Items:**
   - `HybridFullyConnected` dynamic per-tensor INT8 input quantization (currently `FLOAT32` matmul; causes `±1` frame differences on ~4 phonemes).
   - `DspEngine::SynthesizeMatched_Ref` high-band noise floor (`-6 dB`) & `DynamicRangeCompression`.
   - Exact `word` scalars `word[94, 97, 98]` (currently approximated via content-word counts) and full `Syntax` -> POS mapping.
3. **Phase 1 & Phase 2 Ports:**
   - Reference C11 port validated bit-for-bit against `gtts.py` / `libchrometts.so`.
   - Zero-dependency static C11 engine (`musl` / `zig cc`) with NEON/AVX2 SIMD for `amd64` and `aarch64`.
