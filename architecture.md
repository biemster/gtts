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
  │  -> Lexicon + Homograph/Variant MaxEnt (en_us.hlex.bin: TTS0, HCM0, VSM0)
  │  -> OOV G2P + Syllabifier + Stresser (g2p_m3_syls0_stress0_en-US.fst, en_us_phonology.pb)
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
  - Both `MARISA_BINARY_TAIL` (`tail_end.size > 0`, used in `en_us.hlex.bin`) and `MARISA_TEXT_TAIL` (`tail_end.size == 0`, NUL-terminated strings in `tail_buf`, used in `SBM0`/`HCM0`/`VSM0`) are supported.
- **Root Table Fields:**
  - `field 0 / 1`: `"en"` / `"US"`.
  - `field 2` (`@0x31d774`, `EntryListMap`):
    - `f0` (`@0x342f18`, `1,697,816 B`): `Words` `marisa::Trie` (`653,376` terminal keys, depths `0..3`).
    - `f1` (`@0x33e714`, `18,427 B`): varint/bitmask-packed entry payloads (`mask` bits: `0=EntryReference` two varints, `2=WordLabels` sentinel-bit varint32 array `v >> 1` ending on `v & 1`, `3=Syntax` 1 byte, `4=LanguageOfOrigin` 1 byte, `5=PhrasePronunciations`).
      - **Alias entries:** A single-varint slice is an entry-ID alias into another word's `EntryListMap` metadata (e.g., `house` `wid=99408` aliases `use` `wid=4499` `['nou'], ['vrb']`, `cursed` aliases `live`, `lead` aliases `axes`), while `ShrunkArray` still maps `word_id -> pron_id` directly.
      - **Homograph alignment:** Sequential non-phrase sub-entries (`!(mask & 32)`) align 1-to-1 with `0x00`-separated pronunciation lists in `Prons` (e.g., `a` has sub-entries `['determiner'], ['es-fr-la'], ['letter']`; `august` has `<unlabeled>, ['adj'], ['nam']`). `GetCanonicalWordId` (`0x1234a60`) splits `<word>_<label>` from the right on `'_'` and matches `WordLabels`.
    - `f2` (`@0x31d784`, `135,045 B`): `ListOffsets` (`elias_fano::Decoder`, `ver=3, flags=1, size=653,377, universe=18,427, low_bits=0`, `offset[i] = select1(i) - i`).
  - `field 3` (`@0x6b88`, `TtsLexiconPronunciationListDataFb` -> `PronunciationListDecoder`):
    - `f0` (`@0x181a60`, `1,686,792 B`): `Prons` `marisa::Trie` (`522,700` terminal keys, depths `0..4`).
    - `f1` (`@0x18195c`, `SmallStringVectorFb`): `59` `uint16` offsets + `116 B` UTF-8 string buffer defining **58 pronunciation symbols**: `['.', 'sil', '@-', 'n', ..., 'D']` (stress encoded directly in vowels via `"` = primary `101`, `%` = secondary `102`, `-` = unstressed `100`).
    - `f2` (`@0x6ba0`, `ShrunkArrayFb`): inline `16 B` `ShrunkArrayHeader` (`width3=19`, `is_shared=0`) + `1,551,768 B` 19-bit packed array (`653,376` slots) mapping `word_id -> pron_id` (`522,700` = sentinel/none).
    - **Pronunciation Byte Encoding:** `0x00` = list/homograph separator, `0x01` = variant separator, `0x03` = syllable boundary, `0x04` = `sil`, `b >= 4` = `syms[b - 3]`.
  - `field 4` (`@0x18fc`, `SparseIntToIntMapFb`), `field 5` (`@0x90`, `WordLabels` `marisa::Trie`, `457` keys), `field 6` (`LanguageOfOrigin`), `field 7` (`58`).

---

## 3. MaxEnt Classifiers (`SBM0`, `HCM0`, `VSM0` + Nested `ME00`)

All three MaxEnt models wrap a nested `ME00` (`MaxEntClassifierData`) FlatBuffer behind a model-specific `f0_config` table:
- `ME00.f0`: `MARISA_TEXT_TAIL` `marisa::Trie` mapping query strings -> `model_id` (`1` in `SBM0`, `445` in `HCM0`, `141` in `VSM0`).
- `ME00.f1`: `Vector<SingleModelData>`:
  - `f0`: `Vector<string>` class labels (`len == 1` returns `classes[0]` immediately).
  - `f1`: `mecari::FeatureIndexerData`:
    - `f0`: `elias_fano::Decoder` array of sorted **32-bit feature fingerprints** (`LowerBound` + `IteratorAt`).
    - `f1`: `encoding_type` (`1` = raw `float32[]` with 1-slot `WeightsTable`, `2` = `uint8[]` into 256-entry `float32` codebook, `3` = `uint16[]` into 65536-entry `float32` codebook; all 587 models in `SBM0`/`HCM0`/`VSM0` use `f1=1` with a 10-byte vtable omitting `f3`).
    - `f2`: `WeightsTable` (`f0: float32[]`, optional `f1: uint8[]|uint16[]`).
    - `f3`: `hash_type` (`0` = `farmhashmk::Hash32` `@0x6f2ff0`, `1` = `xxhash_XXH32(seed=0)`, `2` = `xxhash_XXH3_64bits` low 32 bits).
- **Key Formatting & Scoring (`MaxEntClassifierFeatureKey` @ `0xb96820`, `SingleModelClassifier::Classify` @ `0xb96e80`):**
  - Feature parts `(name, value)` serialize as `f"{name}:{value}"` joined with `"_"` (e.g. `WL2:the_WL1:quick`).
  - Binary (`n_classes == 2`): bias key `""` + joined feature keys; returns `classes[0]` if `dot > 0.0`, else `classes[1]`.
  - Multiclass (`n_classes >= 3`): prefixes `f"{c}:"` to bias and every feature key; returns `argmax_c dot(w, x_c)`.
- **Homograph Disambiguation (`HCM0`, `homographs_model_en_us_embedded.bin`):**
  - Config (`default_lang="en"`, `use_context=1`, `use_focus_cap=1`, `use_focus_pos=1`): extracts 7 context unigrams/bigrams (`WL1`, `WL2`, `WL2_WL1`, `WR1`, `WR2`, `WR1_WR2`, `WL1_WR1`), `GetCapitalizationFromUTF8String` (`C:first`, `C:upper`, `C:mixed`), and `T` (focus POS), returning labels like `house_vrb`, `a_determiner`, `august_nam`.
- **Variant Selection (`VSM0`, `variant_selection_model_en_us_embedded.bin` + `variant_overrides_en_us.pb`):**
  - Config (`use_syl_ctx=1`, `use_syntax=1`, `use_word_ctx=1`, `use_s_start=1`, `use_s_end=1`): extracts `SYLLABLE-L1`/`SYLLABLE-R1` (when `len(phones) >= 3`), `PHONEME-L1`/`PHONEME-R1`, `PHONEME-L1-VOWEL`/`PHONEME-R1-VOWEL` (`yes`/`no`), `S-START:yes`, `S-END:yes`, `SYNTAX-TAG`, `WORD-L1`/`WORD-R1`, outputting `en-US.0` vs `en-US.1` (alongside 48 deterministic rules in `variant_overrides_en_us.pb`).
- **Sentence Boundary Splitting (`SBM0`, `sb_model.bin`):**
  - Single `"model1"` (`['sentence', 'not-sentence']`, `6,492` hashed features, `window=40` chars, `bias = -5.2075`).
  - Forces splits on double newlines (`\n\n`), generates candidates after terminal punctuation (`IsTerminal` `UCHAR_TERMINAL_PUNCTUATION` + ellipses `.`, `!`, `?`, `…`) + optional closers + whitespace, and scores `punctuation`, `punctuation_last`, `left_context`, `right_context`, `left_context_type` / `right_context_type` (`TokenType_Name`: `initialism`, `number`, `all_caps`, `titlecase`, `lowercase`, `mixedcase`, `nocase`) plus 3 cross-features `(left_type, right_type)`, `(left_type, punct, right_type)`, and `(left_ctx, punct, right_type)`.

---

## 4. OOV G2P, Syllabification & Stress (`SplitCompactor<Float16>`, `MaxOnsetSyllabifier`, `DefaultStresser`)

- **`SplitCompactor<Float16>` (`g2p_m3_syls0_stress0_en-US.fst`, `694,160 B`; `affixes_en_us_android.far`, `36,782 B` `STList` of 18 FSTs):**
  - `STList` `.far` framing (`0x7eb2f35c`, `ver=1`): entries `(int32 klen, key, FST)` followed by `[offset_0..N-1 (uint64), N (uint64)]` footer; FSTs with `flags=4` (`align16`) align `AlignInput(16)` relative to the **file offset** (`base_offset + p`), matching `std::istream::tellg()` inside `STListReader`.
  - `g2p_m3_syls0_stress0_en-US.fst`: `13,674` states, `145,674` arcs, `flags=3`, `56` grapheme `isymbols` + `41` phoneme `osymbols` (`<epsilon>` + 40 X-SAMPA speech phonemes, no syllable breaks or stress marks).
- **Morphological Suffix Affix Splitting (`AffixWordSplitterData` + `AffixComponentPronounce`):**
  - `affixes_params_en_us.pb` defines 17 English suffix rules (`'s`, `s`, `es`, `ing`, `in'`, `ed`, `er`, `est`, `ly`, `'ll`, `'`) across 9 rule types (`UNVOICED_WORD`, `VOICED_WORD`, `WORD_IN_S`, `VOICED_NOUN`, `WORD_IN_SE`, `UNVOICED_VERB`, `VERB_IN_T`, `VOICED_VERB`, `ADJECTIVE`).
  - `affixes_en_us_android.far` stores 9 `<TYPE>_SPELLING` / `<TYPE>_PRON` byte-level transducer pairs normalizing stem mutations (`i->y`, `ie->y`, consonant un-doubling `bb..rr`) and gating allomorphs (`-s/-z/-@.z`, `-t/-d/-@.d`) against `Hamlex`-formatted vowel-stressed base pronunciations.
  - `SplitCompactor::Read` (`0xad8d90`, magic `0x4796b2b78b0d308f`, version `1`):
    1. `EliasFanoArray` (`0x16d557f502ee3699`, `AlignInput(16)`): `state_arc_offsets` (`ver=3, flags=1, size=13675, universe=145674, low_bits=3`).
    2. `ComponentMajorArcStore` (`0x9e5b8df1c6648fb9`): `ShrunkDataAndReader` arrays for `ilabel`, optional `olabel`, optional `weight` (IEEE-754 `Binary16` -> `float32`), optional `nextstate`.
    3. `BitVectorArcTypeStore` (`0x4d8f865b47ca9d59`) + `ShrunkDataAndReader` `nextstate`: if `bitmap.bit(a) == 1`, `nextstate = BitmapIndex::Rank1(a) + 1` (exclusive rank1); else `nextstate_sr.get(a - rank1(a))`.
    4. `FinalWeightStore` (`0x98e81451b76657c4`): `EliasFanoArray` of final states + optional `Binary16` `ShrunkDataAndReader` weights.
  - **`ShrunkArray::Reader` (`0x1261270..0x12619a0`):** Supports both `is_shared == 0` (fixed-width bit-packed) and `is_shared == 1` (128-element 5-word blocks with 2-bit variable-width selectors splitting `[0..31]` downward and `[32..63]` upward around a midpoint bit offset, plus downward-packed shared dictionaries).
- **OOV Decoding Pipeline (`en_us_phonology.pb`, `2,196 B`):**
  - `PhonotacticGrammarCompiler` (`0xa316a0`): compiles `onsets` (`field 7`/`9`), `nuclei` (`field 18`), and `codas` (`field 8`/`10`) into a syllable loop DFA; `G2pFstDecoder` splits UTF-8 codepoints (with Hangul decomposition `0xAC00..0xD7A3` in `NormalizeGraphemes` `@0xad48f0`), composes the lowercased grapheme input FSA with `g2p_fst` and the phonotactic DFA via Dijkstra shortest-path.
  - `MaxOnsetSyllabifier` (`0xaf4670`): scans right-to-left, consuming `LegalCoda` consonants, setting vowel nucleus, maximizing `LegalOnset` consonants (absorbing initial leftover consonants into syllable 0), with `Legalize` epenthetic `default_vowel` (`field 6 = 'eI'`) fallback.
  - `DefaultStresser` (`0x9f7a10..0x9faf50`): applies `PrimaryStressFromRanges` on reversed `field 22` suffix patterns (`-3` antepenultimate `-cy/-ty/-phy/-gy/-al/-ate`; `-2` penultimate `-ic/-ics/-tion/-tions`), falling back to `DefaultPrimaryStressPosition = 1` (first unreduced stressable vowel), `LegalizeFirstVowel`, and assigning `101` (primary), `100` (`@`/`@`` reduced), `102` (secondary).

---

## 5. Phonology & `AddSpecification` Feature Layout (`burdock_model.params.pb`)

- **Phoneme Set (`en_us_phonology.pb`):** 40 speech phonemes + `sil` = **41 symbols** (Google X-SAMPA).
- **Verified Feature Column Ordering Rule (from live tensor dump & `burdock_model.params.pb`):**
  1. `Field 1 (9=0)` binary flags sorted by `field 13`
  2. `Field 2` categoricals sorted by `field 13`
  3. `Field 1 (9=1)` scalars at the tail, encoded as **`sigmoid(integer_value)`** (`0.5` for `0`, `0.7311` for `1`, etc.).
- **Verified Lookahead Context Window `(0, 1, 2)`:** `ctx=0` is current (`t`), `ctx=1` is next (`t+1`), `ctx=2` is next+1 (`t+2`), grouped contiguously inside each feature.

| Tensor | Stream | Dim `D` | Verified Layout |
|---|---|---:|---|
| `[6]` | Sentence (`12:3`) | **147** | `0..1` gender, `2..30` speaker, `31..145` intent tags (`f13=125`), `146` `sigmoid(NUM_PHRASES_IN_SENTENCE)` (`f13=36`) |
| `[14]` | Word (`12:5`) | **105** | `0` flag (`13:247`), `1..39` pre-punct (`13:86`), `40..78` post-punct (`13:96`), `79..93` `WordTypeImpl` (`13:112`), `94..104` 11 phrase-scoped `sigmoid` scalars (`f13=39,44,49,52,57,61,62×3,75,77`) |
| `[27]` | Syllable (`12:4`) | **68** | `0..8` stress (`13:95`), `9..56` vowel (`13:106`), `57..67` 11 phrase-scoped `sigmoid` scalars (`n_phones(t..t+2)`, `f13=45,46,48,58,59,60,67,71`) |
| `[61]` | Phoneme (`12:1`) | **223** | `0..17` flags (`lax, cons, round, schwa, voiced, vowel` × 3), `18..35` `ph_21`, `36..44` `ph_29`, `45..59` `ph_31`, `60..182` `ph_32`, `183..203` `ph_84`, `204..218` `ph_85`, `219..222` `sigmoid([pos_in_syl, pos_in_word, rem_in_syl, rem_in_word])` |
| `[22]` | Style latent | **256** | Zeros in standard synthesis |
| `[0..5]` | Hierarchy | `[1]`/`[W]`/`[S]` | `INT32` start/end index spans |
| `[91],[92]` | Dur controls | `[P, 1, 1]` | `[91]` `-1.0` (no override) or `0.35s` on end `sil`; `[92]` `1.0` scale |

- **Verified `LexiconProto.Entry.Syntax` (`0..16`) & `PunctuationName` (`0x663740`):**
  - `IsContent(syntax)` (`0x1356a60`): `syntax >= 16 || ((0x30fd >> syntax) & 1)`; non-content values (`FUNCTION=1`, `FUNCTION_NR=8`, `FUNCTION_AR=9`, `FOREIGN_FUNCTION_AR=10`, `LETTER=14`) map directly to the 5-slot `word[79..93]` one-hot via `WordTypeImpl` (`0x65fb60`).
  - `PunctuationName`: maps `:`/`COMMA`/`"`/`ELLIPSIS`/`EM_DASH`/`EXCLAIMATIONMARK`/`PERIOD`/`QUESTIONMARK`/`SEMICOLON`/`SINGLEQUOTE`/`WORD_IS_SIL`/`none`/`OTHER`; interior pauses insert `"sil"` words (counted by `NumPrecedingSilencesInSentence` / `NumSucceedingSilencesInSentence` excluding boundary silences) and phrase-scoped word/syllable counters break at `"sil"`.
  - `punctuation.pb` (`294 B`): normalizes 14 zero-width/bidi formatters to empty and maps smart quotes, typographic hyphens/dashes, and fraction slash (`⁄`) before tokenization.

---

## 6. `burdock_valerian_model.tflite` & Verified Custom Ops

All 84 ops and 191 tensors are straight-line (no control flow), with 37 symmetric single-scale `INT8` weights (`zero_point=0`) and `FLOAT32` activations/biases.

- **`COARSE_CODING` (`CoarseCodeBatch(L, k, out)` @ `0x942630`):**
  - `pos = 0.0` if `L == 1` else `i / (L - 1)` for `i in 0..L-1`.
  - `diff = pos * (k - 1) - j`; for `|diff| < 2.0`, `0.5 * (1.0 + cos(pi * diff / 2.0))`, else `0.0`.
- **`FUSED_SEQ_LSTM` (`0x93a160..0x93be60`):**
  - Gate order is **`ifoc`** (`q0=i (sig), q1=f (sig), q2=o (sig), q3=g (tanh)`).
  - Ops #37, #76, #77 apply `proj_w [P, C]` after `o * tanh(c)`.
  - **Dynamic `HybridFullyConnected` (`0x93d560`):** All 10 `FUSED_SEQ_LSTM` (`w_i`, `w_r`, `proj_w`), 8 `FULLY_CONNECTED`, and 3 `UNIDIRECTIONAL_SEQUENCE_RNN` ops dynamically quantize each activation row via `PortableAsymmetricQuantizeFloats` (`0xffb970`, range `[min(0, x_min), max(0, x_max)] / 255.0`, error-minimized `zero_point` in `[-128, 127]`) and execute `INT8 × INT8 -> INT32` matmul with `-input_zp * row_sums` via `MatrixBatchVectorMultiplyAccumulate` (`0xffc1a0`).
- **`MODIFY_AND_ROUND_DURATIONS` (`0x9429d0`):**
  - Residual-accumulating `roundf(max(res + eff, dt) / dt)` (`dt = 0.005s`), returning `[94]` phone sec, `[95]` phone frames (`INT32`), `[96]` syl sec, `[97]` syl frames (`INT32`).
- **`UNIDIRECTIONAL_SEQUENCE_RNN` (ops #54, #57, #78):** Linear (`FusedActivationFunction = 0`) AR smoothers.

---

## 7. `Vocaine` DSP Vocoder (`[190]` -> 24 kHz PCM)

Frame vector `[F, 1, 49]` channels: `0..39` MCEP, `40..46` 7-band linear BAP, `47` `ln(F0)` (`Hz`), `48` `VUV` (centered around **`0.0`**, `[-1.1, +1.1]`).
Disassembly of `Vocaine` (`0x6953b0`, `0x692280`, `0x692540`, `0x692790`, `0x68b8e0`, `0x690310`) verified:
- **Frequency Warping (`MelFrequencyWarper::Initialize` @ `0x6953b0`):**
  - Branches at `sr > 22050.0 Hz`: for `24,000 Hz`, ignores `alpha = 0.46` in `burdock_frame_config.pb` and uses **`FrequencyScaleType::MEL (1)`**:
    `w_tilde(f) = pi * ln(1 + f / 700) / ln(1 + (sr / 2) / 700)`.
- **MCEP & Postfilter (`SampleMcepSpectraAtHarmonicFrequenciesAndPostFilter` @ `0x692540`):**
  - `log_H_pre = c[0] + c[1]*cos(w_tilde) + sum_{k=2}^{39} c[k]*cos(k*w_tilde)`
  - `log_H_pf  = c[0] + c[1]*cos(w_tilde) + (1 + 0.221581) * sum_{k=2}^{39} c[k]*cos(k*w_tilde)`
  - Scaled by RMS energy ratio `sqrt(sum exp(pre)^2 / sum exp(pf)^2)`.
- **Unvoiced Attenuation (`SpectralSampler` @ `0x69211f`) & `AdaptiveDynamicRangeCompression` (`0x695e50`, `0x695f90`):**
  - `engine_config_en_us_x_embedded_valerian_vocoded.pb` sets `maximum_voiced_frequency = 7000 Hz`, `postfilter = 0.221581`, unvoiced spectral gain `f5 = -6 dB` (`10^(-6/20) = 0.5011872` applied when `f0 == 0`), and `drc_type = 2` (`ADAPTIVE`).
  - `AdaptiveDynamicRangeCompression` interpolates speaker `output_gain` over `kTargetGain=[1..5]` $\rightarrow$ `kKneeThreshold=[-8, -8, -8.5, -9, -10] dBFS` (16-bit scale `32767`), applies 7:1 log-domain compression (`slope = -6/7`, 1 ms attack, 15 ms release), and clamps output to `[-32767, +32767]`.

---

## 8. Vendor Components Not Yet Reversed (Next Targets)

1. **Stage C — POS Tagging & Rule-Based Homograph Disambiguation:**
   - `en_morphology` (`2,753,822 B` SAFT `Memory image`) POS/morphosyntactic tagger (`AnalyzeMorphologySaftPortable`) -> supplies POS tags (`T` / `SYNTAX-TAG`) for `HCM0`, `VSM0`, and non-lexicon words.
   - `disambiguation_rules_en_us.pb` (`317,058 B`) + `mapping_grammar_en.far` (`863 B`) + `AmbiguityClassifier` non-ML rule matchers (`TextREPatternMatcher`, `POSCategoryMatcher`, `POSTagMatcher`, etc.).
2. **Stage D — Text Normalization & Verbalizer (Numbers, Dates, Abbreviations, Symbols):**
   - `regexp_rewrite_embedded.pb` (`5,040 B` full rule execution; unit/month/basic regex rules).
   - `lettuce_model.fb` (`1,935,664 B`), `lettuce_classify_embedded_us_generated_android.far` (`2,923,593 B`, uses `grm_split_compact_ilabel_lookahead` + `SplitCompactor`), `verbalize_embedded_android.far` (`2,342,559 B`), `roman_numeral_android.far` (`5,112 B`), `en_us_pronounce.far` (`5,040 B`). *(Note: `universal_carrier_pigeon_model.tflite` is only for foreign/loanword transliteration.)*
3. **Unified Phase 1+2 Port (Next Session):**
   - Zero-dependency static C11 engine (`musl` / `zig cc`) with NEON/AVX2 SIMD for `amd64` and `aarch64`, validated directly against `gtts.py`.
