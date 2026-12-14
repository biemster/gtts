# `en-us-x-multi` (`en_us_x_embedded_valerian_vocoded`) Architecture Specification

## 1. End-to-End Pipeline Overview

The voice pack (~20.1 MiB across 43 files) implements a two-stage embedded Google TTS system (`VOICE_en_us_x_embedded_valerian_vocoded_20241023_150714672716`) running at **24,000 Hz** with a **5 ms frame shift** (200 Hz frame rate, 120 samples/frame) and **17 selectable speakers** (`hol` default, plus `jmp`, `sfg`, `tfe`, `tme`, `iob`, `iod`, `iof`, `iog`, `ioh`, `ioj`, `iol`, `iom`, `iop`, `tpc`, `tpd`, `tpf`).

```text
Raw Text
  │
  ▼  [Frontend: en_us_x_embedded_valerian_vocoded.pipeline.pb]
  │  SentenceBoundary (sb_model.bin: SBM0/ME00)
  │  -> Rewrite (regexp_rewrite_embedded.pb, punctuation.pb)
  │  -> TextNorm / Verbalizer (OpenFst .far, lettuce_model.fb)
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

## 2. Phonology & `AddSpecification` Feature Layout (`burdock_model.params.pb`)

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

## 3. `burdock_valerian_model.tflite` & Verified Custom Ops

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

## 4. `Vocaine` DSP Vocoder (`[190]` -> 24 kHz PCM)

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

## 5. Vendor Components Not Yet Reversed (Next Target)

1. **Text Frontend (`en_us_x_embedded_valerian_vocoded.pipeline.pb`):**
   - `en_us.hlex.bin` (`TTS0` lexicon), `sb_model.bin` (`SBM0`/`ME00`), `homographs_model_en_us_embedded.bin` (`HCM0`/`ME00`), `variant_selection_model_en_us_embedded.bin` (`VSM0`/`ME00`), `lettuce_model.fb`, `en_morphology` (SAFT), Google-compacted `.far` / `g2p_m3_syls0_stress0_en-US.fst`, `regexp_rewrite_embedded.pb`, `punctuation.pb`, and `universal_carrier_pigeon_model.tflite`.
2. **Minor Phase-1 Parity Items:**
   - `HybridFullyConnected` dynamic per-tensor INT8 input quantization (currently `FLOAT32` matmul; causes `±1` frame differences on ~4 phonemes).
   - `DspEngine::SynthesizeMatched_Ref` high-band noise scaling (`-6 dB` noise floor) & `DynamicRangeCompression`.
   - Exact `word` scalars `word[94, 97, 98]` (currently approximated via content-word counts).
