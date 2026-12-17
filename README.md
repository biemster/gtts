# Standalone Embedded Burdock TTS (`gtts.c` + `gtts.py`)

A zero-dependency C11 engine (`gtts.c`, static `musl` with AVX2+FMA / NEON SIMD) and pure-Python/NumPy reference implementation (`gtts.py`) for Google's embedded Burdock/Valerian voice packs (`en-us-x-multi`, `nl-nl-x-multi`, and compatible 16-op / 20-op packs).

## C11 Engine Build & Usage

```bash
# 1. Compile voice pack + TFLite model into a single 64B-aligned mmap bundle
./analyze_tflite.py googletts/en-us-x-multi/burdock_valerian_model.tflite \
  --export-pack ./googletts/en-us-x-multi ./en_us.vpack

./analyze_tflite.py googletts/nl-nl-x-multi/burdock_valerian_model.tflite \
  --export-dir ./out_nl --export-pack ./googletts/nl-nl-x-multi ./nl_nl.vpack

# 2. Build zero-dependency native C11 binary (or LDFLAGS="-static" with musl)
make

# 3. Synthesize English or Dutch to WAV / ALSA FLOAT_LE 24 kHz mono PCM
./gtts en_us.vpack --text 'Dr. Smith paid $12.50 on 12/16/2026 at 4:09 pm for 3/4 kg of coffee in Chapter IV! Will he house the 23 guests?' --out c_out.wav
./gtts nl_nl.vpack --text 'Hallo wereld! Hoe gaat het met de koffie op 16-12-2026 om 16:09 voor €12,50?' --out c_nl.wav
./gtts en_us.vpack --text 'Hello world' --speaker tpd --stdout | aplay -r24000 -fFLOAT_LE -c1
```

---

## Python Reference (`gtts.py`)

A zero-TensorFlow, pack-driven reference implementation of Google's embedded `en-us-x-multi` (`en_us_x_embedded_valerian_vocoded`) TTS engine, featuring:
- **Pack-Driven Configuration (`PackConfig`)**: Dynamically loads speaker genders/gains (`VoiceParams`), `TRIM_START` (`SilenceModificationStream`), frame/DSP constants (`burdock_frame_config.pb`, `engine_config_*.pb`), TFLite tensor bindings (`chive_model_fused.pb`), and declarative linguistic feature offsets (`burdock_model.params.pb`) directly from the pack.
- **Stage D (Text Normalization & Verbalizer)**: Native `SBM0` (`sb_model.bin`) multi-sentence splitter, `punctuation.pb` + `regexp_rewrite_embedded.pb` context-aware regex rewrites, `roman_numeral_android.far` + `roman_numeral_contexts.pb`, `lettuce_model.fb`, and semiotic classification + verbalization (`verbalize_embedded_android.far`, `en_verbalize_spec.pb`, `en_us_pronounce.far`) for numbers, currency, dates, times, measurements, fractions, decimals, ordinals, phone numbers, URLs/emails, and abbreviations—without `espeak-ng`.
- **Stage C (POS Tagging & Rule-Based Homograph Disambiguation)**: Native `en_morphology` (`SAFT` `MemoryImage`: 7 quantized embedding tables + 2-layer MLP predicting 53 `(POS, fPOS)` tags), non-geo `disambiguation_rules_en_us.pb` matchers (`SubPhrase`, `SemClass`, `Word`, `SentenceBoundary`, `ProperNoun`, `CaseSensitive`, `POSCategory`, `POSTag`, `TextREPattern`, `Default`), `mapping_grammar_en.far` (`[LSEQ]`), and `HCM0` (`T:<fPOS>`).
- **Stage A/B (Lexicon, OOV G2P, Acoustic Engine & DSP Vocoder)**: `en_us.hlex.bin` (`Hamlex`), `VSM0` (`SYNTAX-TAG:<fPOS>` + `variant_overrides_en_us.pb`), `affixes_en_us_android.far`, `g2p_m3_syls0_stress0_en-US.fst` + `MaxOnsetSyllabifier` + `DefaultStresser`, exact 84-op NumPy `burdock_valerian_model.tflite` with `HybridFullyConnected` dynamic INT8 quantization, and `Vocaine`-aligned 24 kHz MCEP/BAP DSP vocoder (`-6 dB` unvoiced attenuation + `AdaptiveDynamicRangeCompression`).

For full model internals and binary schemas, see [`architecture.md`](architecture.md).

## Requirements

- Python 3.10+
- `numpy`
- Extracted `en-us-x-multi/` voice pack and `out_burdock/` (`graph.json`, `weights.bin`)

## Quick Usage

```bash
# End-to-end Stage D + Stage C + Stage A/B synthesis with full frontend trace
./gtts.py en-us-x-multi out_burdock \
  --text 'Dr. Smith paid $12.50 on 12/16/2026 at 4:09 pm for 3/4 kg of coffee in Chapter IV! Will he house the 23 guests?' \
  --debug-frontend \
  --out test_cd.wav

# Stream raw FLOAT_LE 24 kHz mono PCM to ALSA
./gtts.py en-us-x-multi out_burdock \
  --text 'the quick brown fox jumps over a lazy dog while reading several technical documents' \
  --speaker tpd \
  --stdout | aplay -r24000 -fFLOAT_LE -c1

# Direct X-SAMPA input (words separated by '|', syllables by '.', "'" = primary stress)
./gtts.py en-us-x-multi out_burdock \
  --xsampa "'h @ . l oU | 'w @` l d" \
  --out custom.wav
```

## CLI Parameters

| Flag | Default | Description |
|---|---|---|
| `pack_dir` | *(positional)* | Path to `en-us-x-multi/` voice pack directory |
| `burdock_dir` | *(positional)* | Path to exported `out_burdock/` (`graph.json`, `weights.bin`) |
| `--text` | `"hello world"` | Input English text |
| `--xsampa` | `None` | Bypass text frontend with explicit Google X-SAMPA syllables |
| `--speaker` | *(pack default)* | Speaker ID from `VoiceParams` (`hol`, `jmp`, `sfg`, `tfe`, `tme`, `iob`..`iop`, `tpc`..`tpf`) |
| `--dur-scale` | `1.0` | Speaking rate multiplier (`<1.0` faster, `>1.0` slower) |
| `--coarse-mode` | `"cosine"` | `COARSE_CODING` radial kernel (`cosine`, `gaussian`, `triangular`) |
| `--coarse-radius` | `2.0` | `COARSE_CODING` kernel support radius |
| `--lstm-order` | `"ifoc"` | `FUSED_SEQ_LSTM` gate order |
| `--pf-beta` | *(pack default)* | Override MCEP postfilter boost factor (`engine_config` `0.221581`) |
| `--bap-scale` | `1.0` | Multiplier for the 7 linear band aperiodicities |
| `--vuv-thresh` | `0.0` | Voicing (`VUV`) decision threshold |
| `--no-hybrid-quant` | `False` | Disable `HybridFullyConnected` dynamic INT8 quantization |
| `--no-drc` | `False` | Disable `AdaptiveDynamicRangeCompression` |
| `--no-normalize` | `False` | Disable peak normalization (output 16-bit Vocaine scale) |
| `--no-mute-silences` | `False` | Disable attenuation of unvoiced low-energy silence frames |
| `--no-sb-split` | `False` | Disable `SBM0` multi-sentence splitting |
| `--no-affix` | `False` | Disable `affixes_en_us_android.far` suffix rules |
| `--no-g2p` | `False` | Disable native `g2p_m3_syls0_stress0_en-US.fst` for OOV words |
| `--no-stage-cd` | `False` | Bypass Stage C (`en_morphology`/`DisambiguationRules`) and Stage D (`TextNorm`/`Verbalizer`) |
| `--allow-espeak` | `False` | Allow `espeak-ng` fallback for unmapped foreign tokens |
| `--debug-frontend` | `False` | Print SAFT POS, semiotic class, rules, `HCM0`/`VSM0`, and OOV resolutions |
| `--inspect-frames` | `False` | Print per-frame `c0..c2`, `bap`, `f0_Hz`, `vuv`, and F1/F2 peaks |
| `--stdout` | `False` | Write raw `FLOAT_LE` mono PCM to stdout instead of WAV |
| `--out` | `phase0_out.wav` | Output WAV path |
