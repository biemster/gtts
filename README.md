# Phase 0 Pure-Python/NumPy Burdock TTS (`gtts.py`)

A zero-TensorFlow reference implementation of Google's embedded `en-us-x-multi` (`en_us_x_embedded_valerian_vocoded`) TTS engine, featuring:
- Native `en_us.hlex.bin` (`Hamlex`) lexicon decoder (`653,376` entries)
- Native `HCM0` MaxEnt homograph disambiguation (`445` homographs) & `VSM0` pronunciation variant selection (`141` words + `variant_overrides_en_us.pb`)
- Native OOV G2P via `g2p_m3_syls0_stress0_en-US.fst` (`SplitCompactor<Float16>`) + `MaxOnsetSyllabifier` + `DefaultStresser` (`en_us_phonology.pb`)
- Exact 84-op NumPy execution of `burdock_valerian_model.tflite` and `Vocaine`-aligned 24 kHz MCEP/BAP DSP vocoder

For full model internals, binary schemas, and reverse-engineering status, see [`architecture.md`](architecture.md).

## Requirements

- Python 3.10+
- `numpy`
- Optional: `espeak-ng` (last-resort fallback only if `g2p_m3_syls0_stress0_en-US.fst` is missing or a token contains unmapped symbols; otherwise pass `--xsampa`)
- Extracted `en-us-x-multi/` voice pack and `out_burdock/` (`graph.json`, `weights.bin`)

## Quick Usage

```bash
# Write 24 kHz mono WAV (uses native Hamlex + HCM0 + VSM0 + G2P FST automatically)
./gtts.py en-us-x-multi out_burdock \
  --text "good morning this is a test of the speech engine" \
  --speaker hol \
  --inspect-frames \
  --out output.wav

# Homographs, variants, and OOV words with frontend trace
./gtts.py en-us-x-multi out_burdock \
  --text "they will house the guests in the house while testing hyperquantization" \
  --debug-frontend \
  --out homograph_oov.wav

# Stream raw FLOAT_LE 24 kHz mono PCM to ALSA
./gtts.py en-us-x-multi out_burdock \
  --text "the quick brown fox jumps over a lazy dog while reading several technical documents" \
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
| `pack_dir` | *(positional)* | Path to `en-us-x-multi/` (`en_us.hlex.bin`, `homographs_model_en_us_embedded.bin`, `variant_selection_model_en_us_embedded.bin`, `variant_overrides_en_us.pb`, `g2p_m3_syls0_stress0_en-US.fst`, `en_us_phonology.pb`, `burdock_model.params.pb`, `backend_pipeline.textproto`) |
| `burdock_dir` | *(positional)* | Path to exported `out_burdock/` (`graph.json`, `weights.bin`) |
| `--text` | `"hello world"` | Input English text (resolved via Hamlex + `HCM0`/`VSM0` + native `g2p` FST for OOV) |
| `--xsampa` | `None` | Bypass text frontend with explicit Google X-SAMPA syllables |
| `--speaker` | `"hol"` | Speaker ID (`hol`, `jmp`, `sfg`, `tfe`, `tme`, `iob`..`iop`, `tpc`..`tpf`) |
| `--dur-scale` | `1.0` | Speaking rate multiplier (`<1.0` faster, `>1.0` slower) |
| `--coarse-mode` | `"cosine"` | `COARSE_CODING` radial kernel (`cosine`, `gaussian`, `triangular`) |
| `--coarse-radius` | `2.0` | `COARSE_CODING` kernel support radius (`2.0` matches `CoarseCodeBatch`) |
| `--lstm-order` | `"ifoc"` | `FUSED_SEQ_LSTM` gate order (`ifoc` verified in `libchrometts.so`) |
| `--pf-beta` | `0.221581` | MCEP postfilter boost factor on `c[2..39]` (`engine_config` `field 5.11`) |
| `--bap-scale` | `1.0` | Multiplier for the 7 linear band aperiodicities |
| `--vuv-thresh` | `0.0` | Voicing (`VUV`) decision threshold |
| `--no-mute-silences` | `False` | Disable attenuation of unvoiced low-energy silence frames |
| `--no-g2p` | `False` | Disable native `g2p_m3_syls0_stress0_en-US.fst` for OOV words |
| `--debug-frontend` | `False` | Print homograph (`HCM0`), variant (`VSM0`), and OOV (`g2p_fst`) resolutions |
| `--inspect-frames` | `False` | Print per-frame `c0..c2`, `bap`, `f0_Hz`, `vuv`, and F1/F2 peaks |
| `--stdout` | `False` | Output raw `FLOAT_LE` 24kHz mono PCM to stdout instead of WAV |
| `--out` | `phase0_out.wav` | Output WAV path |
