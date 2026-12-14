# Phase 0 Pure-Python/NumPy Burdock TTS (`gtts.py`)

A zero-TensorFlow reference implementation of Google's embedded `en-us-x-multi` (`en_us_x_embedded_valerian_vocoded`) TTS acoustic pipeline, native `en_us.hlex.bin` (`Hamlex`) lexicon decoder, and `Vocaine`-aligned MCEP/BAP DSP vocoder.

For full model internals, tensor specs, and reverse-engineering status, see [`architecture.md`](architecture.md).

## Requirements

- Python 3.10+
- `numpy`
- Optional: `espeak-ng` (fallback only for OOV tokens absent from `en_us.hlex.bin`; otherwise pass `--xsampa`)
- Extracted `en-us-x-multi/` voice pack and `out_burdock/` (`graph.json`, `weights.bin`)

## Quick Usage

```bash
# Write 24 kHz mono WAV (uses native en_us.hlex.bin lexicon automatically)
./gtts.py en-us-x-multi out_burdock \
  --text "good morning this is a test of the speech engine" \
  --speaker hol \
  --inspect-frames \
  --out output.wav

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
| `pack_dir` | *(positional)* | Path to `en-us-x-multi/` (`en_us.hlex.bin`, `backend_pipeline.textproto`, `en_us_phonology.pb`, `burdock_model.params.pb`) |
| `burdock_dir` | *(positional)* | Path to exported `out_burdock/` (`graph.json`, `weights.bin`) |
| `--text` | `"hello world"` | Input English text (resolved via built-in `en_us.hlex.bin` Hamlex decoder; `MINI_DICT`/`espeak-ng` fallback for OOV) |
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
| `--inspect-frames` | `False` | Print per-frame `c0..c2`, `bap`, `f0_Hz`, `vuv`, and F1/F2 peaks |
| `--stdout` | `False` | Output raw `FLOAT_LE` 24kHz mono PCM to stdout instead of WAV |
| `--out` | `phase0_out.wav` | Output WAV path |
