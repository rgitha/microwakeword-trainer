# microWakeWord trainer

Trains a [microWakeWord](https://github.com/OHF-Voice/micro-wake-word) model on GitHub's
free CPU runners, from a phrase you type. No GPU and no local setup needed.

The model works with ESPHome's `micro_wake_word` (the manifest it writes is in ESPHome's
format) and with other microWakeWord runtimes such as
[pymicro-wakeword](https://github.com/OHF-Voice/pymicro-wakeword).

The model is the size and type of the official "Okay Nabu" (mixednet, stride 3), so it
costs about the same CPU.

## Train a model

1. Fork this repository (public, so the runs are free), or use it directly if you have
   write access.
2. Open **Actions → Train wake word → Run workflow** and fill in:
   - **phrase**: the wake word as spoken. A phonetic spelling can give better samples.
   - **model_name**: the file name, e.g. `hangup_nabu`.
   - **wake_word**: the name shown in ESPHome and Home Assistant.
   - **negative_phrases**: similar phrases the model must not accept, separated by `;`
     (other wake words you use, parts of this one).
   - **samples**, **training_steps**: more is usually better and slower.
   - **max_false_accepts_per_hour**: the cutoff is chosen to stay at or below this; if
     no measured cutoff does, the one with the fewest false accepts is used, with a
     warning on the run's page.
   - **smoke_test**: a quick run (100 samples, 300 steps, a small negative set) to check
     that everything works. Its model is not usable.
3. The first run downloads the training data (about 7 GB) and keeps it, converted, in
   the repository's Actions cache; later runs reuse it instead of downloading again.
   GitHub drops cache entries not used for 7 days, so after a longer pause the next run
   downloads once more.
4. A full run takes about an hour (the limit per run is 6 hours). When it finishes,
   download the artifact from the run's page. It contains:
   - `<model_name>.tflite` and `<model_name>.json`: the model and its manifest;
   - `test_results.txt`: false rejections and false accepts per hour at each cutoff;
   - `training.log`, `training_parameters.yaml`.

## Use it in ESPHome

Put the `.tflite` and `.json` files where your configuration can reach them (a folder
next to it, or a repository), then:

```yaml
micro_wake_word:
  models:
    - model: models/hangup_nabu.json
```

If the model fails to load, raise `tensor_arena_size` in the `.json` to the size the
device log asks for. Adjust `probability_cutoff` with `test_results.txt`: higher means
fewer false accepts and more missed wake words.

## How it works

1. Spoken samples of the phrase and of the negative phrases are made with
   [Piper Sample Generator](https://github.com/rhasspy/piper-sample-generator)
   (LibriTTS-R voices).
2. They are mixed with room echo and background noise and music, then turned into
   spectrogram features.
3. microWakeWord trains against these and against hours of general speech and
   background sound (pre-computed features), then tests the streaming model for
   recall and false accepts per hour.

The steps follow microWakeWord's training notebook.

## Licences

This repository: MIT (see LICENSE). microWakeWord: Apache 2.0. Piper Sample Generator:
MIT. The audio and feature datasets downloaded during training have mixed licences and
usage restrictions, so the trained models are for **non-commercial, personal use**.
