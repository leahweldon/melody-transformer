# Melody Transformer

**Two small decoder-only Transformers that write melodies one note at a time, evaluated on tunes they have never seen.**

[![CI](https://github.com/leahweldon/melody-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/leahweldon/melody-transformer/actions/workflows/ci.yml)
[![Listen](https://img.shields.io/badge/listen-in%20your%20browser-a5452f)](https://leahweldon.github.io/melody-transformer/)
![Python](https://img.shields.io/badge/Python-3.12-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c)

**[Listen to the melodies →](https://leahweldon.github.io/melody-transformer/)** Real held-out tunes next to what each model wrote, with a piano roll and playback in the browser.

[![Piano rolls of a held-out tune and two generated melodies](docs/figures/piano-rolls.png)](https://leahweldon.github.io/melody-transformer/)

This started as my final project for **CSU44061 Machine Learning** at Trinity College Dublin (2024–25), where I adapted a character-level GPT to symbolic melodies and scaled it from 10.7M to 25.4M parameters. For this repository I retrained both models from scratch on Kaggle GPUs and looked more closely at how they are evaluated:

1. **Reproduction.** Retraining with the original scripts' setup reproduces the baseline's reported validation loss (1.50, against 1.56 in the report). Both models reach their lowest validation loss about halfway through training, then start to overfit.
2. **The original split leaks.** The corpus is **365 tunes, each written out in 5 keys**. Splitting the file at the 90% mark, as the scripts do, leaves another key of **148 of the 149 validation melodies** in the training set. So that validation loss partly measures recall of tunes already seen.
3. **Held-out tunes.** I re-split by tune, holding out 36 tunes in all their keys, and trained both models twice: on the tunes as provided, and on every training tune transposed into all 12 keys.

## Results on held-out tunes

![Validation loss on held-out tunes, with and without 12-key transposition](docs/figures/heldout-curves.png)

| Model | Training data | Best validation loss | At step | Validation loss at step 5,000 |
|---|---|---:|---:|---:|
| Baseline · 10.7M | Tunes as provided | 1.137 | 2,250 | 1.53 |
| Baseline · 10.7M | **All 12 keys** | **1.086** | 3,750 | **1.10** |
| Extended · 25.4M | Tunes as provided | 1.116 | 3,000 | 1.44 |
| Extended · 25.4M | **All 12 keys** | **1.077** | 4,750 | **1.09** |

- **Transposing into all 12 keys helps on new tunes.** It lowers the best validation loss by 4.5% for the baseline and 3.4% for the extended model.
- **It also stops the overfitting.** Without it, validation loss climbs back to 1.53 and 1.44 by the end of training while training loss keeps falling. With it, validation loss stays flat at about 1.1.
- **The extended model is best overall** (1.077). The larger model gains less from the extra keys, but still finishes ahead.

### What the models write

![Distinct 8-note phrases against sampling temperature](docs/figures/temperature.png)

At low temperatures, both models settle into short loops. At 1.2 they wander. At temperature 1.0, the 12-key models repeat phrases about as often as real tunes do: a median of 0.35 and 0.45 distinct 8-note phrases, against 0.39 for the held-out tunes. They copy little: 4% or less of their 16-note phrases appear anywhere in the training tunes, in any key. [`results/summary.json`](results/summary.json) has the full breakdown for every model and temperature.

These are six melodies per point, so treat the trends rather than individual values as the result.

## How it works

Each melody is a line of text, and each character is one step: a pitch class in a single octave (`C c D d E F f G g A a B`, lower case for sharps) or `R` for a rest. With a newline between melodies, that's a vocabulary of 14 tokens. The model is a GPT trained to predict the next token. To write a melody, it starts from a newline and samples one token at a time until it ends the melody with another newline.

| | Baseline | Extended |
|---|---:|---:|
| Layers × heads | 6 × 6 | 8 × 8 |
| Embedding size | 384 | 512 |
| Feed-forward activation | ReLU | GELU |
| Dropout | 0.2 | 0.3 |
| Learning rate | 3e-4 | 2e-4 |
| Parameters | 10,749,710 | 25,353,230 |

Both train for 5,000 steps with AdamW on random 256-token windows, in batches of 64. The architecture is adapted from Andrej Karpathy's GPT lecture code (see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)).

## Generating melodies

The trained models are on [Hugging Face](https://huggingface.co/weldonl/melody-transformer) and the [Releases](https://github.com/leahweldon/melody-transformer/releases) page.

```bash
pip install torch mido
python -m melody_transformer.sample 12keys-extended.pt --temperature 1.0 --count 3 --midi out/
```

This prints each melody and writes a `.mid` file for it. Sampling runs fine on a CPU.

## Reproducing the results

Both training runs are Kaggle notebooks, and each finishes in one session on a free T4 GPU:

| Notebook | What it does | Saved results |
|---|---|---|
| [`01-reproduction.ipynb`](notebooks/01-reproduction.ipynb) | Both models with the original scripts' data split | [`results/reproduction/`](results/reproduction) |
| [`02-held-out-tunes.ipynb`](notebooks/02-held-out-tunes.ipynb) | Tune-level split; both models on 5 keys and on 12 keys | [`results/heldout/`](results/heldout) |

The melody data is embedded in the notebooks, so they run without any uploads. The figures, the summary and the listening page's data are rebuilt from the saved results:

```bash
python scripts/make_figures.py
python scripts/build_site.py
```

## Tests

```bash
pip install -r requirements.txt
pytest
```

32 tests run in about 20 seconds on a CPU:

- **The model** ([`test_model.py`](tests/test_model.py)):
  - the parameter counts match the report;
  - the package's model is the same network as the submitted scripts (identical outputs from identical weights);
  - attention never looks at later notes;
  - an untrained model starts at the loss of a uniform guess, and a few training steps reduce it.
- **The data** ([`test_data.py`](tests/test_data.py)):
  - the corpus is 365 tunes × 5 keys, and the scripts' split leaks 148 of 149 validation tunes;
  - the tune-level split holds out whole tunes and matches the Kaggle run exactly;
  - transposition is exact and reversible.
- **The results** ([`test_results.py`](tests/test_results.py)). Every number in this README is recomputed from the saved run logs.
- **Sampling, MIDI and analysis** ([`test_sampling_and_midi.py`](tests/test_sampling_and_midi.py), [`test_analysis.py`](tests/test_analysis.py)). Checkpoints load, MIDI timing is right, and copying is detected in any key.

CI runs the tests on every push, checks that the summary and listening data match the saved results, and deploys the listening page to GitHub Pages.

## Project structure

```text
melody_transformer/   # model, data and tune split, sampling, MIDI, analysis
original/             # the submitted scripts, the generated melody and the MIDI converter
notebooks/            # the two Kaggle training runs
results/              # training logs and generated melodies from both runs, plus summary.json
scripts/              # rebuild the figures and the listening page's data
site/                 # the listening page (GitHub Pages)
tests/                # pytest suite
data/                 # the course's melody corpus
docs/                 # figures and the original project report
```

The [original report](docs/Final-Project-Report.pdf) and [scripts](original/) are kept as submitted, apart from the scripts' data path. The project is also part of my [College repository](https://github.com/leahweldon/College/tree/main/College/Year-4/CSU44061%20-%20Machine-Learning).

## Credits and licence

- The GPT architecture is adapted from [Andrej Karpathy's lecture code](https://github.com/karpathy/ng-video-lecture) (MIT), as provided by Giovanni Di Liberto for CSU44061.
- The melody corpus was provided by the course and derives from the [BiMMuDa](https://github.com/madelinehamilton/BiMMuDa) dataset.
- See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for both.

My code is released under the [MIT licence](LICENSE). The corpus and course materials aren't covered by it.
