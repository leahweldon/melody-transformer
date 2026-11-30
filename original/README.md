# The submitted scripts

These are the scripts from my CSU44061 final project (Trinity College Dublin, 2024–25), kept as
submitted. The only change is the data path, which now points at `../data/`.

| File | What it does |
|---|---|
| [`Part1Task1.py`](Part1Task1.py) | Baseline: the course GPT (6 layers, 384-dim, 6 heads) retargeted to the 14-token melody alphabet |
| [`Part1Task2.py`](Part1Task2.py) | Extended model: 8 layers, 512-dim, 8 heads, GELU, more dropout, lower learning rate |
| [`text2midi.py`](text2midi.py) | Converts generated tokens to a MIDI file |
| [`outputs/`](outputs) | The melody generated for the submission, as text and MIDI |

Run them from this folder with `python Part1Task1.py` (a GPU is strongly recommended). The
[report](../docs/Final-Project-Report.pdf) has the full write-up. The rest of the repository
builds on these scripts: [`melody_transformer/`](../melody_transformer) puts both models behind
one config, and [`tests/test_model.py`](../tests/test_model.py) checks that it is exactly the
same network.
