from dataclasses import asdict, replace

import mido
import torch

from melody_transformer.midi import to_events, write_midi
from melody_transformer.model import BASELINE, GPTLanguageModel
from melody_transformer.sample import load_checkpoint, sample_melody


def test_melodies_use_only_notes_and_rests(corpus):
    torch.manual_seed(0)
    model = GPTLanguageModel(replace(BASELINE, n_embd=32, n_head=4, n_layer=1, block_size=64)).eval()
    melody = sample_melody(model, corpus.chars, temperature=1.0, max_tokens=50,
                           generator=torch.Generator().manual_seed(0))
    assert 0 < len(melody) <= 50
    assert set(melody) <= set("CcDdEFfGgAaBR")


def test_checkpoints_saved_by_the_notebooks_load(tmp_path, corpus):
    cfg = replace(BASELINE, n_embd=32, n_head=4, n_layer=1, block_size=64)
    model = GPTLanguageModel(cfg)
    torch.save({"config": {**asdict(cfg), "eval_interval": 250, "eval_iters": 100},
                "vocab": corpus.chars,
                "state_dict": {k: v.half() for k, v in model.state_dict().items()}},
               tmp_path / "tiny.pt")
    loaded, chars = load_checkpoint(tmp_path / "tiny.pt")
    assert chars == corpus.chars
    assert loaded.num_parameters() == model.num_parameters()


def test_notes_and_rests_become_timed_events():
    assert to_events("CRE\nB") == [(60, 0), (64, 2), (71, 3)]


def test_midi_file_has_one_note_per_note_token(tmp_path):
    write_midi("CDRE", tmp_path / "m.mid")
    msgs = [m for m in mido.MidiFile(tmp_path / "m.mid").tracks[0] if m.type == "note_on"]
    assert [m.note for m in msgs] == [60, 62, 64]
    assert [m.time for m in msgs] == [0, 0, 480]  # the rest delays the third note by one step
