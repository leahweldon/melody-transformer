"""The numbers quoted in the README, recomputed from the saved run logs."""

import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parent.parent / "results"


def log(run, model):
    return json.loads((RESULTS / run / "training.json").read_text())["models"][model]["log"]


def best(run, model):
    return min(log(run, model), key=lambda e: e["val"])


def test_reproduction_overfits_halfway_through_training():
    b, e = best("reproduction", "baseline"), best("reproduction", "extended")
    assert (b["step"], round(b["val"], 3)) == (2250, 1.121)
    assert (e["step"], round(e["val"], 3)) == (2750, 1.104)
    assert round(log("reproduction", "baseline")[-1]["val"], 2) == 1.50
    assert round(log("reproduction", "extended")[-1]["val"], 2) == 1.42


def test_reproduction_generated_48_melodies():
    melodies = json.loads((RESULTS / "reproduction" / "melodies.json").read_text())
    assert len(melodies) == 48
    assert all(set(m["tokens"]) <= set("CcDdEFfGgAaBR") for m in melodies)


def heldout(name):
    return json.loads((RESULTS / "heldout" / "training.json").read_text())["models"][name]


def test_held_out_best_validation_losses():
    expected = {"original/baseline": (2250, 1.137), "original/extended": (3000, 1.116),
                "12keys/baseline": (3750, 1.086), "12keys/extended": (4750, 1.077)}
    for name, (step, val) in expected.items():
        m = heldout(name)
        best = min(m["log"], key=lambda e: e["val"])
        assert (best["step"], round(best["val"], 3)) == (step, val)
        assert m["best_step"] == step


def test_twelve_keys_beats_the_tunes_as_provided_on_new_tunes():
    for model, improvement in (("baseline", 4.5), ("extended", 3.4)):
        before = min(e["val"] for e in heldout(f"original/{model}")["log"])
        after = min(e["val"] for e in heldout(f"12keys/{model}")["log"])
        assert round(100 * (before - after) / before, 1) == improvement


def test_without_twelve_keys_validation_loss_climbs_back():
    for model, final in (("baseline", 1.53), ("extended", 1.44)):
        log = heldout(f"original/{model}")["log"]
        assert round(log[-1]["val"], 2) == final
    for model, final in (("baseline", 1.10), ("extended", 1.09)):
        assert round(heldout(f"12keys/{model}")["log"][-1]["val"], 2) == final


def test_held_out_run_generated_96_melodies():
    melodies = json.loads((RESULTS / "heldout" / "melodies.json").read_text())
    assert len(melodies) == 96
    assert {(m["training_data"], m["model"]) for m in melodies} == {
        ("original", "baseline"), ("original", "extended"), ("12keys", "baseline"), ("12keys", "extended")}
    assert all(set(m["tokens"]) <= set("CcDdEFfGgAaBR") for m in melodies)


def test_summary_matches_the_melodies():
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert summary["held_out_tunes"]["distinct_8"] == 0.389
    t1 = summary["heldout"]
    assert (t1["12keys/baseline"]["1.0"]["distinct_8"], t1["12keys/extended"]["1.0"]["distinct_8"]) == (0.351, 0.453)
    assert t1["12keys/baseline"]["1.0"]["copied_16"] < 0.05 and t1["12keys/extended"]["1.0"]["copied_16"] < 0.05
