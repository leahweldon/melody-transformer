"""Writes site/melodies.json for the listening page from the saved runs.

    python scripts/build_site.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from melody_transformer.analysis import copied_fraction, distinct_ratio, phrase_index  # noqa: E402
from melody_transformer.data import load_corpus, melodies, tune_split  # noqa: E402

GROUPS = {
    "12keys": "Held-out run · trained on every tune in 12 keys",
    "original": "Held-out run · trained on the tunes as provided",
    "reproduction": "Reproduction of the original setup",
}


def main():
    corpus = load_corpus()
    split = tune_split(corpus.text)
    indexes = {"heldout": phrase_index(split.train_text), "reproduction": phrase_index(corpus.train_text)}

    def stats(tokens, index):
        return {"distinct": round(distinct_ratio(tokens) or 0, 2), "copied": round(copied_fraction(tokens, index) or 0, 2)}

    real = [m for m in melodies(split.val_text) if 140 <= len(m) <= 400]
    real = real[::5][:6]  # one key of each of six different tunes
    items = [{"id": f"real-{i}", "group": "real", "tokens": m, **stats(m, indexes["heldout"])}
             for i, m in enumerate(real)]

    for m in json.loads((ROOT / "results/heldout/melodies.json").read_text()):
        g = m["training_data"]
        items.append({"id": f"{g}-{m['model']}-{m['temperature']}-{m['index']}", "group": g, "model": m["model"],
                      "temperature": m["temperature"], "tokens": m["tokens"], "ended": len(m["tokens"]) < 600,
                      **stats(m["tokens"], indexes["heldout"])})
    for m in json.loads((ROOT / "results/reproduction/melodies.json").read_text()):
        items.append({"id": f"reproduction-{m['model']}-{m['temperature']}-{m['index']}", "group": "reproduction",
                      "model": m["model"], "temperature": m["temperature"], "tokens": m["tokens"],
                      "ended": len(m["tokens"]) < 600, **stats(m["tokens"], indexes["reproduction"])})

    summary = json.loads((ROOT / "results/summary.json").read_text())
    condition = "12keys" if "12keys" in summary["best_training_data"].values() else "original"

    def pick(model):
        pool = [x for x in items if x["group"] == condition and x.get("model") == model
                and x["temperature"] == 1.0 and 96 <= len(x["tokens"]) < 600]
        pool = pool or [x for x in items if x.get("model") == model]
        return max(pool, key=lambda x: distinct_ratio(x["tokens"]) or 0)["id"]

    data = {"groups": GROUPS, "default_group": condition, "real_distinct": summary["held_out_tunes"]["distinct_8"],
            "featured": [items[0]["id"], pick("baseline"), pick("extended")], "melodies": items}
    out = ROOT / "site" / "melodies.json"
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{len(items)} melodies → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
