"""Draws the README figures and writes results/summary.json from the saved runs.

    python scripts/make_figures.py
"""

import json
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from melody_transformer.analysis import distinct_ratio, summarise  # noqa: E402
from melody_transformer.data import NOTES, load_corpus, melodies, tune_split  # noqa: E402

FIG = ROOT / "docs" / "figures"
BG, PANEL, INK, MUTED, RULE = "#f4f0e6", "#fbf8f1", "#1c1b19", "#7d7566", "#cdc5b3"
COLOUR = {"baseline": "#3f5e73", "extended": "#a5452f"}
plt.rcParams.update({
    "font.family": "DejaVu Serif", "text.color": INK, "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": BG, "figure.facecolor": BG,
})


def load(run):
    return json.loads((ROOT / "results" / run / "training.json").read_text())


def kicker(fig, text, title):
    fig.text(0.045, 0.94, text, fontsize=9.5, family="DejaVu Sans Mono", color="#7a4a1f", weight="bold")
    fig.text(0.045, 0.875, title, fontsize=14)


def curves(ax, log, colour, label_best=True, above=False, **style):
    steps = [e["step"] for e in log]
    ax.plot(steps, [e["val"] for e in log], lw=2.3, color=colour, **style)
    ax.plot(steps, [e["train"] for e in log], lw=1.1, ls=(0, (4, 3)), color=colour, **style)
    b = min(log, key=lambda e: e["val"])
    ax.plot(b["step"], b["val"], "o", ms=7, color=colour, mec=BG, mew=1.5, zorder=5)
    if label_best:
        ax.annotate(f"{b['val']:.3f}", (b["step"], b["val"]), xytext=(0, 9 if above else -17), textcoords="offset points",
                    ha="center", fontsize=9.5, color=colour)


def style_axes(axes, ylim):
    for ax in axes:
        ax.set_xlabel("training step")
        ax.set_ylim(*ylim)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("cross-entropy (nats per token)")


def reproduction_curves():
    run = load("reproduction")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.77, bottom=0.13, wspace=0.08)
    kicker(fig, "REPRODUCTION · THE ORIGINAL SCRIPTS' SETUP",
           "Validation loss bottoms out halfway through training, then rises")
    for ax, model in zip(axes, ("baseline", "extended")):
        curves(ax, run["models"][model]["log"], COLOUR[model])
        ax.set_title(f"{model.capitalize()} · {run['models'][model]['parameters'] / 1e6:.1f}M parameters",
                     loc="left", fontsize=12, pad=8)
    style_axes(axes, (0.35, 2.0))
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], color=INK, lw=2.3, label="validation"),
                            Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 3)), label="training")],
                   frameon=False, fontsize=9.5, loc="upper right")
    fig.savefig(FIG / "reproduction-curves.png", dpi=120)


def heldout_curves():
    run = load("heldout")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.77, bottom=0.13, wspace=0.08)
    kicker(fig, "HELD-OUT TUNES · 36 TUNES NEVER SEEN IN TRAINING",
           "Validation loss on new tunes, with and without 12-key transposition")
    for ax, model in zip(axes, ("baseline", "extended")):
        curves(ax, run["models"][f"original/{model}"]["log"], MUTED, above=True)
        curves(ax, run["models"][f"12keys/{model}"]["log"], COLOUR[model])
        ax.set_title(f"{model.capitalize()} · {run['models'][f'original/{model}']['parameters'] / 1e6:.1f}M parameters",
                     loc="left", fontsize=12, pad=8)
    lo = min(e["train"] for m in run["models"].values() for e in m["log"])
    style_axes(axes, (max(0.0, lo - 0.1), 2.0))
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[
        Line2D([], [], color=MUTED, lw=2.3, label="tunes as provided (5 keys)"),
        Line2D([], [], color=INK, lw=2.3, label="every tune in 12 keys"),
        Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 3)), label="dashed: training loss"),
    ], frameon=False, fontsize=9.5, loc="upper right")
    fig.savefig(FIG / "heldout-curves.png", dpi=120)


def temperature_figure(summary, real_distinct, condition):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.14)
    kicker(fig, "SAMPLING TEMPERATURE · 6 MELODIES PER POINT",
           "How often generated melodies repeat themselves, against real melodies")
    temps = [0.7, 0.9, 1.0, 1.2]
    for model in ("baseline", "extended"):
        ys = [summary["heldout"][f"{condition}/{model}"][str(t)]["distinct_8"] for t in temps]
        ax.plot(temps, ys, "o-", color=COLOUR[model], lw=2, ms=6, label=model)
    ax.axhline(real_distinct, color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(0.705, real_distinct + 0.02, f"real melodies ({real_distinct:.2f})", fontsize=9, color=INK)
    ax.set_xticks(temps)
    ax.set_xlabel("sampling temperature")
    ax.set_ylabel("distinct 8-note phrases")
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.92))
    ax.text(0.7, 0.03, "loops", fontsize=9, color=MUTED, style="italic")
    ax.text(1.2, 0.03, "wanders", fontsize=9, color=MUTED, style="italic", ha="right")
    fig.savefig(FIG / "temperature.png", dpi=120)


def piano_rolls(real, generated):
    picks = [("A held-out tune, never seen in training", real, INK),
             ("Generated by the baseline model", generated["baseline"], COLOUR["baseline"]),
             ("Generated by the extended model", generated["extended"], COLOUR["extended"])]
    steps = 96
    fig, axes = plt.subplots(3, 1, figsize=(12, 6.4), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.08, hspace=0.5)
    kicker(fig, "PIANO ROLLS · FIRST 96 STEPS · TEMPERATURE 1.0",
           "One octave, twelve pitch classes and rests: real melody on top, generated below")
    for ax, (title, melody, colour) in zip(axes, picks):
        ax.set_facecolor(PANEL)
        for row in range(12):
            if NOTES[row].islower():
                ax.axhspan(row - 0.5, row + 0.5, color="#efe9dc", lw=0)
        step = 0
        for ch in melody[:steps]:
            if ch in NOTES:
                ax.add_patch(plt.Rectangle((step + 0.08, NOTES.index(ch) - 0.38), 0.84, 0.76, color=colour, lw=0))
            step += 1
        ax.set_xlim(0, steps)
        ax.set_ylim(-0.5, 11.5)
        ax.set_yticks([0, 4, 7, 11], ["C", "E", "G", "B"])
        ax.tick_params(length=0, labelsize=8.5)
        ax.set_title(title, loc="left", fontsize=11, pad=5)
        for s in ax.spines.values():
            s.set_color(RULE)
    axes[-1].set_xlabel("step")
    fig.savefig(FIG / "piano-rolls.png", dpi=120)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    split = tune_split(corpus.text)
    held_out = melodies(split.val_text)
    real_distinct = round(median(distinct_ratio(m) for m in held_out if len(m) >= 8), 3)

    heldout = load("heldout")
    best = {model: min(("original", "12keys"),
                       key=lambda c: min(e["val"] for e in heldout["models"][f"{c}/{model}"]["log"]))
            for model in ("baseline", "extended")}
    condition = "12keys" if list(best.values()).count("12keys") >= 1 else "original"

    summary = {
        "held_out_tunes": {"distinct_8": real_distinct, "median_length": median(len(m) for m in held_out)},
        "best_training_data": best,
        "reproduction": summarise(json.loads((ROOT / "results/reproduction/melodies.json").read_text()),
                                  corpus.train_text),
        "heldout": summarise(json.loads((ROOT / "results/heldout/melodies.json").read_text()),
                             split.training_text(twelve_keys=True)),
    }
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    generated_all = json.loads((ROOT / "results/heldout/melodies.json").read_text())
    generated = {}
    for model in ("baseline", "extended"):
        pool = [m["tokens"] for m in generated_all if m["model"] == model and m["training_data"] == condition
                and m["temperature"] == 1.0 and 96 <= len(m["tokens"]) < 600]
        generated[model] = max(pool or [m["tokens"] for m in generated_all if m["model"] == model],
                               key=lambda x: distinct_ratio(x) or 0)
    real = next(m for m in held_out if 140 <= len(m) <= 400)

    reproduction_curves()
    heldout_curves()
    temperature_figure(summary, real_distinct, condition)
    piano_rolls(real, generated)
    print(json.dumps({k: summary[k] for k in ("held_out_tunes", "best_training_data")}))


if __name__ == "__main__":
    main()
