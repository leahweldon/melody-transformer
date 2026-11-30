"""Simple, transparent measures of generated melodies."""

from __future__ import annotations

from collections import Counter
from statistics import median

from .data import NOTES, to_c


def ngrams(s: str, n: int) -> list[str]:
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def distinct_ratio(melody: str, n: int = 8) -> float | None:
    """Share of the melody's n-token phrases that are distinct.

    Close to 0 when a phrase loops over and over; close to 1 when nothing repeats.
    """
    grams = ngrams(melody, n)
    return len(set(grams)) / len(grams) if grams else None


def phrase_index(training_text: str, n: int = 16) -> set[str]:
    """Every n-token phrase in the training text, in every key (stored transposed to C)."""
    return {to_c(g) for line in training_text.split("\n") for g in ngrams(line, n)}


def copied_fraction(melody: str, index: set[str], n: int = 16) -> float | None:
    """Share of the melody's n-token phrases that appear in the training melodies, in any key."""
    grams = ngrams(melody, n)
    if not grams:
        return None
    return sum(to_c(g) in index for g in grams) / len(grams)


def pitch_histogram(text: str) -> list[float]:
    counts = Counter(ch for ch in text if ch in NOTES)
    total = sum(counts.values()) or 1
    return [counts[n] / total for n in NOTES]


def _rounded_median(xs):
    xs = [x for x in xs if x is not None]
    return round(median(xs), 3) if xs else None


def _rounded_mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(melodies: list[dict], training_text: str, max_tokens: int = 600) -> dict:
    """Per model and temperature: how many melodies ended on their own, repetition and copying."""
    index = phrase_index(training_text)
    out: dict = {}
    for m in melodies:
        name = f"{m['training_data']}/{m['model']}" if "training_data" in m else m["model"]
        out.setdefault(name, {}).setdefault(str(m["temperature"]), []).append(m["tokens"])
    return {
        model: {
            t: {
                "melodies": len(xs),
                "ended": sum(len(x) < max_tokens for x in xs),
                "median_length": median(len(x) for x in xs),
                "distinct_8": _rounded_median([distinct_ratio(x) for x in xs]),
                "copied_16": _rounded_mean([copied_fraction(x, index) for x in xs]),
            }
            for t, xs in sorted(temps.items(), key=lambda kv: float(kv[0]))
        }
        for model, temps in out.items()
    }
