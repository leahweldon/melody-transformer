"""The melody corpus: tokens, the train/validation split and transposition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import random
from collections import defaultdict

import torch

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "inputMelodiesAugmented.txt"

#: The twelve pitch classes of one octave, in semitone order (lower case = sharp).
NOTES = "CcDdEFfGgAaB"
REST = "R"


def transpose(melody: str, semitones: int) -> str:
    """Shifts every note by a number of semitones, wrapping within the octave.

    Rests and newlines are left alone, so the rhythm and phrase structure are unchanged.
    """
    return "".join(NOTES[(NOTES.index(ch) + semitones) % 12] if ch in NOTES else ch for ch in melody)


@dataclass
class Corpus:
    text: str
    chars: list[str]
    train_text: str
    val_text: str

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def stoi(self) -> dict[str, int]:
        return {ch: i for i, ch in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        stoi = self.stoi
        return [stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The scripts' sequential training and validation splits, as token ids."""
        return (
            torch.tensor(self.encode(self.train_text), dtype=torch.long),
            torch.tensor(self.encode(self.val_text), dtype=torch.long),
        )


def load_corpus(path: Path | str = DATA_FILE) -> Corpus:
    """Reads the corpus the way the original scripts do, with the same 90/10 sequential split."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    n = int(0.9 * len(text))
    return Corpus(text=text, chars=sorted(set(text)), train_text=text[:n], val_text=text[n:])


def melodies(text: str) -> list[str]:
    """The non-empty melodies (lines) in a block of text."""
    return [line for line in text.split("\n") if line]


def to_c(phrase: str) -> str:
    """Transposes a melody or phrase so its first note is C, so it compares in any key."""
    first = next((ch for ch in phrase if ch in NOTES), None)
    return phrase if first is None else transpose(phrase, -NOTES.index(first))


def tunes(text: str) -> dict[str, list[str]]:
    """Groups melodies into tunes: one tune in different keys has the same `to_c` form."""
    groups: dict[str, list[str]] = defaultdict(list)
    for line in melodies(text):
        groups[to_c(line)].append(line)
    return dict(groups)


def sequential_split_leakage(corpus: Corpus) -> tuple[int, int]:
    """How many validation melodies of the scripts' 90/10 split appear in training in another key."""
    seen = {to_c(m) for m in melodies(corpus.train_text)}
    val = melodies(corpus.val_text)
    return sum(to_c(m) in seen for m in val), len(val)


@dataclass
class TuneSplit:
    train_tunes: list[str]
    val_tunes: list[str]
    train_text: str
    val_text: str

    def training_text(self, twelve_keys: bool) -> str:
        """The training tunes as provided, or every training tune in all 12 keys."""
        if not twelve_keys:
            return self.train_text
        return "\n".join(transpose(t, k) for t in self.train_tunes for k in range(12)) + "\n"


def tune_split(text: str, val_fraction: float = 0.1, seed: int = 0) -> TuneSplit:
    """Holds out whole tunes, in all their keys, exactly as notebook 02 does."""
    lines = melodies(text)
    keys = sorted(tunes(text))
    random.Random(seed).shuffle(keys)
    n_val = round(val_fraction * len(keys))
    val, train = set(keys[:n_val]), set(keys[n_val:])
    return TuneSplit(
        train_tunes=sorted(train),
        val_tunes=sorted(val),
        train_text="\n".join(l for l in lines if to_c(l) in train) + "\n",
        val_text="\n".join(l for l in lines if to_c(l) in val) + "\n",
    )
