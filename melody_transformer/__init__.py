"""A decoder-only Transformer that writes melodies, one note at a time."""

from .data import NOTES, Corpus, load_corpus, transpose, tune_split, tunes
from .model import BASELINE, EXTENDED, Config, GPTLanguageModel

__all__ = ["NOTES", "Corpus", "load_corpus", "transpose", "tune_split", "tunes", "Config", "GPTLanguageModel", "BASELINE", "EXTENDED"]
