from melody_transformer.data import NOTES, melodies, sequential_split_leakage, to_c, transpose, tune_split, tunes


def test_vocabulary_is_twelve_notes_a_rest_and_newline(corpus):
    assert corpus.vocab_size == 14
    assert set(corpus.chars) == set(NOTES) | {"R", "\n"}


def test_split_is_the_scripts_sequential_90_10(corpus):
    n = int(0.9 * len(corpus.text))
    assert corpus.train_text == corpus.text[:n]
    assert corpus.val_text == corpus.text[n:]
    assert (len(corpus.train_text), len(corpus.val_text)) == (639_139, 71_016)


def test_corpus_has_1825_melodies(corpus):
    assert len(melodies(corpus.text)) == 1825


def test_encode_and_decode_round_trip(corpus):
    sample = corpus.text[:500]
    assert corpus.decode(corpus.encode(sample)) == sample


def test_transpose_moves_notes_by_semitones_and_wraps():
    assert transpose("CEG", 2) == "DfA"
    assert transpose("B", 1) == "C"
    assert transpose("C", -1) == "B"


def test_transpose_keeps_rests_and_line_breaks():
    assert transpose("CRR\nE", 5) == "FRR\nA"


def test_transposing_twelve_semitones_changes_nothing(corpus):
    sample = corpus.text[:2000]
    assert transpose(sample, 12) == sample
    assert transpose(transpose(sample, 5), 7) == sample


def test_corpus_is_365_tunes_each_in_5_keys(corpus):
    groups = tunes(corpus.text)
    assert len(groups) == 365
    assert {len(v) for v in groups.values()} == {5}
    assert all(len({to_c(m) for m in v}) == 1 for v in groups.values())


def test_the_scripts_split_leaks_almost_every_validation_tune(corpus):
    assert sequential_split_leakage(corpus) == (148, 149)


def test_tune_split_holds_out_whole_tunes(corpus):
    split = tune_split(corpus.text)
    assert len(split.val_tunes) == 36 and len(split.train_tunes) == 329
    assert not set(split.val_tunes) & set(split.train_tunes)
    val = melodies(split.val_text)
    assert len(val) == 180
    assert not {to_c(m) for m in val} & {to_c(m) for m in melodies(split.train_text)}


def test_twelve_key_training_set_never_contains_a_validation_tune(corpus):
    split = tune_split(corpus.text)
    twelve = melodies(split.training_text(twelve_keys=True))
    assert len(twelve) == 329 * 12
    assert not {to_c(m) for m in twelve} & set(split.val_tunes)


def test_tune_split_matches_the_kaggle_run(corpus):
    import json
    from pathlib import Path

    run = json.loads((Path(__file__).parent.parent / "results/heldout/training.json").read_text())
    split = tune_split(corpus.text)
    assert run["val_tunes"] == split.val_tunes
    assert run["val_tokens"] == len(split.val_text)
