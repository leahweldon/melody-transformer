from melody_transformer.analysis import copied_fraction, distinct_ratio, phrase_index, to_c


def test_a_loop_has_few_distinct_phrases():
    assert distinct_ratio("CDEF" * 20) < 0.1
    assert distinct_ratio("CcDdEFfGgAaB") == 1.0


def test_phrases_compare_in_any_key():
    assert to_c("EGRB") == "CdRG"
    assert to_c("RRR") == "RRR"


def test_copying_is_found_even_after_transposition():
    index = phrase_index("CDEFGABCDEFGABCDEF", n=8)
    assert copied_fraction("DEfGABcD", index, n=8) == 1.0  # the same phrase a tone higher
    assert copied_fraction("CCCCCCCC", index, n=8) == 0.0
