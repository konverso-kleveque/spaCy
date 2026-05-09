"""Tests for Matcher keyword API (fuzzy_compare), greedy filters, and pickling."""

import srsly

from spacy.matcher import Matcher
from spacy.tokens import Doc


def _never_fuzzy_match(input_text, pattern_text, fuzzy):
    """Pickle-friendly stub: never accept FUZZY operator matches."""
    return False


def test_matcher_custom_fuzzy_compare(en_vocab):
    """Injected fuzzy_compare controls FUZZY token matching."""
    doc = Doc(en_vocab, words=["hello"])
    pattern = [[{"ORTH": {"FUZZY": "hello"}}]]

    default_m = Matcher(en_vocab)
    default_m.add("R", pattern)
    assert len(default_m(doc)) == 1

    strict_m = Matcher(en_vocab, fuzzy_compare=_never_fuzzy_match)
    strict_m.add("R", pattern)
    assert len(strict_m(doc)) == 0


def test_matcher_pickle_roundtrip_greedy_longest(en_tokenizer):
    doc = en_tokenizer(" ".join("CCC"))
    pattern = [{"ORTH": "C"}, {"ORTH": "C"}]
    matcher = Matcher(doc.vocab)
    matcher.add("RULE", [pattern], greedy="LONGEST")
    expected = matcher(doc)

    restored = srsly.pickle_loads(srsly.pickle_dumps(matcher))
    assert restored(doc) == expected


def test_matcher_pickle_roundtrip_fuzzy_compare(en_vocab):
    doc = Doc(en_vocab, words=["hello"])
    pattern = [[{"ORTH": {"FUZZY": "hello"}}]]
    matcher = Matcher(en_vocab, fuzzy_compare=_never_fuzzy_match)
    matcher.add("R", pattern)
    assert len(matcher(doc)) == 0

    restored = srsly.pickle_loads(srsly.pickle_dumps(matcher))
    assert len(restored(doc)) == 0
    assert restored._fuzzy_compare is _never_fuzzy_match


def test_matcher_remove_clears_greedy_filter(en_tokenizer):
    """remove() must drop per-rule greedy metadata so re-add behaves correctly."""
    doc = en_tokenizer(" ".join("CCC"))
    pattern = [{"ORTH": "C"}, {"ORTH": "C"}]
    matcher = Matcher(doc.vocab)
    matcher.add("RULE", [pattern], greedy="LONGEST")
    assert len(matcher(doc)) == 1

    matcher.remove("RULE")
    matcher.add("RULE", [pattern])
    assert len(matcher(doc)) == 2
