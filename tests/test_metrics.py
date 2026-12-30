import pytest

from eval.metrics import answer_score, classify, retrieval


def test_answers_take_best_reference_and_respect_multiplicity():
    assert answer_score("The red, red car", ["blue car", "red car"]) == (0, 0.8)
    assert answer_score("The moon.", ["Moon", "Earth"]) == (1, 1.0)
    assert answer_score("", ["oxygen"]) == (0, 0)
    assert answer_score("yes", ["no"]) == (0, 0)


def test_two_passage_recall_is_fractional_and_mrr_uses_first():
    assert retrieval(["x", "b"], ["a", "b"]) == (0.5, 0.5)
    assert retrieval(["x", "y"], ["a"]) == (0, 0)
    assert retrieval(["a", "b"], ["a", "b"]) == (1, 1)


@pytest.mark.parametrize(
    ("answer", "gold", "hits", "expected"),
    [
        ("", ["a"], [], "wrong_abstention"),
        ("Paris", [], ["x"], "false_answer"),
        ("Paris", ["a"], ["x"], "distractor"),
        ("Paris", ["z"], [], "retrieval_miss"),
        ("Paris", ["a"], [], "unsupported"),
        ("", [], [], "correct"),
    ],
)
def test_first_applicable_outcome(answer, gold, hits, expected):
    row = dict(
        answer=answer,
        gold=gold,
        answers=["Lyon"] if gold else [],
        retrieved=["a", "x"],
        answer_in=hits,
        judge={"output": "NO"} if answer else None,
    )
    assert classify(row) == expected
