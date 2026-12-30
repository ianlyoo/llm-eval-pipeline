from eval.runner import measure


def test_adapter_can_only_observe_the_input():
    def system(question, docs, config):
        assert (question, docs, config) == ("Which?", {"i": "indigo", "x": "red"}, "my-run")
        return dict(answer="Indigo", retrieved=["x", "i"])

    case = dict(
        question="Which?",
        docs={"i": "indigo", "x": "red"},
        id="1",
        mode="single",
        gold=["i"],
        answers=["indigo"],
    )
    row = measure(system, case, "my-run")
    assert row["answer_in"] == ["i"]
    assert row["latency_ns"] > 0
    assert "docs" not in row
