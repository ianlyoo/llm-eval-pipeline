import json
from pathlib import Path

import pytest

from eval.dataset import acquire, sha
from eval.publish import fraction, pct
from eval.summary import summarize


def test_no_attempts_has_no_faithfulness_denominator():
    assert pct(None) == "—"


def test_joint_table_uses_only_answers_in_each_coverage_group():
    assert fraction({"YES": 0, "NO": 0}, "YES") == "—"
    assert fraction({"YES": 1, "NO": 2}, "NO") == "2/3"
    assert fraction({"YES": 1, "NO": 2}, "YES") == "1/3"


def test_download_checks_both_remote_and_cached_bytes(tmp_path):
    remote = tmp_path / "upstream"
    remote.write_bytes(b"snapshot")
    source = {"url": remote.as_uri(), "sha256": sha(b"snapshot")}
    local = acquire(tmp_path, "local", source)
    assert local.read_bytes() == b"snapshot"
    local.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Digest"):
        acquire(tmp_path, "local", source)


def test_paired_metrics_and_validation_from_release():
    r = summarize(Path("results/run.jsonl"), Path("results/validation.jsonl"), full=True)
    assert r["n"] == sum(r["modes"].values())
    for c in r["configs"].values():
        assert sum(c["outcomes"].values()) == r["n"]
        assert sum(sum(v.values()) for v in c["joint"].values()) == c["answerable"]["attempted"]
        assert (
            c["outcomes"]["correct"]
            == r["configs"]["baseline"]["outcomes"]["correct"] + c["gained"] - c["lost"]
        )
    assert (
        r["configs"]["grade"]["answerable"]["recall"]
        == r["configs"]["baseline"]["answerable"]["recall"]
    )


def test_missing_configuration_fails(tmp_path):
    with Path("results/run.jsonl").open() as f:
        first = json.loads(f.readline())
    partial = tmp_path / "partial.jsonl"
    partial.write_text(json.dumps(first) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        summarize(partial)
