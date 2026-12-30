import hashlib
import json
from pathlib import Path

from eval.dataset import canonical


def test_canonical_bytes():
    assert canonical({"z": 1, "a": "é"}) == '{"a":"é","z":1}\n'.encode()


def test_manifest_has_disjoint_splits():
    m = json.loads(Path("data/manifest.json").read_text())
    seen = set()
    for name, split in m["splits"].items():
        ids = split["ids"]
        assert len(ids) == len(set(ids))
        assert not seen.intersection(ids)
        seen.update(ids)
        assert len(bytes.fromhex(split["sha256"])) == hashlib.sha256().digest_size
        if name == "benchmark":
            assert len(ids) >= 500


def test_pinned_source_labels_and_counts():
    from eval.dataset import MODES

    manifest = json.loads(Path("data/manifest.json").read_text())
    assert len(manifest["splits"]["benchmark"]["ids"]) == manifest["per_mode"] * len(MODES)
    assert manifest["splits"]["validation"]["sha256"] != manifest["splits"]["calibration"]["sha256"]
