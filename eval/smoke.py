"""Rebuild data, run all five graph settings and judge the first balanced block."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from eval.dataset import build
from eval.summary import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    args = p.parse_args()
    start = time.monotonic()
    cache = args.cache.resolve()
    build(cache / "data")
    folder = Path(tempfile.mkdtemp(dir=cache, prefix="smoke-"))
    traces = folder / "traces.jsonl"
    run = folder / "run.jsonl"
    controls = folder / "validation.jsonl"
    for module, opts in (
        ("runner", ["--out", traces, "--limit", "5"]),
        ("judge", ["--traces", traces, "--out", run]),
        ("judge", ["--out", controls, "--limit-controls", "4"]),
    ):
        subprocess.run(
            [sys.executable, "-m", f"eval.{module}", "--cache", cache, *opts], check=True
        )
    result = summarize(run, controls, cache / "data")
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{result['n']} questions × {len(result['configs'])} configs, {result['validation']['n']} controls in {time.monotonic() - start:.1f}s"
    )
    print(folder)


if __name__ == "__main__":
    main()
