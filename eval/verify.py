"""Recompute both repositories' published results from the same run log."""

import argparse
import difflib
import json
from pathlib import Path

from eval.judge import read
from eval.publish import CONSOLE, HUB, findings, page, release, results, svg
from eval.summary import summarize

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- results -->"
END = "<!-- /results -->"


def section(path, content):
    original = path.read_text(encoding="utf-8")
    if (
        original.count(START) != 1
        or original.count(END) != 1
        or original.index(START) >= original.index(END)
    ):
        raise ValueError(f"{path}: missing result markers")
    before = original.split(START)[0]
    after = original.split(END)[1]
    return path, f"{before}{START}\n{content}\n{END}{after}"


def artifacts(root, repo, report, trace=None):
    for name in ["README.md", "README.ko.md"]:
        yield section(root / name, results(report, ko=name == "README.ko.md"))
    if repo == HUB:
        yield section(root / "docs/reproducibility.md", findings(report)["control"])
    yield root / "docs/quality.svg", svg(report)
    yield root / "docs/paired.svg", svg(report, paired=True)
    yield root / "docs/quality-mobile.svg", svg(report, compact=True)
    yield root / "docs/paired-mobile.svg", svg(report, paired=True, compact=True)
    yield root / "docs/index.html", page(report, repo, trace)
    yield root / "RELEASE.md", release(report, repo)


def verify(root, console=None, data=None, write=False):
    directory = root / "results"
    report = summarize(
        directory / "run.jsonl",
        directory / "validation.jsonl",
        data,
        full=True,
        repeat=directory / "seed-43.jsonl",
    )
    files = [
        (directory / "summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
        *artifacts(root, HUB, report),
    ]
    if console:
        trace = next(
            row
            for row in read(directory / "run.jsonl")
            if row["id"] == "5adc0d2955429947ff1738e6" and row["config"] == "rewrite"
        )
        files.extend(artifacts(console, CONSOLE, report, trace))
    failed = []
    for path, expected in files:
        actual = path.read_text(encoding="utf-8") if path.exists() else ""
        if expected != actual:
            if write:
                path.write_text(expected, encoding="utf-8")
            else:
                failed.append(str(path))
                print(
                    "\n".join(
                        list(
                            difflib.unified_diff(
                                actual.splitlines(),
                                expected.splitlines(),
                                fromfile=str(path),
                                tofile="recomputed",
                                lineterm="",
                            )
                        )[:15]
                    )
                )
    if failed:
        raise SystemExit("Publication differs: " + ", ".join(failed))
    print(
        f"{report['n']} cases × {len(report['configs'])} configs, {report['validation']['n']} controls"
    )
    print(f"{len(files)} artifacts {'generated' if write else 'match'} · {report['sha256']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--console", type=Path, help="Companion checkout")
    p.add_argument(
        "--data", type=Path, help="Rebuilt data for passage, reference and prompt checks"
    )
    p.add_argument("--write", action="store_true", help="Refresh generated sections and files")
    args = p.parse_args()
    verify(ROOT, args.console, args.data, args.write)
