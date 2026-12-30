"""Aggregate the paired experiment, preserving denominators and paired outcomes."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from eval.dataset import MANIFEST, MODES, sha
from eval.judge import prompt, read
from eval.local import JUDGE, LARGE
from eval.metrics import answer_score, classify, retrieval

CONFIGS = ("baseline", "grade", "rewrite", "hybrid", "rerank")
OUTCOMES = (
    "correct",
    "wrong_abstention",
    "false_answer",
    "distractor",
    "retrieval_miss",
    "unsupported",
    "mismatch",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_judge(judge, case=None, ids=None, answer=None):
    require(
        judge and judge["model"] == JUDGE and judge["output"] in ("YES", "NO"),
        "missing or invalid judge",
    )
    if case:
        digest = sha(prompt(case, ids, answer).encode())
        require(judge["prompt_sha256"] == digest, "judge input differs")


def check_row(row, case, *, judged=True):
    key = row["id"]
    ids = row["retrieved"]
    require(len(set(ids)) == len(ids) == 2 and ids == row["rounds"][-1], f"{key}: invalid top two")
    if judged:
        require(bool(row["judge"]) == bool(row["answer"]), f"{key}: judge coverage")
    require(row["latency_ns"] > 0 and row["calls"], f"{key}: missing trace")
    require(
        row["mode"] in MODES
        and len(row["gold"]) == {"single": 1, "multi": 2, "distractor": 1}.get(row["mode"], 0),
        f"{key}: gold cardinality",
    )
    require(bool(row["gold"]) == bool(row["answers"]), f"{key}: references")
    if case:
        require(all(row[k] == case[k] for k in ("mode", "gold", "answers")), f"{key}: label drift")
        require(all(set(r) <= case["docs"].keys() for r in row["rounds"]), f"{key}: invalid ID")
        hits = [
            k
            for k in ids
            if row["answer"] and row["answer"].casefold() in case["docs"][k].casefold()
        ]
        require(row["answer_in"] == hits, f"{key}: span evidence differs")
    if judged and row["answer"]:
        check_judge(row["judge"], case, ids, row["answer"])


def quality(group):
    if not group:
        return {}
    rr = [retrieval(r["retrieved"], r["gold"]) for r in group]
    scores = [answer_score(r["answer"], r["answers"]) for r in group]
    return dict(
        n=len(group),
        recall=mean(a for a, b in rr),
        mrr=mean(b for a, b in rr),
        all_gold=sum(a == 1 for a, b in rr),
        em=mean(a for a, b in scores),
        f1=mean(b for a, b in scores),
        attempted=sum(bool(r["answer"]) for r in group),
    )


def aggregate(group):
    positive = [r for r in group if r["gold"]]
    attempted = [r for r in group if r["answer"]]
    neg = [r for r in group if not r["gold"]]
    outcomes = Counter(map(classify, group))
    support = sum(r["judge"]["output"] == "YES" for r in attempted)
    joint = {k: {"YES": 0, "NO": 0} for k in ("none", "partial", "all")}
    for r in positive:
        if r["answer"]:
            rec, _ = retrieval(r["retrieved"], r["gold"])
            joint[{0: "none", 0.5: "partial", 1: "all"}[rec]][r["judge"]["output"]] += 1
    latency = sorted(r["latency_ns"] / 1e6 for r in group)
    by_mode = {}
    for mode in MODES:
        subset = [r for r in group if r["mode"] == mode]
        if subset:
            by_mode[mode] = (
                quality(subset)
                if subset[0]["gold"]
                else dict(n=len(subset), abstained=sum(not r["answer"] for r in subset))
            )
    return dict(
        n=len(group),
        answerable=quality(positive),
        by_mode=by_mode,
        attempts=len(attempted),
        supported=support,
        faithfulness=support / len(attempted) if attempted else None,
        negatives=len(neg),
        abstained=sum(not r["answer"] for r in neg),
        abstention=mean(not r["answer"] for r in neg) if neg else None,
        joint=joint,
        outcomes={k: outcomes[k] for k in OUTCOMES},
        rewritten=sum(len(r["rounds"]) > 1 for r in group),
        calls=mean(len(r["calls"]) for r in group),
        query_embeddings=mean(len(r["rounds"]) for r in group),
        rerank_batches=mean(r["config"] == "rerank" for r in group),
        p50_ms=median(latency),
        p95_ms=latency[math.ceil(0.95 * len(group)) - 1],
    )


def repeatability(path, original, cases):
    """Compare raw generation outputs in two independently timed greedy passes."""
    repeat = {k: [] for k in CONFIGS}
    for row in read(path):
        require(row["seed"] == 43 and row["model"] == LARGE, "unexpected replication settings")
        check_row(row, cases[row["id"]] if cases else None, judged=False)
        repeat[row["config"]].append(row)
    report = {"sha256": sha(path.read_bytes()), "configs": {}}
    for config, first in original.items():
        second = repeat[config]
        require(len(first) == len(second), "incomplete replication")
        for a, b in zip(first, second, strict=True):
            require(
                all(a[k] == b[k] for k in ("id", "gold", "answers", "mode", "model"))
                and a["seed"] != b["seed"],
                "unpaired replication",
            )

        def gold_scores(rows):
            pos = quality([r for r in rows if r["gold"]])
            return {
                "recall": pos["recall"],
                "mrr": pos["mrr"],
                "em": pos["em"],
                "f1": pos["f1"],
                "abstention": mean(not r["answer"] for r in rows if not r["gold"]),
            }

        a, b = gold_scores(first), gold_scores(second)
        report["configs"][config] = {
            "repeat": b,
            "spread": {k: abs(a[k] - b[k]) for k in a},
            "changed_answers": sum(
                u["answer"] != v["answer"] for u, v in zip(first, second, strict=True)
            ),
            "changed_rankings": sum(
                u["retrieved"] != v["retrieved"] for u, v in zip(first, second, strict=True)
            ),
        }
    return report


def summarize(log, validation=None, data=None, full=False, repeat=None):
    manifest = json.loads(MANIFEST.read_bytes())["splits"]
    cases = {}
    if data:
        for part in ("benchmark", "validation"):
            path = data / f"{part}.jsonl"
            require(
                sha(path.read_bytes()) == manifest[part]["sha256"], f"{part}: data hash mismatch"
            )
            cases.update((c["id"], c) for c in read(path))
    groups = {k: [] for k in CONFIGS}
    for row in read(log):
        if full:
            require(row["model"] == LARGE and row["seed"] == 42, "wrong model or seed")
        check_row(row, cases[row["id"]] if data else None)
        groups[row["config"]].append(row)
    base = groups["baseline"]
    ids = manifest["benchmark"]["ids"] if full else [r["id"] for r in base]
    require(ids and len(set(ids)) == len(ids), "empty or duplicated sample")
    report = {
        "sha256": sha(log.read_bytes()),
        "n": len(ids),
        "modes": dict(Counter(r["mode"] for r in base)),
        "configs": {},
    }
    for name, rows in groups.items():
        require([r["id"] for r in rows] == ids, f"{name}: incomplete, reordered or duplicated run")
        changes = Counter()
        for prev, row in zip(base, rows, strict=True):
            require(
                all(prev[k] == row[k] for k in ("gold", "answers", "mode", "model", "seed")),
                "unpaired rows",
            )
            changes[(classify(prev) == "correct", classify(row) == "correct")] += 1
        report["configs"][name] = dict(
            aggregate(rows), gained=changes[False, True], lost=changes[True, False]
        )
    if repeat:
        report["replication"] = repeatability(repeat, groups, cases)
    if validation:
        checks = list(read(validation))
        if full:
            require(
                [r["id"] for r in checks] == manifest["validation"]["ids"], "incomplete validation"
            )
        for row in checks:
            case = cases[row["id"]] if data else {}
            if case:
                require(row["expected"] == case["supported"], "control label differs")
            check_judge(row["judge"], case, case.get("docs"), case.get("answer"))
        counts = Counter((r["expected"], r["judge"]["output"]) for r in checks)
        tp, tn = counts[True, "YES"], counts[False, "NO"]
        report["validation"] = dict(
            n=len(checks),
            tp=tp,
            tn=tn,
            fp=counts[False, "YES"],
            fn=counts[True, "NO"],
            agreement=(tp + tn) / len(checks),
            sha256=sha(validation.read_bytes()),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log, args.validation, args.data, repeat=args.repeat), indent=2))
