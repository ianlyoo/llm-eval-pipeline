"""Run any callable (question, docs, config) -> trace over the same cases."""

import argparse
import json
import time
from pathlib import Path

from eval.dataset import canonical
from eval.local import LARGE, MEDIUM, SMALL, server, weights


def measure(system, case, config):
    start = time.perf_counter_ns()
    result = system(case["question"], case["docs"], config)
    elapsed = time.perf_counter_ns() - start
    hits = [
        k
        for k in result["retrieved"]
        if result["answer"] and result["answer"].casefold() in case["docs"][k].casefold()
    ]
    return {
        **result,
        "answer_in": hits,
        "id": case["id"],
        "gold": case["gold"],
        "answers": case["answers"],
        "mode": case["mode"],
        "config": config,
        "latency_ns": elapsed,
    }


def run(rows, configs, system, dest, model, seed):
    with dest.open("xb") as out:
        for i, case in enumerate(rows, 1):
            for config in configs:
                result = measure(system, case, config)
                out.write(canonical(dict(result, model=model, seed=seed)))
                out.flush()
            if i % 5 == 0:
                print(i, case["id"], flush=True)


def main():
    from graph.nodes import CONFIGS, Console
    from rag.vector_store import Index

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--model", choices=["0.8B", "2B", "4B"], default="4B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    name = "pilot" if args.pilot else "benchmark"
    rows = [
        json.loads(line)
        for line in (args.cache / "data" / f"{name}.jsonl").read_bytes().splitlines()
    ][: args.limit]
    models = args.cache / "models"
    for f in ["model.onnx", "tokenizer.json", "rerank.onnx", "rerank.json"]:
        weights(models, f)
    model = {"0.8B": SMALL, "2B": MEDIUM, "4B": LARGE}[args.model]
    index = Index(models, (d for r in rows for d in r["docs"].values()))
    print("indexed", len(index.vectors), flush=True)
    with server(weights(models, model), args.seed) as complete:
        run(rows, CONFIGS, Console(index, complete), args.out, model, args.seed)


if __name__ == "__main__":
    main()
