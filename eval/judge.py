"""Score evidence support independently of the annotated passage IDs."""

import argparse
import json
from pathlib import Path

from eval.dataset import canonical, sha
from eval.local import JUDGE, server, weights


def prompt(case, keys, answer):
    text = "\n\n".join(case["docs"][k] for k in keys)
    return (
        "Verify the entire claim against the supplied evidence. A question may contain a false premise. "
        "Return YES only if the passage establishes the specific subject, relation and answer together. "
        "Return NO if any detail is contradicted, ambiguous or missing. Ignore outside knowledge.\n"
        "Example: Text: Ann won bronze in 1990. Bob won gold in 1991.\n"
        "Question: When did Ann win gold? Answer: 1990. Verdict: NO\n"
        "Question: Who won bronze in 1990? Answer: Ann. Verdict: YES\n"
        "Question: Who won gold in 1990? Answer: Bob. Verdict: NO\n\n"
        f"Text: {text}\nQuestion: {case['question']}\nAnswer: {answer}\nVerdict:"
    )


def read(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def judge(complete, case, keys, answer, memo):
    message = prompt(case, keys, answer)
    digest = sha(message.encode())
    if digest not in memo:
        label = complete(message, binary=True)
        if label not in {"YES", "NO"}:
            raise ValueError(label)
        memo[digest] = label
    return {"prompt_sha256": digest, "output": memo[digest], "model": JUDGE}


def validate(complete, cases, out):
    with out.open("xb") as f:
        for case in cases:
            label = judge(complete, case, case["docs"], case["answer"], {})
            f.write(canonical(dict(id=case["id"], expected=case["supported"], judge=label)))
            f.flush()


def evaluate(complete, cases, traces, out):
    memo = {}
    with out.open("xb") as f:
        for i, row in enumerate(traces, 1):
            case = cases[row["id"]]
            label = (
                judge(complete, case, row["retrieved"], row["answer"], memo)
                if row["answer"]
                else None
            )
            f.write(canonical(dict(row, judge=label)))
            f.flush()
            if i % 100 == 0:
                print(i, "rows", len(memo), "unique judgments", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--traces", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--limit-controls", type=int)
    args = p.parse_args()
    data = args.cache / "data"
    with server(weights(args.cache / "models", JUDGE)) as complete:
        if args.traces:
            cases = {
                c["id"]: c
                for c in read(data / ("pilot.jsonl" if args.pilot else "benchmark.jsonl"))
            }
            evaluate(complete, cases, read(args.traces), args.out)
        else:
            validate(
                complete, list(read(data / "validation.jsonl"))[: args.limit_controls], args.out
            )


if __name__ == "__main__":
    main()
