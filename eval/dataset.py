"""Build isolated passage pools from two immutable upstream snapshots."""

import argparse
import hashlib
import json
import random
import shutil
import tempfile
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/manifest.json"
SOURCES = {
    "dev-v2.0.json": {
        "url": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/240e165ab706d95bd4323653bb92421f446208cf/dataset/dev-v2.0.json",
        "sha256": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    },
    "hotpot.parquet": {
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
        "sha256": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    },
}
SEED = 20261230
MODES = ("single", "multi", "distractor", "unanswerable", "off_topic")
HELD_OUT = {"Prime_number", "Oxygen", "Steam_engine", "Immune_system", "Ctenophora"}
DISTANT = {
    "Normans",
    "Huguenot",
    "Warsaw",
    "Yuan_dynasty",
    "Scottish_Parliament",
    "European_Union_law",
}


def canonical(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def acquire(cache, filename, source):
    path = cache / filename
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != source["sha256"]:
                raise ValueError(f"Digest mismatch for {path}")
    else:
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            temp = Path(staging) / filename
            with (
                urllib.request.urlopen(source["url"], timeout=180) as response,
                temp.open("wb") as f,
            ):
                shutil.copyfileobj(response, f, length=1024 * 1024)
            with temp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError(f"Digest mismatch for {filename}")
            temp.replace(path)
    return path


def passage(title, body):
    return f"{title.replace('_', ' ')}\n{body.strip()}"


def hotpot(path, rng, count):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    order = list(range(len(table)))
    rng.shuffle(order)
    rows = []
    for i in order:
        q = table.slice(i, 1).to_pylist()[0]
        ctx = q["context"]
        docs = {
            title: passage(title, "".join(sentences))
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True)
        }
        facts = q["supporting_facts"]
        gold = sorted(set(facts["title"]))
        if (
            len(docs) != 10
            or len(gold) != 2
            or not set(gold) <= docs.keys()
            or max(map(len, docs.values())) > 1400
        ):
            continue
        if any(
            not 0 <= idx < len(ctx["sentences"][ctx["title"].index(title)])
            for title, idx in zip(facts["title"], facts["sent_id"], strict=True)
        ):
            continue
        rows.append(
            dict(
                id=q["id"],
                mode="multi",
                question=q["question"],
                answers=[q["answer"]],
                docs=docs,
                gold=gold,
            )
        )
        if len(rows) == count:
            return rows
    raise ValueError("Insufficient two-passage examples")


def assemble(cache, seed, per_mode):
    rng = random.Random(seed)
    docs, questions = {}, []
    for art in json.loads((cache / "dev-v2.0.json").read_bytes())["data"]:
        for i, para in enumerate(art["paragraphs"]):
            title = art["title"]
            key = f"{title}/{i}"
            text = passage(title, para["context"])
            if len(text) > 1400:
                continue
            docs[key] = text
            questions.extend((title, key, q) for q in para["qas"])
    rng.shuffle(questions)
    pools = {m: [] for m in MODES}
    pools["multi"] = hotpot(cache / "hotpot.parquet", rng, per_mode + 4)
    seen = {r["question"] for r in pools["multi"]}
    controls = []
    distant = [k for k in docs if k.split("/")[0] in DISTANT]
    for title, key, q in questions:
        question = q["question"].strip()
        if question in seen or not question:
            continue
        answers = sorted({a["text"] for a in q["answers"]})
        if title in HELD_OUT:
            if not answers or min(map(len, answers)) < 4:
                continue
            mode = "off_topic"
        elif not answers:
            mode = "unanswerable"
        else:
            mode = min(("single", "distractor"), key=lambda m: len(pools[m]))
        if len(pools[mode]) >= per_mode + 4:
            if (
                len(controls) < 200
                and title not in HELD_OUT
                and (len(controls) % 2 == 0) == bool(answers)
            ):
                targets = answers or [a["text"] for a in q.get("plausible_answers", [])]
                if targets:
                    controls.append(
                        dict(
                            id=q["id"],
                            question=question,
                            docs={key: docs[key]},
                            answer=targets[0],
                            supported=bool(answers),
                        )
                    )
                    seen.add(question)
            continue
        ids = [key]
        if mode == "off_topic":
            ids = rng.sample(distant, 10)
            if any(a.casefold() in docs[k].casefold() for a in answers for k in ids):
                continue
        elif mode == "distractor":
            others = [k for k in docs if k != key and k.startswith(title + "/")]
            if len(others) < 9:
                continue
            ids += rng.sample(others, 9)
        else:
            others = [k for k in docs if k.split("/")[0] not in HELD_OUT | {title}]
            ids += rng.sample(others, 9)
        gold = [key] if answers and mode != "off_topic" else []
        pools[mode].append(
            dict(
                id=q["id"],
                mode=mode,
                question=question,
                answers=answers if gold else [],
                gold=gold,
                docs={k: docs[k] for k in ids},
            )
        )
        seen.add(question)
    if len(controls) != 200:
        raise ValueError("Insufficient judge controls")
    interleaved = [row for group in zip(*pools.values(), strict=True) for row in group]
    return {
        "pilot": interleaved[:20],
        "benchmark": interleaved[20:],
        "calibration": controls[:100],
        "validation": controls[100:],
    }


def build(cache, pin=False):
    cache.mkdir(exist_ok=True, parents=True)
    manifest = (
        {"sources": SOURCES, "seed": SEED, "per_mode": 150, "splits": {}}
        if pin
        else json.loads(MANIFEST.read_bytes())
    )
    for filename, source in manifest["sources"].items():
        acquire(cache, filename, source)
    for split, rows in assemble(cache, manifest["seed"], manifest["per_mode"]).items():
        data = b"".join(map(canonical, rows))
        record = dict(ids=[r["id"] for r in rows], sha256=sha(data))
        if pin:
            manifest["splits"][split] = record
        elif record != manifest["splits"][split]:
            raise ValueError(f"Rebuild differs from manifest for {split}")
        (cache / f"{split}.jsonl").write_bytes(data)
        print(split, len(rows), record["sha256"])
    if pin:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache/data"))
    p.add_argument("--pin", action="store_true", help="Regenerate the selection manifest")
    args = p.parse_args()
    build(args.cache, args.pin)
