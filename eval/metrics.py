"""Reference metrics. Abstention is the empty string."""

import re
import string
from collections import Counter


def normalized(text):
    words = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", words).split()


def answer_score(answer, references):
    if not answer:
        return 0, 0
    prediction = normalized(answer)
    em = f1 = 0
    for reference in references:
        gold = normalized(reference)
        em = max(em, int(gold == prediction))
        overlap = sum((Counter(prediction) & Counter(gold)).values())
        total = len(gold) + len(prediction)
        f1 = max(f1, 2 * overlap / total if total else 1)
    return em, f1


def retrieval(ids, gold):
    relevant = set(gold)
    ranks = [i for i, k in enumerate(ids[:2], 1) if k in relevant]
    return len(relevant.intersection(ids[:2])) / len(relevant), 1 / ranks[0] if ranks else 0


def classify(row):
    if not row["gold"]:
        return "false_answer" if row["answer"] else "correct"
    if not row["answer"]:
        return "wrong_abstention"
    if answer_score(row["answer"], row["answers"])[0]:
        return "correct"
    if row["answer_in"] and set(row["answer_in"]).isdisjoint(row["gold"]):
        return "distractor"
    if not set(row["gold"]) <= set(row["retrieved"]):
        return "retrieval_miss"
    if row["judge"]["output"] == "NO":
        return "unsupported"
    return "mismatch"
