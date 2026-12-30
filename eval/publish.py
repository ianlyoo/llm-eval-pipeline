"""Shared publication views. The same cells drive Markdown and HTML."""

from html import escape
from textwrap import dedent

from eval.summary import CONFIGS, OUTCOMES

HUB = "llm-eval-pipeline"
CONSOLE = "rag-ops-console"
BASE = "https://github.com/ianlyoo/"
JUDGE_GUIDE = f"{BASE}{HUB}/blob/v0.2.0/docs/reproducibility.md#judge-validation"
MODELS = "All models ran locally. Qwen3.5-4B Q4_K_M graded retrieval, rewrote queries and answered questions. The pipeline used all-MiniLM-L6-v2 for embeddings, ms-marco-MiniLM-L6-v2 for reranking and Gemma 3 4B IT for judging answer support."
MACHINE = "Apple M6, 32 GB, llama.cpp with Metal"
PATHS = "Dense (baseline) retrieves two passages. Grade checks whether they suffice. Rewrite tries a second search after a failed check. Hybrid combines BM25 and dense ranks. Rerank applies a cross-encoder to the top five dense hits."
NAMES = ["Dense", "Grade", "Rewrite", "Hybrid", "Rerank"]
OUTCOME_LABELS = [
    "Correct",
    "Wrong abstention",
    "False answer",
    "Distractor",
    "Retrieval miss",
    "Unsupported",
    "Other mismatch",
]


def pct(ratio):
    return "—" if ratio is None else f"{ratio:.1%}"


def fraction(counts, verdict):
    total = sum(counts.values())
    return f"{counts[verdict]}/{total}" if total else "—"


def cells(report):
    tables = {
        "quality": [["System", "Recall@2", "MRR@2", "EM", "F1", "Abstention", "Faithfulness"]],
        "cost": [
            [
                "System",
                "Answered",
                "Supported",
                "p50 ms",
                "p95 ms",
                "LLM calls",
                "Embeddings",
                "Reranks",
            ]
        ],
        "slices": [
            ["System", "Single F1", "Two-hop F1", "Distractors F1", "Unanswerable", "Off-topic"]
        ],
        "joint": [
            [
                "System",
                "Answered",
                "No gold · supported",
                "Partial gold · supported",
                "All gold · rejected",
            ]
        ],
        "paired": [["System", "Gains", "Losses", "Net", "Rewrites"]],
        "outcomes": [["Outcome", *NAMES]],
    }
    for label, config in zip(NAMES, CONFIGS, strict=True):
        r = report["configs"][config]
        pos = r["answerable"]
        tables["quality"].append(
            [
                label,
                *[pct(pos[k]) for k in ("recall", "mrr", "em", "f1")],
                pct(r["abstention"]),
                pct(r["faithfulness"]),
            ]
        )
        tables["cost"].append(
            [
                label,
                r["attempts"],
                r["supported"],
                *[f"{r[k]:.0f}" for k in ("p50_ms", "p95_ms")],
                *[f"{r[k]:.2f}" for k in ("calls", "query_embeddings", "rerank_batches")],
            ]
        )
        modes = r["by_mode"]
        tables["slices"].append(
            [
                label,
                *[pct(modes[k]["f1"]) for k in ("single", "multi", "distractor")],
                *[
                    pct(modes[k]["abstained"] / modes[k]["n"])
                    for k in ("unanswerable", "off_topic")
                ],
            ]
        )
        tables["joint"].append(
            [
                label,
                pos["attempted"],
                fraction(r["joint"]["none"], "YES"),
                fraction(r["joint"]["partial"], "YES"),
                fraction(r["joint"]["all"], "NO"),
            ]
        )
        tables["paired"].append(
            [label, r["gained"], r["lost"], f"{r['gained'] - r['lost']:+d}", r["rewritten"]]
        )
    for key, label in zip(OUTCOMES, OUTCOME_LABELS, strict=True):
        tables["outcomes"].append(
            [label, *[report["configs"][k]["outcomes"][key] for k in CONFIGS]]
        )
    return tables


def markdown(table):
    rows = [table[0], ["---", *(["---:"] * (len(table[0]) - 1))], *table[1:]]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def html_table(table, title):
    cols = "".join(f'<th scope="col">{escape(v)}</th>' for v in table[0])
    rows = []
    for key, *values in table[1:]:
        row = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        rows.append(f'<tr><th scope="row">{key}</th>{row}</tr>')
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(title)}"><table><thead><tr>{cols}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def findings(report):
    configs = report["configs"]
    a, b, c = (configs[k] for k in CONFIGS[:3])
    n = report["n"]
    pos = a["answerable"]["n"]
    neg = a["negatives"]
    size = report["modes"]["single"]

    def series(values):
        return " → ".join(map(str, values))

    f1 = series(pct(r["answerable"]["f1"]) for r in (a, b, c))
    abstain = series(pct(r["abstention"]) for r in (a, b, c))
    dense_multi, grade_multi, rewrite_multi, rerank_multi = (
        pct(r["by_mode"]["multi"]["f1"]) for r in (a, b, c, configs["rerank"])
    )
    wrong = series(r["outcomes"]["wrong_abstention"] for r in (a, b, c))
    no_gold = fraction(a["joint"]["none"], "YES")
    dense_reject, grade_reject, rewrite_reject = (
        fraction(r["joint"]["all"], "NO") for r in (a, b, c)
    )
    val = report["validation"]
    return {
        "lead": f"On two-hop questions, a second search raised F1 from {grade_multi} with grading alone to {rewrite_multi}. Reranking performed best at {rerank_multi}, up from {dense_multi} with dense retrieval. The comparison covers {n:,} questions and {n * len(configs):,} runs.",
        "trade": f"From Dense to Grade to Rewrite, correct abstention rose from {pct(a['abstention'])} to {pct(b['abstention'])} and stayed at {pct(c['abstention'])}. Wrong abstentions went {wrong}. Rewriting recovered some of the lost answer F1 ({f1}).",
        "population": f"{size} questions per mode. Recall, MRR, EM and F1 use {pos} answerable cases. Abstention uses {neg} negatives. Faithfulness is the share of attempted answers the judge supported.",
        "joint": f"Grading reduced the share of rejected answers when retrieval found all the evidence, but it also answered fewer questions. Among answers with all gold passages, the judge rejected {dense_reject} answers for Dense, {grade_reject} for Grade and {rewrite_reject} for Rewrite. With no gold passage retrieved, it still supported {no_gold} Dense answers.",
        "denominators": "Each fraction counts the named verdict among answers with that level of gold coverage. Only answerable questions are included. A dash means no answers in that group.",
        "control": f"Gemma 3 4B IT agreed with {val['tp'] + val['tn']} of {val['n']} held-out SQuAD controls ({pct(val['agreement'])}). It accepted {val['tp']}/{val['tp'] + val['fn']} gold answers and rejected {val['tn']}/{val['tn'] + val['fp']} plausible answers to impossible questions. The judge only scores evidence support. Retrieval, EM, F1 and abstention use source labels.",
        "lead_ko": f"두 문서가 필요한 질문에서 충분성 판정 후 한 번 더 검색하자 F1이 {grade_multi}에서 {rewrite_multi}로 올랐습니다. 리랭크는 베이스라인({dense_multi})을 넘어 가장 높은 {rerank_multi}를 기록했습니다. 질문 {n:,}건을 다섯 가지 구성으로 총 {n * len(configs):,}회 실행했습니다.",
        "trade_ko": f"베이스라인 → 충분성 판정 → 질의 재작성 순으로 기권 정확도는 {abstain}, 잘못된 기권은 {wrong}건이었습니다. 질의 재작성으로 충분성 판정 단계에서 잃은 답변 F1을 일부 회복했습니다({f1}).",
        "population_ko": f"유형별로 {size}건씩 평가했습니다. 재현율과 MRR, 완전 일치율, F1은 답변 가능 질문 {pos}건에서 계산했습니다. 기권 정확도는 답변 불가·주제 외 질문 {neg}건에서 답변을 보류한 비율입니다. 충실도는 실제 생성한 답변 중 판정 모델이 근거를 인정한 비율입니다.",
        "joint_ko": f"충분성 판정 후 근거가 부족한 답변이 줄어든 데는 전체 답변 수가 감소한 영향도 있습니다. 정답 문서를 모두 찾고도 근거 부족 판정을 받은 답변은 베이스라인 {dense_reject}건, 충분성 판정 {grade_reject}건, 질의 재작성 {rewrite_reject}건입니다. 반대로 베이스라인에서 정답 근거를 하나도 찾지 못했지만 지지 판정을 받은 답변은 {no_gold}건입니다.",
        "denominators_ko": "답변 가능한 질문만 집계했습니다. 분모는 각 조건에서 생성한 답변 수, 분자는 해당 판정을 받은 답변 수입니다. 답변이 없으면 —로 표시합니다.",
    }


KO_LABELS = {
    **dict(
        zip(
            NAMES, ["베이스라인", "충분성 판정", "질의 재작성", "하이브리드", "리랭크"], strict=True
        )
    ),
    **dict(
        zip(
            OUTCOME_LABELS,
            [
                "정답·올바른 기권",
                "잘못된 기권",
                "기권 대상에 답변",
                "오답 문서 인용",
                "근거 검색 실패",
                "근거 부족",
                "기타 불일치",
            ],
            strict=True,
        )
    ),
    "No gold · supported": "정답 근거 없음 · 지지",
    "Partial gold · supported": "일부 검색 · 지지",
    "All gold · rejected": "모두 검색 · 근거 부족",
    "Outcome": "결과",
    "System": "구성",
    "Recall@2": "재현율@2",
    "EM": "완전 일치",
    "Abstention": "기권 정확도",
    "Faithfulness": "충실도",
    "Answered": "답변 수",
    "Supported": "지지 판정",
    "LLM calls": "LLM 호출",
    "Embeddings": "질의 임베딩",
    "Reranks": "리랭크 호출",
}


def repeat_note(report, ko=False):
    runs = report["replication"]["configs"].values()
    changed = sum(r["changed_answers"] for r in runs)
    ranked = sum(r["changed_rankings"] for r in runs)
    maximum = max(r["spread"]["f1"] for r in runs) * 100
    total = report["n"] * len(runs)
    if not (changed or ranked or maximum):
        if ko:
            return f"매 단계에서 확률이 가장 높은 토큰을 선택하도록 설정하고 생성 시드를 42에서 43으로 바꿨습니다. 두 실행에서 {total:,}건의 최종 답변과 검색 순위가 모두 같았습니다."
        return f"With greedy decoding, every answer and final ranking matched across {total:,} pairs for seeds 42 and 43. F1 was identical for every configuration."
    if ko:
        return f"생성 시드를 42에서 43으로 바꿔 같은 {total:,}건을 다시 실행했습니다. 최종 답변은 {changed}건, 검색 순위는 {ranked}건 달라졌습니다. 구성별 답변 F1의 최대 차이는 {maximum:.3f}%p였습니다. 두 실행 모두 매 단계에서 확률이 가장 높은 토큰을 선택했습니다."
    return f"A second greedy pass changed the generation seed from 42 to 43. Across {total:,} paired outputs, {changed} answers and {ranked} final rankings changed. The largest absolute F1 difference across systems was {maximum:.3f} percentage points."


def results(report, ko=False):
    text = findings(report)
    t = cells(report)
    if ko:
        t = {k: [[KO_LABELS.get(x, x) for x in row] for row in rows] for k, rows in t.items()}
    suffix = "_ko" if ko else ""
    return "\n\n".join(
        [
            "**" + text["lead" + suffix] + "**",
            "모든 모델을 로컬에서 실행했습니다. Qwen3.5-4B Q4_K_M이 답변 생성·충분성 판정·질의 재작성을 맡았습니다. 임베딩에는 all-MiniLM-L6-v2, 리랭크에는 ms-marco-MiniLM-L6-v2, 충실도 판정에는 Gemma 3 4B IT를 사용했습니다."
            if ko
            else MODELS,
            "![Recall, F1 and correct abstention by configuration](docs/quality.svg)",
            "베이스라인(Dense)은 문서 두 건을 검색합니다. 충분성 판정(Grade)은 근거가 충분한지 확인하고, 질의 재작성(Rewrite)은 근거가 부족하면 다시 검색합니다. 하이브리드(Hybrid)는 BM25와 밀집 검색을 결합하고, 리랭크(Rerank)는 밀집 검색 상위 다섯 건의 순위를 다시 매깁니다."
            if ko
            else PATHS,
            text["trade" + suffix],
            markdown(t["quality"]),
            text["population" + suffix]
            + (" [판정 모델 검증]" if ko else " [Judge validation]")
            + f"({JUDGE_GUIDE})",
            "### 검색과 답변 근거가 엇갈린 경우"
            if ko
            else "### When retrieval and answer support diverge",
            text["joint" + suffix],
            markdown(t["joint"]),
            text["denominators" + suffix],
            (
                "[캘리포니아와 공항 사례 재현]"
                if ko
                else "[Inspect the California and airport cases]"
            )
            + f"({BASE}{HUB}/blob/v0.2.0/docs/reproducibility.md#inspect-a-disagreement)",
            "### 질문별 결과" if ko else "### Outcomes by question",
            markdown(t["outcomes"]),
            "![Gains and losses relative to dense retrieval](docs/paired.svg)",
            "### 응답 시간과 호출 횟수" if ko else "### Latency and calls per query",
            markdown(t["cost"]),
            f"{MACHINE} 환경에서 측정했습니다. 호출 횟수는 질문당 평균입니다. 응답 시간에서 문서 색인과 사후 판정은 제외했습니다."
            if ko
            else f"Measured on {MACHINE}. Calls are means per query. Timings exclude indexing and post-run judging.",
            repeat_note(report, ko),
        ]
    )


def svg(report, paired=False, compact=False):
    """Horizontal bars with a common zero and explicit endpoints in each panel."""
    columns = (
        [("Gained", "gained", "#006651"), ("Lost", "lost", "#a73a26")]
        if paired
        else [
            ("Recall@2", "recall", "#1559ba"),
            ("Answer F1", "f1", "#007365"),
            ("Abstention", "abstention", "#824207"),
        ]
    )
    title = (
        "Questions gained and lost vs dense retrieval"
        if paired
        else "Quality by retrieval and correction strategy"
    )
    values = report["configs"]
    maximum = max(1, max(max(v["gained"], v["lost"]) for v in values.values())) if paired else 1
    width = 276 if compact else 714 / len(columns)
    canvas = (390, 212 * len(columns)) if compact else (860, 272)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas[0]} {canvas[1]}" role="img" aria-label="{title}">',
        f"<title>{title}</title>",
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        '<g font-family="system-ui,sans-serif" font-size="17" fill="#0f223b">',
    ]
    for j, (label, key, color) in enumerate(columns):
        x = 110 if compact else 129 + width * j
        top = j * 212 if compact else 0
        parts.append(
            f'<text x="{18 if compact else x}" y="{top + 32}" font-weight="700" fill="{color}">{label}</text>'
        )
        for i, name in enumerate(CONFIGS):
            y = top + 65 + 31 * i if compact else 75 + 42 * i
            if compact or j == 0:
                parts.append(f'<text x="18" y="{y}" font-weight="600">{NAMES[i]}</text>')
            v = values[name]
            value = v[key] if key in v else v["answerable"][key]
            span = width - 95
            display = str(value) if paired else pct(value)
            parts.extend(
                [
                    f'<rect x="{x}" y="{y - 12}" width="{span}" height="12" fill="#dce4ee"/>',
                    f'<rect x="{x}" y="{y - 12}" width="{span * value / maximum:.2f}" height="12" fill="{color}"/>',
                    f'<text x="{x + width - 22}" y="{y}" text-anchor="end">{display}</text>',
                ]
            )
    return "\n".join([*parts, "</g></svg>", ""])


def release(report, repo):
    f = findings(report)
    return dedent(f"""\
    # {repo} v0.2.0

    {f["lead"]}

    {f["trade"]}

    {f["joint"]}

    {MODELS} Measured on {MACHINE}. [Judge validation]({JUDGE_GUIDE})

    [Report](https://ianlyoo.github.io/{repo}/) · [Reproduce the experiment]({BASE}{repo}/blob/v0.2.0/docs/reproducibility.md) · [Paired traces]({BASE}{HUB}/blob/v0.2.0/results/run.jsonl) · [Summary]({BASE}{HUB}/blob/v0.2.0/results/summary.json)
    """)


def trace_section(row):
    first, second = row["rounds"]
    grade, rewrite, regrade, answer = (escape(c["output"]) for c in row["calls"])
    return f"""<section><h2>Are Roger Waters and Tom Johnston both musicians?</h2>
<p>In this HotpotQA example, the second search found the musician’s biography.</p>
<ol>
<li>First search found <strong>{escape(" and ".join(first))}</strong>. The grader returned {grade}.</li>
<li>The graph searched again for “{rewrite}”.</li>
<li>Second search found <strong>{escape(" and ".join(second))}</strong>. The grader returned {regrade}.</li>
<li>The answer “{answer}” matched the reference “{escape(row["answers"][0])}”.</li>
</ol>
<p class="caption">Inspect all five paths in the trace viewer with <code>--id {escape(row["id"])}</code>.</p></section>"""


def page(report, repo, trace=None):
    f = findings(report)
    t = cells(report)
    companion = CONSOLE if repo == HUB else HUB
    title = (
        "What changes when RAG searches again?"
        if repo == HUB
        else "What can a second search recover?"
    )
    intro = (
        "A paired comparison on SQuAD 2.0 and HotpotQA."
        if repo == HUB
        else "LangGraph on SQuAD 2.0 and HotpotQA."
    )
    home = f"https://ianlyoo.github.io/{repo}/"
    source = BASE + repo
    raw = BASE + HUB + "/blob/v0.2.0/results/"
    examples = BASE + HUB + "/blob/v0.2.0/docs/reproducibility.md#inspect-a-disagreement"
    guide = source + "/blob/v0.2.0/docs/reproducibility.md"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · {repo}</title>
<meta name="description" content="{escape(intro + " " + f["lead"])}">
<link rel="canonical" href="{home}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{escape(f["lead"])}">
<meta property="og:type" content="article">
<meta property="og:url" content="{home}">
<meta property="og:image" content="{home}assets/social-preview.png">
<meta property="og:image:width" content="1280">
<meta property="og:image:height" content="640">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="styles.css">
</head>
<body>
<a class="skip" href="#main">Skip to results</a>
<header><nav><a href="{source}">{repo}</a><a href="{source}/releases/tag/v0.2.0">v0.2.0</a>
<a href="{source}/blob/v0.2.0/README.ko.md" lang="ko">한국어</a></nav></header>
<main id="main">
<h1>{title}</h1>
<p class="intro">{intro} {f["lead"]}</p>
<nav class="links"><a href="{guide}">Reproduce</a><a href="{raw}run.jsonl">Run log</a><a href="{raw}summary.json">Summary JSON</a><a href="https://ianlyoo.github.io/{companion}/">{companion}</a></nav>
<figure><picture><source media="(max-width: 600px)" srcset="quality-mobile.svg"><img src="quality.svg" width="860" height="272" alt="Recall, F1 and abstention for each system, tabulated below."></picture></figure>
<p class="caption">{MODELS}</p>
{trace_section(trace) if repo == CONSOLE else ""}
<section><h2>Five paths through the same questions</h2>
<p>{PATHS}</p>
<p>{f["trade"]}</p>
{html_table(t["quality"], "Retrieval and answer quality")}
<p class="caption">{f["population"]} <a href="{JUDGE_GUIDE}">Judge validation</a></p></section>
<section><h2>Answer quality by question type</h2>
{html_table(t["slices"], "Mode breakdown")}
<p class="caption">The first three columns report token F1. The last two show correct abstention on impossible and out-of-domain questions.</p></section>
<section><h2>Evidence and answer support</h2>
<p>{f["joint"]} <a href="{examples}">Inspect the California and airport cases</a></p>
{html_table(t["joint"], "Judge support by gold passage coverage")}
<p class="caption">{f["denominators"]}</p></section>
<section><h2>Which answers changed?</h2>
<p>A gain means an incorrect result became an exact match or a correct abstention. A loss is the reverse. Both are relative to Dense.</p>
<figure><picture><source media="(max-width: 600px)" srcset="paired-mobile.svg"><img src="paired.svg" width="860" height="272" alt="Gains and losses against Dense, tabulated below."></picture></figure>
{html_table(t["paired"], "Paired outcomes")}</section>
<section><h2>Where each run ended</h2>
{html_table(t["outcomes"], "Mutually exclusive outcomes")}
<p class="caption">Each question contributes once. A distractor is a wrong answer found verbatim only in non-gold passages. Retrieval miss includes partial retrieval. <a href="{guide}#outcomes">Classification rules</a></p></section>
<section><h2>Latency and inference</h2>
{html_table(t["cost"], "Latency and inference per question")}
<p class="caption">Measured on {MACHINE}. Wall time includes online retrieval and graph execution. Calls, query embeddings and reranker batches are means per question. Indexing and post-run judging are separate.</p></section>
<section><h2>Reproduce the comparison</h2>
<p>{repeat_note(report)} <a href="{raw}seed-43.jsonl">Second run</a></p>
<p>Replay the measured numbers from the raw logs in Python or run the graph and judge locally. <a href="{guide}">Commands, model pins and scoring rules</a></p>
<p class="caption">SQuAD 2.0 by Rajpurkar, Jia and Liang · HotpotQA by Yang et al. · Wikipedia contributors · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></p></section>
</main>
<footer><a href="{source}">View on GitHub</a><a href="#main">Back to results</a></footer>
</body>
</html>
"""
