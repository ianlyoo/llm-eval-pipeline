# llm-eval-pipeline

[한국어](README.ko.md) · [Benchmark report](https://ianlyoo.github.io/llm-eval-pipeline/) · [v0.2.0](https://github.com/ianlyoo/llm-eval-pipeline/releases/tag/v0.2.0) · [CI](https://github.com/ianlyoo/llm-eval-pipeline/actions/workflows/ci.yml)

Measure how retrieval grading, a second search and two changes to the retriever affect RAG answers. This offline evaluator runs the [LangGraph console](https://github.com/ianlyoo/rag-ops-console/tree/v0.2.0) on identical questions and keeps the evidence for each decision.

<!-- results -->
**On two-hop questions, a second search raised F1 from 26.3% with grading alone to 40.1%. Reranking performed best at 50.8%, up from 42.7% with dense retrieval. The comparison covers 750 questions and 3,750 runs.**

All models ran locally. Qwen3.5-4B Q4_K_M graded retrieval, rewrote queries and answered questions. The pipeline used all-MiniLM-L6-v2 for embeddings, ms-marco-MiniLM-L6-v2 for reranking and Gemma 3 4B IT for judging answer support.

![Recall, F1 and correct abstention by configuration](docs/quality.svg)

Dense (baseline) retrieves two passages. Grade checks whether they suffice. Rewrite tries a second search after a failed check. Hybrid combines BM25 and dense ranks. Rerank applies a cross-encoder to the top five dense hits.

From Dense to Grade to Rewrite, correct abstention rose from 72.0% to 97.3% and stayed at 97.3%. Wrong abstentions went 69 → 255 → 223. Rewriting recovered some of the lost answer F1 (73.7% → 39.7% → 45.8%).

| System | Recall@2 | MRR@2 | EM | F1 | Abstention | Faithfulness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 86.1% | 93.2% | 66.2% | 73.7% | 72.0% | 86.9% |
| Grade | 86.1% | 93.2% | 35.6% | 39.7% | 97.3% | 96.1% |
| Rewrite | 88.9% | 92.7% | 40.9% | 45.8% | 97.3% | 95.7% |
| Hybrid | 88.1% | 94.8% | 67.6% | 75.7% | 73.3% | 87.1% |
| Rerank | 88.8% | 96.6% | 67.6% | 76.2% | 71.3% | 85.3% |

150 questions per mode. Recall, MRR, EM and F1 use 450 answerable cases. Abstention uses 300 negatives. Faithfulness is the share of attempted answers the judge supported. [Judge validation](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#judge-validation)

### When retrieval and answer support diverge

Grading reduced the share of rejected answers when retrieval found all the evidence, but it also answered fewer questions. Among answers with all gold passages, the judge rejected 19/338 answers for Dense, 7/187 for Grade and 9/215 for Rewrite. With no gold passage retrieved, it still supported 2/6 Dense answers.

| System | Answered | No gold · supported | Partial gold · supported | All gold · rejected |
| --- | ---: | ---: | ---: | ---: |
| Dense | 381 | 2/6 | 24/37 | 19/338 |
| Grade | 195 | — | 7/8 | 7/187 |
| Rewrite | 227 | — | 11/12 | 9/215 |
| Hybrid | 394 | 4/8 | 22/37 | 23/349 |
| Rerank | 398 | 2/6 | 20/38 | 27/354 |

Each fraction counts the named verdict among answers with that level of gold coverage. Only answerable questions are included. A dash means no answers in that group.

[Inspect the California and airport cases](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#inspect-a-disagreement)

### Outcomes by question

| Outcome | Dense | Grade | Rewrite | Hybrid | Rerank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct | 514 | 452 | 476 | 524 | 518 |
| Wrong abstention | 69 | 255 | 223 | 56 | 52 |
| False answer | 84 | 8 | 8 | 80 | 86 |
| Distractor | 7 | 0 | 0 | 10 | 11 |
| Retrieval miss | 17 | 3 | 6 | 15 | 14 |
| Unsupported | 5 | 2 | 3 | 4 | 8 |
| Other mismatch | 54 | 30 | 34 | 61 | 61 |

![Gains and losses relative to dense retrieval](docs/paired.svg)

### Latency and calls per query

| System | Answered | Supported | p50 ms | p95 ms | LLM calls | Embeddings | Reranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 465 | 404 | 407 | 683 | 1.00 | 1.00 | 0.00 |
| Grade | 203 | 195 | 401 | 948 | 1.27 | 1.00 | 0.00 |
| Rewrite | 235 | 225 | 1129 | 1849 | 2.77 | 1.73 | 0.00 |
| Hybrid | 474 | 413 | 411 | 704 | 1.00 | 1.00 | 0.00 |
| Rerank | 484 | 413 | 456 | 784 | 1.00 | 1.00 | 1.00 |

Measured on Apple M6, 32 GB, llama.cpp with Metal. Calls are means per query. Timings exclude indexing and post-run judging.

With greedy decoding, every answer and final ranking matched across 3,750 pairs for seeds 42 and 43. F1 was identical for every configuration.
<!-- /results -->

## Verify the published numbers

Python 3.12. Replay uses the [raw traces](results/run.jsonl) and [judge controls](results/validation.jsonl). It needs no model or credentials.

```bash
git clone --branch v0.2.0 https://github.com/ianlyoo/llm-eval-pipeline.git
git clone --branch v0.2.0 https://github.com/ianlyoo/rag-ops-console.git
cd llm-eval-pipeline
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m eval.verify --console ../rag-ops-console
```

## Run the experiment

Install a Metal or CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/8642541b2) with `llama-server` on PATH. The first launch downloads the pinned data and weights into `.cache/`. The smoke run covers all five modes and all five configurations, then checks four judge controls.

```bash
python -m pip install -r ../rag-ops-console/requirements.txt
export PYTHONPATH="$PWD/../rag-ops-console"
python -m eval.smoke
python -m eval.verify --console ../rag-ops-console --data .cache/data
```

[Full run and metric definitions](docs/reproducibility.md) · [Summary JSON](results/summary.json) · [Selection manifest](data/manifest.json)

## Evaluate another system

Pass a callable to [run](eval/runner.py). It receives only the question, a dictionary of candidate passages and a configuration name. Return the short answer (empty to abstain), ranked passage IDs, retrieval rounds and the sequence of model calls. The evaluator adds the gold labels and latency after the call. [The console adapter](https://github.com/ianlyoo/rag-ops-console/blob/v0.2.0/graph/nodes.py) shows the full trace contract.

## Data and attribution

Rajpurkar, Jia and Liang, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) and Yang et al., [HotpotQA](https://hotpotqa.github.io/) use passages by Wikipedia contributors. The selection, regrouped contexts and derived data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Source revisions and question IDs are in the manifest. Code is [MIT](LICENSE).
