# Reproducing v0.2.0

Start with the two tagged repositories side by side, Python 3.12 and the virtual environment in the [README](../README.md). Run commands in the evaluation repository. The saved run is the exact replay path, including measured latencies. Fresh inference measures the local runtime and hardware.

## Check the recorded run

```bash
python -m eval.verify --console ../rag-ops-console
python -m eval.dataset
python -m eval.verify --console ../rag-ops-console --data .cache/data
```

The first command checks the IDs and configuration pairings and diffs the summary, Markdown result blocks, desktop and mobile charts, Pages and release notes. The second rebuilds all splits from pinned sources. The last also checks gold labels, candidate membership, literal answer occurrences, judge input digests and validation targets. A difference exits nonzero. CI exercises the local repository checks on Python 3.12.

## Generate a new run

Use an empty output directory. The experiment uses [llama.cpp 8642541b2](https://github.com/ggml-org/llama.cpp/tree/8642541b2), a single slot, 2,048-token context, thinking off, greedy decoding, seed 42. The recorded run used Apple M6 with 32 GB of unified memory and Metal. The answer model and judge load in sequence. The runtime resolves the exact model URLs and checks file hashes in [eval/local.py](../eval/local.py).

```bash
python -m pip install -r ../rag-ops-console/requirements.txt
export PYTHONPATH="$PWD/../rag-ops-console"
python -m eval.smoke
mkdir -p .cache/experiment
python -m eval.runner --out .cache/experiment/traces.jsonl
python -m eval.judge --traces .cache/experiment/traces.jsonl --out .cache/experiment/run.jsonl
python -m eval.judge --out .cache/experiment/validation.jsonl
python -m eval.runner --seed 43 --out .cache/experiment/seed-43.jsonl
python -m eval.summary .cache/experiment/run.jsonl --repeat .cache/experiment/seed-43.jsonl --validation .cache/experiment/validation.jsonl --data .cache/data > .cache/experiment/summary.json
```

For a pilot, pass `--pilot` to the runner and trace judge. `--limit 5` selects the first balanced block. The smoke command rebuilds data and runs one such block through both models, then scores four controls. It writes each run in a fresh folder under `.cache`.

| Stage | Weights | Revision |
|---|---|---|
| Dense embedding | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Cross-encoder | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Answer, grade, rewrite | [Qwen3.5-4B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | `e87f176479d0855a907a41277aca2f8ee7a09523` |
| Evidence judge | [Gemma 3 4B IT Q4_K_M](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) | `5a3566e716d80f709ed7b79817eaf7733d2a1fce` |

The primary tables use seed 42. A second generation run with seed 43 checks repeatability under greedy decoding. The comparison pairs IDs and configurations, counts exact changes to answer strings and final top-two ID lists, and reports the absolute difference between the two scores for each gold metric in the summary. Only the first pass is judged.

## Selection

The [manifest](../data/manifest.json) records the source URLs with revisions, source hashes, sampling seed, ordered IDs and canonical JSONL digests. Each question has a closed pool of ten passages. The graph sees the question and passages only. Scores refer to these pools. The [builder](../eval/dataset.py) bounds passage length, removes repeated questions, excludes held-out science topics from the in-domain SQuAD pool and interleaves the five modes.

| Mode | Candidates and target |
|---|---|
| Single | SQuAD dev gold paragraph and nine from other articles |
| Multi | HotpotQA distractor validation with two distinct gold titles and eight distractors |
| Distractor | SQuAD gold paragraph and nine from its own article |
| Unanswerable | SQuAD impossible question, its original paragraph and nine other-article negatives. The label comes from the source paragraph |
| Off-topic | Held-out science question paired with history and government articles. All original reference strings must be absent |

The 20 pilot questions are disjoint from the benchmark. Judge prompt selection and validation use separate SQuAD IDs. Each validation control pairs an original paragraph with its question and either a gold span or an annotated plausible answer to an impossible question.

## Retrieval and scoring

MiniLM uses masked mean pooling, unit normalization and cosine similarity over 256-token inputs. Dense ranking breaks ties by passage ID. Hybrid adds reciprocal ranks with constant 10 from BM25 (k1 1.5, b 0.75) and dense search. The cross-encoder scores the first five dense hits with a 384-token limit. Grade accepts or rejects the pair. Rewrite replaces the query once after rejection and regrades the new pair against the original question.

- Recall@2 averages the fraction of gold IDs returned on the final search. MRR@2 uses the first gold rank and zero for no hit. Abstaining does not erase a retrieval.
- Exact match and multiset token F1 take the best reference after lowercasing and removing ASCII punctuation, English articles and extra whitespace. An abstention scores zero on an answerable case. Correct abstention is measured on negatives only.
- Faithfulness uses a [binary evidence prompt](../eval/judge.py) on every nonempty answer, including answers to negatives. The judge sees the original question, final passages and answer. Identical prompts share a verdict by SHA-256. A dash means there were no answers to judge.
- The joint table restricts both signals to attempted answers on answerable questions. Gold coverage can be zero, partial or complete. The judge can support an answer even when no annotated passage was retrieved. This measures divergence from annotated coverage, not an independent audit of every distractor.
- Latency measures each graph invocation in a single sequential run, including query embedding and optional reranking. The median and nearest-rank 95th percentile exclude corpus indexing, weight loading and judging. LLM calls count answer, grade and rewrite generations. Embedding and reranker batches are listed separately.

## Judge validation

<!-- results -->
Gemma 3 4B IT agreed with 71 of 100 held-out SQuAD controls (71.0%). It accepted 50/50 gold answers and rejected 21/50 plausible answers to impossible questions. The judge only scores evidence support. Retrieval, EM, F1 and abstention use source labels.
<!-- /results -->

The [control log](../results/validation.jsonl) records the expected label and the binary verdict for each control. Use `python -m eval.verify --data .cache/data` after rebuilding the data to match every label and prompt digest to its source. The judge used temperature zero. A supported answer can still differ from the reference.

## Outcomes

Each case contributes once, in order. A negative is correct only on abstention. An answerable case is correct on exact match. Otherwise classify an empty answer as a wrong abstention, a verbatim case-insensitive answer found only in retrieved non-gold passages as a distractor, incomplete gold coverage as a retrieval miss, and a judge rejection as unsupported. Remaining mismatches include supported paraphrases. The joint table counts judge responses independently of this priority.

## Adapter

`eval.runner.run(rows, configs, system, destination, model, seed)` calls `system(question, docs, config)`. Return `answer` (empty for abstention), `retrieved` (two IDs in rank order), `rounds` (ranked lists ending in that pair) and `calls` (stage and raw output per model call). Document IDs are scoped to the question. Use `eval.judge` for support and `eval.summary.aggregate` for a single configuration. The publication check additionally requires the five release configurations and pinned IDs.

## Inspect a disagreement

Run these commands from the evaluation repository, with the console on PYTHONPATH. The trace viewer reads the paired log without starting a model.

```bash
python -m monitor.dashboard results/run.jsonl --id 5705eee952bb8914006896df
python -m monitor.dashboard results/run.jsonl --id 5a8e296f554299068b959e71
```

Both dense answers received a positive support verdict without a match to the annotated passage IDs. In the California case, the answer was “Southern California” and the reference was “Alta California”. In the airport case the answer matched “United States”. The source question mentions Washington Dulles and the Baltimore–Washington area, but HotpotQA marks the articles “North Koolaupoko, Hawaii” and “Kaneohe, Hawaii” as supporting evidence. The benchmark keeps those original labels. This explains how an exact answer can coincide with a retrieval miss under title-based scoring.
