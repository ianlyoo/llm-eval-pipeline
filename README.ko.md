<h1><a href="https://ianlyoo.github.io/llm-eval-pipeline/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/banner.dark.webp"><img alt="llm-eval-pipeline: checks an LLM or RAG setup before and after a change, and will not report an improvement nobody measured. 4 stages: synthetic QA, rule and proxy scoring, an LLM judge, lm-eval-harness. Opens the project page." src="assets/readme/banner.light.webp" width="836"></picture></a></h1>

[English](README.md)

[![CI](https://github.com/ianlyoo/llm-eval-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/ianlyoo/llm-eval-pipeline/actions/workflows/ci.yml)

LLM이나 RAG 구성을 바꾸기 전과 후에 합성 질문으로 검사하는 오프라인 파이프라인입니다. 측정하지 않은 개선은 보고하지 않도록 만들었습니다.

**[프로젝트 페이지](https://ianlyoo.github.io/llm-eval-pipeline/)** · [MIT 라이선스](LICENSE) · [릴리스 v0.1.0](https://github.com/ianlyoo/llm-eval-pipeline/releases/tag/v0.1.0)

<a href="https://ianlyoo.github.io/llm-eval-pipeline/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screen.dark.webp"><img alt="Pipeline, offline, before and after: 1 synthetic QA, 2 rule and proxy scoring, 3 LLM judge, optional, 4 lm-eval-harness before/after. The compare step needs 2 runs measured separately, or it exits with an error." src="assets/readme/screen.light.webp" width="836"></picture></a>

> 온라인 쪽은 [rag-ops-console](https://github.com/ianlyoo/rag-ops-console)이 맡습니다.

## 빠른 시작 — synthetic-data와 llm-evaluation

```bash
gh release download v0.1.0 --pattern "*.tgz" --repo ianlyoo/llm-eval-pipeline
npm install ./llm-eval-pipeline-*.tgz
```

```bash
git clone https://github.com/ianlyoo/llm-eval-pipeline.git
cd llm-eval-pipeline
bun install --frozen-lockfile
bun run build
```

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

```bash
python -m eval.synthetic_data --chunks data/chunks.jsonl --output data/synthetic_qa.jsonl --count 50 --seed 42
python -m eval.metrics
```

## 활용 사례 — self-evolution과 offline-evaluation

- 오답 기반 다음 배치 합성데이터 생성
- Rule과 LLM Judge를 통한 근거 충분성 검증
- Pytorch + lm-eval harness로 학습 전후 정량 비교
- Deterministic proxy 지표로 CI 회귀 검증

## 아키텍처 — llm-judge 파이프라인

`청크 → 합성데이터 → Rule 필터 → LLM Judge → taxonomy → lm-eval`

- `eval/synthetic_data.py` — 6종 템플릿, `source_chunks` 필수
- `eval/rule_filter.py` — 결정론적 검증
- `eval/llm_judge.py` — 근거 충분성 판정
- `eval/metrics.py` — taxonomy 집계
- `eval/pytorch_experiment.py` — lm-eval 전후 비교

## 벤치마크 — 측정된 워크로드에서의 lm-eval 하네스 평가

측정된 베이스라인 (Deterministic proxy, 50 샘플, seed 42): `Hit@5 0.66 / faithfulness 0.8034`. Target은 투영치이며 의도적으로 미제공입니다.

Limitations adjacent to benchmark: synthetic seed 42, one run per condition, 50 samples, token-overlap proxy, no training improvement measured, `out/improved_metrics.json` 없음 — fail-closed, policy may change, no billing.

## 라이선스

MIT — [LICENSE](LICENSE)를 참고하세요.
