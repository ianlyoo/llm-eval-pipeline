# llm-eval-pipeline

[English](README.md) · [벤치마크 리포트](https://ianlyoo.github.io/llm-eval-pipeline/) · [v0.2.0](https://github.com/ianlyoo/llm-eval-pipeline/releases/tag/v0.2.0) · [CI](https://github.com/ianlyoo/llm-eval-pipeline/actions/workflows/ci.yml)

검색 충분성 판정, 2차 검색, 두 가지 리트리버 변경이 RAG 답변에 미치는 영향을 측정합니다. 이 오프라인 평가기는 동일한 질문에 대해 [LangGraph 콘솔](https://github.com/ianlyoo/rag-ops-console/tree/v0.2.0)을 실행하고 각 판단의 근거를 기록합니다.

<!-- results -->
**두 문서가 필요한 질문에서 충분성 판정 후 한 번 더 검색하자 F1이 26.3%에서 40.1%로 올랐습니다. 리랭크는 베이스라인(42.7%)을 넘어 가장 높은 50.8%를 기록했습니다. 질문 750건을 다섯 가지 구성으로 총 3,750회 실행했습니다.**

모든 모델을 로컬에서 실행했습니다. Qwen3.5-4B Q4_K_M이 답변 생성·충분성 판정·질의 재작성을 맡았습니다. 임베딩에는 all-MiniLM-L6-v2, 리랭크에는 ms-marco-MiniLM-L6-v2, 충실도 판정에는 Gemma 3 4B IT를 사용했습니다.

![Recall, F1 and correct abstention by configuration](docs/quality.svg)

베이스라인(Dense)은 문서 두 건을 검색합니다. 충분성 판정(Grade)은 근거가 충분한지 확인하고, 질의 재작성(Rewrite)은 근거가 부족하면 다시 검색합니다. 하이브리드(Hybrid)는 BM25와 밀집 검색을 결합하고, 리랭크(Rerank)는 밀집 검색 상위 다섯 건의 순위를 다시 매깁니다.

베이스라인 → 충분성 판정 → 질의 재작성 순으로 기권 정확도는 72.0% → 97.3% → 97.3%, 잘못된 기권은 69 → 255 → 223건이었습니다. 질의 재작성으로 충분성 판정 단계에서 잃은 답변 F1을 일부 회복했습니다(73.7% → 39.7% → 45.8%).

| 구성 | 재현율@2 | MRR@2 | 완전 일치 | F1 | 기권 정확도 | 충실도 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 베이스라인 | 86.1% | 93.2% | 66.2% | 73.7% | 72.0% | 86.9% |
| 충분성 판정 | 86.1% | 93.2% | 35.6% | 39.7% | 97.3% | 96.1% |
| 질의 재작성 | 88.9% | 92.7% | 40.9% | 45.8% | 97.3% | 95.7% |
| 하이브리드 | 88.1% | 94.8% | 67.6% | 75.7% | 73.3% | 87.1% |
| 리랭크 | 88.8% | 96.6% | 67.6% | 76.2% | 71.3% | 85.3% |

유형별로 150건씩 평가했습니다. 재현율과 MRR, 완전 일치율, F1은 답변 가능 질문 450건에서 계산했습니다. 기권 정확도는 답변 불가·주제 외 질문 300건에서 답변을 보류한 비율입니다. 충실도는 실제 생성한 답변 중 판정 모델이 근거를 인정한 비율입니다. [판정 모델 검증](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#judge-validation)

### 검색과 답변 근거가 엇갈린 경우

충분성 판정 후 근거가 부족한 답변이 줄어든 데는 전체 답변 수가 감소한 영향도 있습니다. 정답 문서를 모두 찾고도 근거 부족 판정을 받은 답변은 베이스라인 19/338건, 충분성 판정 7/187건, 질의 재작성 9/215건입니다. 반대로 베이스라인에서 정답 근거를 하나도 찾지 못했지만 지지 판정을 받은 답변은 2/6건입니다.

| 구성 | 답변 수 | 정답 근거 없음 · 지지 | 일부 검색 · 지지 | 모두 검색 · 근거 부족 |
| --- | ---: | ---: | ---: | ---: |
| 베이스라인 | 381 | 2/6 | 24/37 | 19/338 |
| 충분성 판정 | 195 | — | 7/8 | 7/187 |
| 질의 재작성 | 227 | — | 11/12 | 9/215 |
| 하이브리드 | 394 | 4/8 | 22/37 | 23/349 |
| 리랭크 | 398 | 2/6 | 20/38 | 27/354 |

답변 가능한 질문만 집계했습니다. 분모는 각 조건에서 생성한 답변 수, 분자는 해당 판정을 받은 답변 수입니다. 답변이 없으면 —로 표시합니다.

[캘리포니아와 공항 사례 재현](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#inspect-a-disagreement)

### 질문별 결과

| 결과 | 베이스라인 | 충분성 판정 | 질의 재작성 | 하이브리드 | 리랭크 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 정답·올바른 기권 | 514 | 452 | 476 | 524 | 518 |
| 잘못된 기권 | 69 | 255 | 223 | 56 | 52 |
| 기권 대상에 답변 | 84 | 8 | 8 | 80 | 86 |
| 오답 문서 인용 | 7 | 0 | 0 | 10 | 11 |
| 근거 검색 실패 | 17 | 3 | 6 | 15 | 14 |
| 근거 부족 | 5 | 2 | 3 | 4 | 8 |
| 기타 불일치 | 54 | 30 | 34 | 61 | 61 |

![Gains and losses relative to dense retrieval](docs/paired.svg)

### 응답 시간과 호출 횟수

| 구성 | 답변 수 | 지지 판정 | p50 ms | p95 ms | LLM 호출 | 질의 임베딩 | 리랭크 호출 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 베이스라인 | 465 | 404 | 407 | 683 | 1.00 | 1.00 | 0.00 |
| 충분성 판정 | 203 | 195 | 401 | 948 | 1.27 | 1.00 | 0.00 |
| 질의 재작성 | 235 | 225 | 1129 | 1849 | 2.77 | 1.73 | 0.00 |
| 하이브리드 | 474 | 413 | 411 | 704 | 1.00 | 1.00 | 0.00 |
| 리랭크 | 484 | 413 | 456 | 784 | 1.00 | 1.00 | 1.00 |

Apple M6, 32 GB, llama.cpp with Metal 환경에서 측정했습니다. 호출 횟수는 질문당 평균입니다. 응답 시간에서 문서 색인과 사후 판정은 제외했습니다.

매 단계에서 확률이 가장 높은 토큰을 선택하도록 설정하고 생성 시드를 42에서 43으로 바꿨습니다. 두 실행에서 3,750건의 최종 답변과 검색 순위가 모두 같았습니다.
<!-- /results -->

## 공개 수치 검증

Python 3.12 환경에서 [원본 트레이스](results/run.jsonl)와 [Judge 대조군](results/validation.jsonl)을 재생해 수치를 검증합니다. 별도의 모델이나 인증 정보는 필요하지 않습니다.

```bash
git clone --branch v0.2.0 https://github.com/ianlyoo/llm-eval-pipeline.git
git clone --branch v0.2.0 https://github.com/ianlyoo/rag-ops-console.git
cd llm-eval-pipeline
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m eval.verify --console ../rag-ops-console
```

## 실험 실행

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/8642541b2)의 Metal 또는 CPU 빌드를 설치하고 `llama-server`가 PATH에서 실행되도록 설정합니다. 최초 실행 시 고정된 데이터셋과 가중치가 `.cache/`에 다운로드됩니다. 스모크 실행은 5개 모드와 5개 구성을 모두 수행한 뒤 Judge 대조군 4건을 검증합니다.

```bash
python -m pip install -r ../rag-ops-console/requirements.txt
export PYTHONPATH="$PWD/../rag-ops-console"
python -m eval.smoke
python -m eval.verify --console ../rag-ops-console --data .cache/data
```

[전체 실행 및 지표 정의](docs/reproducibility.md) · [요약 JSON](results/summary.json) · [선별 매니페스트](data/manifest.json)

## 다른 시스템 평가

[run](eval/runner.py)에 callable을 전달하면 다른 시스템도 동일 조건으로 평가할 수 있습니다. 인자로는 질문, 후보 패시지 딕셔너리, 구성 이름만 전달됩니다. 짧은 답변(기권 시 빈 문자열), 순위별 패시지 ID, 검색 라운드, 모델 호출 시퀀스를 반환하면 평가기가 호출 이후 정답 라벨과 지연 시간을 기록합니다. 전체 트레이스 규격은 [콘솔 어댑터](https://github.com/ianlyoo/rag-ops-console/blob/v0.2.0/graph/nodes.py)에서 확인할 수 있습니다.

## 데이터 및 출처

Rajpurkar, Jia, Liang의 [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)과 Yang 등의 [HotpotQA](https://hotpotqa.github.io/)는 Wikipedia 기여자들의 패시지를 사용합니다. 선별된 데이터셋, 재구성된 문맥 및 파생 데이터는 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 라이선스로 배포됩니다. 원본 리비전과 질문 ID는 매니페스트에 수록되어 있습니다. 코드는 [MIT](LICENSE) 라이선스를 따릅니다.
