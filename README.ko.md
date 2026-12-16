<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**[English (`README.md`)](README.md) · 한국어**

**한국어 감성언어 기반 CMF(Color · Material · Finish) 탐색, 개인 의도 스캐폴딩(Track A), 그리고 디자인 팀의 공동 판단 기준 형성·전이(Track B)를 지원하는 무의존성 로컬 HCI 연구 시스템**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Core-1b4965?style=flat-square)](#빠른-실행)
[![Zero Core Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-235c44?style=flat-square)](#빠른-실행)
[![Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%200o600-8f5d14?style=flat-square)](#시스템-아키텍처-및-프라이버시-경계)
[![Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-a63d24?style=flat-square)](#두-연구-트랙-한눈에-보기)

**[처음이라면: 5분 안내 (`docs/guide.ko.md`)](docs/guide.ko.md)** · [5분 만에 이해하기](#5분-만에-이해하기) · [왜 필요한가](#왜-필요한가) · [전체 파이프라인](#전체-파이프라인) · [두 연구 트랙](#두-연구-트랙-한눈에-보기) · [검증된 정량 근거](#검증된-정량-근거) · [논문 피규어](docs/assets/paper/) · [빠른 실행](#빠른-실행) · [상세 안내 (`STUDIO.md`)](STUDIO.md)

</div>

---

## 5분 만에 이해하기

> **한 줄 요약:** 디자이너가 "차분하고 고급스럽게" 같은 **느낌 단어**로 소재를 고를 때, AI가 대신 골라 주는 것이 아니라 **사람과 팀이 스스로 쓸 수 있는 판단 기준**을 만들도록 돕습니다. 그 기준이 **도구를 끈 뒤에도 남는지** 확인하는 연구입니다.

<p align="center">
  <img src="docs/assets/explain/explain-01-problem.svg" alt="문제: 말과 실제 소재가 맞아떨어지지 않는다" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/explain/explain-02-how.svg" alt="사용 흐름 5단계: 검색 엔진(기반) → 스캐폴딩(핵심 기여) → 전이(측정 대상)" width="100%" />
</p>

| 질문 | 짧은 답 |
|---|---|
| 무엇을 만드나? | 소재 시편 182개를 글과 사진으로 찾아 주고, 비교·되묻기·반론으로 **판단 기준을 다듬게 돕는** 로컬 웹 스튜디오 |
| 누구를 위한 것인가? | 혼자 쓰는 디자이너(**Track A**)와 함께 결정하는 디자인 팀(**Track B**) |
| 무엇이 새로운가? | 검색 정확도가 아니라, 도구를 끈 뒤에도 **사람에게 남는 기준(전이)** 을 목표로 설계하고 측정함 |
| 지금 어디까지 왔나? | 검색 엔진과 두 스튜디오는 완성됐고, 오프라인 검증도 끝났습니다. **사람 대상 파일럿**이 다음 단계입니다 |

두 트랙, 검색 엔진 안쪽, 지금까지의 결과, 로드맵은 **[5분 안내 문서 (`docs/guide.ko.md`)](docs/guide.ko.md)** 에 그림과 용어 사전으로 정리돼 있습니다. 아래부터는 연구자용 상세 내용입니다.

---

## 왜 필요한가

제품 손잡이를 ***"차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"*** 만들자고 할 때, 단순 키워드 검색과 팀 평균 추천은 세 가지 지점에서 무너집니다.

| 실제 CMF 탐색의 난점 | 일반 도구에서 발생하는 실패 | 이 스튜디오의 해결 방식 |
|---|---|---|
| **부정·비교 표현의 역전** | 문자 n-gram BM25가 `차갑지`를 `차가운`으로 매칭해 **Top-5 중 4건이 차가운·병원 오답**으로 채워집니다. | 한국어 부정어 절 분리·감점으로 Top-5 냉감 오답을 **`4/5 → 0/5`**로 제거하고 제외 시편은 *가까운 반례*로 분리합니다. |
| **암묵적인 개인 취향** | 추상 단어만으로는 물리 경계가 드러나지 않습니다(1명 응답 Top-1 **`10.8%`** vs 10명 **`64.5%`**). | **단일 구조속성 대비쌍**(`Leather-like vs Rubber-like`, `0/3 → 3/3`), **첫 선택 후 AI 가설 공개**, 원클릭 필터 반영, 블라인드 전이 검증. |
| **숨어 있는 팀 불일치** | 팀원들이 같은 단어를 쓰고도 다른 시편을 고르거나, 같은 시편을 정반대 이유로 선택합니다. | **멀티 기기 블라인드 제출 → 동시 공개**, 2×2 불일치 진단(어휘 + `BGE-M3` 유사도), **경계 반례(Rule-Breaker)** 규칙 검증, 독립 심사. |

---

## 전체 파이프라인

<p align="center">
  <img src="docs/assets/pipeline-flow.svg" alt="Multimodal CMF 전체 파이프라인 흐름도 — 공통 검색 코어와 Track A·B" width="100%" />
</p>
<p align="center"><sub><b>파이프라인.</b> 공통 검색 코어(입력 → 부정어 분리·중복 제거 → 하이브리드 랭킹)가 Track A(개인)와 Track B(팀)로 이어집니다.</sub></p>

<p align="center">
  <img src="docs/assets/rag-rerank-flow.svg" alt="파인튜닝 임베딩 + 3단 리랭킹 + 인용 잠금 멀티모달 RAG 흐름도" width="100%" />
</p>
<p align="center"><sub><b>검색 스택.</b> 튜닝된 텍스트·사진 임베딩 → 3단 리랭킹 → 검색된 시편 ID만 인용할 수 있는 RAG.</sub></p>

---

## 두 연구 트랙 한눈에 보기

<p align="center">
  <img src="docs/assets/explain/explain-03-tracks.svg" alt="Track A 개인 의도 스캐폴딩 vs Track B 팀 공동 기준 정렬, 2×2 차이 진단" width="100%" />
</p>
<p align="center"><sub><b>두 트랙.</b> Track A는 먼저 직접 고른 뒤 AI 추측을 공개하고, Track B는 각자 몰래 고른 뒤 동시에 공개해 2×2 표로 "같은 말, 다른 시편"을 찾습니다.</sub></p>

| 구분 | Track A · 개인 의도 스튜디오 (`Ind`) | Track B · 팀 공동 기준 스튜디오 (`Grp`) |
|---|---|---|
| **핵심 목표** | 막연한 개인 취향을 타인이 이해하고 재현할 수 있는 명시적 CMF 브리프로 구체화 | 숨은 팀 불일치를 드러내고 조건부 규칙을 합의해 도구 제거 후에도 일관 적용 |
| **시스템 개입** | 부정어 분리 RRF · 물리 클러스터 중복 제거(`190→182`) · 단일속성 대비쌍 · **QBC 가설 위원회(`hypothesis_committee`, 첫 선택 전 잠금)** · **64d/EG2 시각 RRF 및 인용 잠금 RAG(`cmf/rag.py`)** · **UX v2.1** (3단계 여정 바·카테고리 필터·다음 단계 리본) | 멀티 기기 전용 초대 링크(`403` 격리·4초 동기화) · 동시 공개 · 2×2 진단(어휘 + `BGE-M3`) · **NLP 범위/속성 충돌·어휘 브리지** · Hit/Jaccard/Brier |
| **사람의 통제** | 사진 포커스 핀 `(x, y)` · **드래그·붙여넣기 참고사진** · **`1`/`2` 대비 단축키** · 가설·반론(Devil's Advocate) `승인/수정/거절` · 원클릭 필터 · **Undo 스택** | `AI 초안 → 팀 승인` 규칙(`v1→v2`) · **다원적 소수의견 보존 감사** · `scope` 가중 **경계 반례(Rule-Breaker)** · 정렬 궤적 추적 |
| **전이 검증 & 산출물** | 점수 숨김 미공개 경계 쌍(본인/타인/재검사 일치율) + `.md` / `.json` 브리프 | 점수 숨김 독립 심사 + 쌍별 일치율 + 카탈로그 `auto_constraint_audit` + `.md` / `.json` 결정 기록 |

> **두 트랙의 연결:** Track A로 각 디자이너가 자신의 긍정·반례 경계를 먼저 구체화한 뒤 팀 회의에 참여하면 논의가 선명해지고, Track B에서 발견된 팀 경계 반례(Rule-Breaker)는 다시 개인 대비 기준으로 환류됩니다.

---

## 검증된 정량 근거

<p align="center">
  <img src="docs/assets/before-after-scorecard.svg" alt="Multimodal CMF 개선 전후(Before → After) 검증 성과 스코어카드" width="100%" />
</p>
<p align="center"><sub><b>개요.</b> 6개 개선 전후 지표. 각 수치는 고유 평가 범위(선행 180종 LOPO · 2025 190 → 182 클러스터 카탈로그 · 오프라인 시뮬레이션)에 묶여 있습니다.</sub></p>

**선행 확정 결과**, **현 구현 내 within-set LOPO 절제 실험**, 그리고 **향후 독립 인간 질의셋 벤치마크**를 엄격히 구분합니다. 아래 모든 피규어는 [`docs/assets/paper/`](docs/assets/paper/)의 단독 벡터 파일(`figNN-*.svg` 국문, `figNN-*-en.svg` 영문)이며, 하나의 수치 원장에서 `python3 -m cmf.report`로 재생성됩니다.

### 1. 선행 확정 신호 (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`)

<p align="center">
  <img src="docs/assets/paper/fig01-prior-pooling-signal.svg" alt="Fig. 01 선행 신호 대 라벨 셔플 및 응답 집계 효과" width="86%" />
</p>
<p align="center"><sub><b>Fig. 01.</b> 세트 내 판별력 vs 라벨 셔플 대조군(a)과, 디자이너 1명의 글만으로는 목표가 충분히 특정되지 않는 이유(b).</sub></p>

- 5개 세트(A–E 각 36종, 비중복 분할) 평균 **판별 AUC `97.0%` · Top-5 `96.0%` · Top-1 `68.6%`** (라벨 셔플 대조군 Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
- 응답 수 `1 → 10명` 집계 시 Top-1이 **`10.8% → 64.5%`**로 상승하며, 원문을 키워드로 축약하면 세트 내 Gap이 **`.041 → .023`**으로 하락합니다.

### 2. 로컬 텍스트 및 동결 Dense + BM25 하이브리드 LOPO (`112명 · 4,032질의 · set_macro`)

<p align="center">
  <img src="docs/assets/paper/fig02-lopo-retrieval-progression.svg" alt="Fig. 02 BM25에서 EmbeddingGemma 2까지 within-set LOPO 검색 성능" width="86%" />
</p>
<p align="center"><sub><b>Fig. 02.</b> 어휘 BM25부터 동결 <code>EmbeddingGemma 2</code>(768d)까지 참가자 홀드아웃 Top-5 (5세트 동일 가중 평균).</sub></p>

Apple M3 Pro (MPS, 동결 영샷, `k_rrf = 60`, 5세트 동일 가중 평균). 자동 확장은 비교(`43.4%`)·소재/색상(`36.2%`)·부정(`13.1%`) 질의를 훼손해 Top-5가 `-1.21%p` 하락한 반면, `BGE-M3 + BM25 RRF`는 Top-5 **`+10.48%p`**, Apache 2.0 `google/embeddinggemma-2` (`768d`, 270M 텍스트)는 **`68.76%` (`+15.64%p`)**를 달성합니다.

| 방법 (`set_macro` · within-set LOPO) | 차원 | Top-1 | Top-5 | Top-10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 자동 확장 BM25 (`M0` 대조군) | — | 23.32% | 51.91% | 69.09% | .3760 | — |
| 원문 BM25 (`M0` 기준선) | — | 23.90% | 53.12% | 70.51% | .3817 | .4448 |
| `BM-K/KoSimCSE-roberta` (Dense) | 768 | 22.30% | 54.69% | 73.27% | .3780 | .4496 |
| `BM25 + KoSimCSE-roberta` (**RRF**) | 768 | 27.67% | 61.66% | 77.97% | .4317 | .5041 |
| `BAAI/bge-m3` (Dense) | 1024 | 27.64% | 61.17% | 77.41% | .4326 | .5033 |
| `BM25 + BAAI/bge-m3` (**RRF**) | 1024 | 29.66% | 63.60% | 79.41% | .4515 | .5234 |
| `google/embeddinggemma-2` (MRL 256d) | 256 | 32.90% | 67.02% | 82.22% | .4844 | .5567 |
| **`google/embeddinggemma-2` (동결 768d)** | **768** | **33.96%** | **68.76%** | **82.90%** | **.4974** | **.5688** |

> *해석 범위 주의:* 위 표는 선행 180종·4,032응답 코퍼스의 참가자 홀드아웃(within-set LOPO) 결과입니다(`BM25+EG2 768d` 단순 1:1 RRF는 약한 BM25가 섞여 `66.44%`로 하락). 2025 신규 190종 카탈로그의 인간 독립 질의셋(`independent_queries.jsonl`) 평가는 상단 **`질의 수집`**으로 수집 후 `cmf.benchmark`로 별도 측정합니다.

### 3. 2025 신규 카탈로그 검수 및 경화 (`190종`)
- **멀티모달 완전성:** `190/190` 감성 원문(`가전 62 · 뷰티 62 · 생활 66`) 및 `190/190` 검증 워크북 사진 확보, 64차원 광학/질감 시각 인덱스(`cmf-visual-64d`), `EmbeddingGemma 2` `128–768d` 비전 캐시 및 멀티모달 결합 인덱스 구축 완료.
- **엄격한 속성 조인:** NFKC·대소문자 코드 일치 **`172/190`**만 `INPUT.csv` 조인을 허용하고 **`18건`**(상충 14·누락 3·미연결 1)은 격리합니다.
- **물리 클러스터 중복 제거:** 정규화 코드 + 사진 SHA-256 Union-Find로 카테고리 간 중복 **`8쌍`**을 **`182개 실물 클러스터`**로 통합해 검색·대비쌍·고정 분할(`116/38/36` 카탈로그 · `110/36/36` 크로스모달)에 일관 적용합니다.

### 4. 3종 엄격 미지 분할 · 학습 감사 · 실제 백본 LoRA

<p align="center">
  <img src="docs/assets/paper/fig03-three-split-generalization.svg" alt="Fig. 03 미지 참가자·미지 시편·완전 미지 분할별 Top-5" width="86%" />
</p>
<p align="center"><sub><b>Fig. 03.</b> 3종 비중복 분할의 Top-5 (5시드, 5,000쌍 부트스트랩). 다섯 번째 막대는 분할별 최고 적응 모델(EG2 LoRA 256d · EG2 v2 · BGE LoRA 1024d).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig04-training-dynamics-v1-vs-v2.svg" alt="Fig. 04 결함 v1 MLP 대 수정 v2 어댑터 검증 Top-5" width="86%" />
</p>
<p align="center"><sub><b>Fig. 04.</b> 16 Epoch 검증 Top-5: v1 MLP는 E2 정점 후 붕괴, 수정된 v2 어댑터는 E7 정점 후 유지.</sub></p>

<p align="center">
  <img src="docs/assets/finetune-ollama-map.svg" alt="파인튜닝 방식별 학습 대상과 Ollama · Hugging Face 실행 환경" width="100%" />
</p>
<p align="center"><sub><b>파인튜닝 지도.</b> (a) 방식별 학습 대상: 캐시 벡터 위 헤드(v1, v2) vs 상위 인코더 층 내부 LoRA. (b) Ollama는 추론 전용, LoRA 학습은 오프라인 Hugging Face venv에서 수행.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig05-backbone-lora-text-gains.svg" alt="Fig. 05 EG2·BGE-M3 상위층 트랜스포머 백본 LoRA 개선폭" width="86%" />
</p>
<p align="center"><sub><b>Fig. 05.</b> 상위층 트랜스포머 LoRA(동결 <code>bfloat16</code> 위 <code>float32</code> 어댑터, 학습 파라미터 0.14% 미만): 빈 원 = 동결, 채운 원 = LoRA, p값은 5,000회 짝지은 부트스트랩.</sub></p>

- *3대 결함 수정 (`v1 → v2`):* 초기 35초 MLP의 InfoNCE `0.35` 로짓 스케일·시편 중심점 샘플링(`(u_i, v_j)` 개별 쌍 대신 사용)·`fp16` 정밀도 결함을 모두 수정해 Epoch 2 이후 과적합 급락을 제거했습니다(`v2` E7 `60.02%` 정점 후 E16까지 안정 유지).
- *3종 엄격 미지 분할 (`5`시드 `2025..2029` · `5,000`쌍 부트스트랩 & 상위 `8`층 `float32`-over-`bf16` 백본 LoRA):*

| 엄격 미지 분할 (질의 수) | BM25 | 동결 BGE | `BGE v2 + RRF` (5시드 ± SD) | 동결 EG2 768d | 실제 트랜스포머 백본 LoRA (`MPS`) |
|---|---:|---:|---:|---:|---|
| **미지 참가자** (`828질의`) | 55.67% | 63.06% | **68.67±1.06%** (`p=.0002`, nDCG `.5624`) | 72.44% | **`EG2 LoRA`**: **Top-1 `39.22%`** (`+4.66%p, p=.0002`), nDCG `.6181`, 256d Top-5 **`73.44%`** |
| **미지 시편** (`784질의`) | 56.47% | 63.10% | **70.06±0.51%** (`p=.0004`, nDCG `.5706`) | 70.78% | 정적 MLP는 EG2 Top-1을 낮춰(`38.19→32.92%`) 백본 LoRA 필요성 입증 |
| **완전 미지** (`161질의`) | 59.43% | 66.57% | 74.04±0.69% (`Dense 76.20±2.01%`) | 75.43% | **`BGE LoRA 1024d`**: **Top-5 `75.14%`** (`p=.0008`), Top-1 `39.71%`, RRF nDCG **`.6250`** |


### 5. 2025 카탈로그 순수 비전 · 영샷 크로스모달 · 크로스모달 백본 LoRA

<p align="center">
  <img src="docs/assets/paper/fig06-pure-vision-knn-purity.svg" alt="Fig. 06 64d 시각특성 대 EmbeddingGemma 2 Vision 사진 전용 k-NN 순도" width="86%" />
</p>
<p align="center"><sub><b>Fig. 06.</b> 182 실물 클러스터 사진 전용 k-NN Top-1 순도(텍스트 0%): 수작업 64d 특성 vs <code>EmbeddingGemma 2</code> Vision 768d.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig07-crossmodal-zeroshot-and-lora.svg" alt="Fig. 07 한국어 감성 텍스트→사진 영샷 검색 및 크로스모달 백본 LoRA" width="86%" />
</p>
<p align="center"><sub><b>Fig. 07.</b> 한국어 감성 문장 → 미지 소재 사진. (a) 182 클러스터 영샷. (b) 미지 36 클러스터 백본 LoRA(동결 vs LoRA).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig08-matryoshka-efficiency-curve.svg" alt="Fig. 08 Matryoshka 차원별 성능과 저장 용량" width="86%" />
</p>
<p align="center"><sub><b>Fig. 08.</b> Matryoshka 절단(128–768d)별 성능과 캐시 용량. 세 지표가 한 축을 공유하며, 크로스모달 LoRA는 256/512/768d에서만 평가했습니다.</sub></p>

| 멀티모달 검증 | 범위 및 조건 | 학습 전 / 기준선 | `EmbeddingGemma 2` / LoRA 후 | 핵심 인사이트 |
|---|---|---|---|---|
| **순수 비전 k-NN** (텍스트 0%) | `182` 클러스터 (`4`개 속성 축) | `64d` 시각특성 `57.05%` (외관 `35.81%`) | **EG2 Vision 768d `68.00%`** (외관 **`56.08%`**) | 외관느낌 **`+20.27%p`** 도약 · 복제 쌍 탐지 **`87.5%`** (`14/16`) |
| **영샷 크로스모달** (`감성→사진`) | `182` 클러스터 (`128–768d` MRL) | 무작위 `0.55%` R@1 (`Med Rank 91.5`) | **EG2 768d `45.60%` R@1 · `73.63%` R@5 · `80.22%` R@10** | 무작위 **`83배`** (`중앙순위 2.0위`) · 256d `41.76% / 70.33%` |
| **크로스모달 백본 LoRA** | 미지 `36`종 (`110/36/36`, `299,008`개 `0.068%`, `341.5초`) | 동결 `768d`: `55.56%` R@1 · `86.11%` R@5 · MRR `.6719` | **LoRA `768d`: `75.00%` R@1 · `94.44%` R@5 · `100.0%` R@10 · MRR `.8454`** | 부트스트랩 MRR `p=.0004`, Wilcoxon `p=.0090`; `512d` **`77.78%` R@1 / `.8630` MRR** |

> **정정 (2026-12-15):** 위 표의 크로스모달 동결 기준선(`55.56%` R@1)은 질의를 **128토큰에서 자른** 조건입니다. 질의를 자르지 않은(512토큰) 동결 기준선은 아래 모델 비교의 `69.4%`이며, LoRA 효과는 이 기준선과 비교해 읽어야 합니다.

### 5-b. 비슷한 크기 멀티모달 임베딩 모델 4종 · 파인튜닝 전후 비교 (`261215-model-zoo`)

<p align="center">
  <img src="docs/assets/explain/explain-05-results.svg" alt="EmbeddingGemma 2, 한국어 CLIP, SigLIP 2 so400m/base의 파인튜닝 전후 R@1" width="100%" />
</p>
<p align="center"><sub><b>모델 비교.</b> 2025 카탈로그 182 클러스터를 카테고리 층화 5묶음으로 나눈 교차검증(매번 처음 보는 36–38개 시편, 묶음마다 3시드). 전체 감성 원문 질의 → 사진. 빈 원은 원래 모델, 채운 원은 같은 레시피(각 층 묶음의 상위 25% attention LoRA, 대칭 InfoNCE)로 학습한 평균입니다. p값은 시편·시드 계층형 부트스트랩 MRR에 Holm 보정을 적용한 값입니다.</sub></p>

| 모델 (같은 LoRA 레시피) | 텍스트 길이 한도 | 동결 R@1 / MRR | LoRA R@1 / MRR | 후보 182장 MRR 동결 → LoRA | Holm p |
|---|---:|---:|---:|---:|---:|
| **`google/embeddinggemma-2`** | 512 | 68.1% / .763 | **83.2% / .896** | **.574 → .740** | <.001 |
| `Bingsu/clip-vit-large-patch14-ko` | 77 | 40.7% / .561 | 57.7% / .712 | .296 → .471 | <.001 |
| `google/siglip2-so400m-patch14-384` | 64 | 26.4% / .407 | 38.3% / .528 | .211 → .300 | <.001 |
| `google/siglip2-base-patch16-256` | 64 | 15.9% / .310 | 20.2% / .356 | .119 → .161 | .016 |

- EG2 이외 모델은 감성 원문(중앙 287–346토큰)을 **100% 절단**해 읽습니다. 그래서 학습 전후 모두 성능이 낮습니다.
- 사진만 쓰는 k-NN 순도는 네 모델이 비슷합니다(69–71%). 차이는 **텍스트 쪽**에서 납니다.
- `jina-clip-v2`(CC-BY-NC)는 transformers 5와 호환되지 않아 제외했습니다.
- **단어 지름길 점검:** 설명문에서 색·소재 단어를 지워도 EG2 LoRA는 후보 182장 MRR `.583`을 유지합니다. 다른 세 모델은 색·소재 단어만 남긴 질의가 원문보다 오히려 높아, 사실상 단어 매칭에 가깝습니다. 긴 글을 문장 묶음으로 나눠 평균하면 한국어 CLIP도 `.295→.443`으로 오르므로, 격차의 상당 부분은 토큰 길이 제한 때문입니다.
- 이전 단일 분할(테스트 36개 1회) 결과 `69.4→90.6%`는 운 좋은 쪽이었고, 그때 '효과 없음'으로 보였던 SigLIP2-base도 5-fold에서는 작지만 유의한 향상을 보였습니다. 인용은 위 5-fold 수치로 합니다.
- 질의가 카탈로그 설명문이므로(독립 인간 질의 아님) 오프라인 결과로 읽어야 합니다.

### 6. `261213-v2` 심층 재검증: 입력 길이·Tier-C 물성·멀티뷰·5-Fold / LOCO & 실시간 Web E2E

<p align="center">
  <img src="docs/assets/paper/fig11-pool-length-and-multiview.svg" alt="Fig. 11 후보군·입력 길이 민감도와 이미지 표현별 크로스모달 MRR" width="86%" />
</p>
<p align="center"><sub><b>Fig. 11.</b> 후보군(36 vs 182)·길이 복구(128→512토큰)(a) 및 6종 이미지 표현의 182풀 크로스모달 MRR(b).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig12-m0-m7-ablation-and-constraints.svg" alt="Fig. 12 누수 제거 M0–M7 182풀 절제 실험 및 명시 제약 벤치마크" width="86%" />
</p>
<p align="center"><sub><b>Fig. 12.</b> 색인 감성 원문 0% 기준 M0–M7 절제(a; M7은 1클릭 시뮬) 및 명시 물리/부정 제약 차단(b).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig13-kfold-seed-loco-generalization.svg" alt="Fig. 13 그룹 5-Fold CV, 다중 시드 안정성 및 카테고리 제외(LOCO) 일반화" width="86%" />
</p>
<p align="center"><sub><b>Fig. 13.</b> 182클러스터 5-Fold·다중 시드 분산(a) 및 카테고리 제외 교차 검증 LOCO(b · 뷰티 도메인 이동 포함).</sub></p>

- **토큰 절단 및 후보군 민감도 (`fig11a`):** `182` 클러스터 감성 원문 전체(`182/182`)가 `128`토큰을 초과(중앙 `294.5`, 최대 `468`)했습니다. 실제 서비스와 같은 전체 `182`풀(`512`토큰)에서 동결 EG2는 `R@1 50.00% · MRR .6298`이지만, 다중 길이 Text LoRA v2는 **`R@1 69.44% · R@5 94.44% · MRR .7902`**를 기록했습니다.
- **출처 태깅 물성·제약 검증 (`fig12b`, `fig14b`):** `cmf.properties`로 `111/190`종에서 **`328`건 수치**(경도 `92`·거칠기 Ra `78`·내마모 `50`·두께 `46`·인장 `31`·광택 `20`)를 추출하고, 실측 시험성적서 부재(**Tier-A `0`건**)로 전원 **`[추정·C]`** 등급으로 표기합니다. 경보는 비교 가능성에 따라 나눕니다: 같은 개념끼리 어긋나는 **충돌**(광택어↔GU 수치 `4`종), 다른 개념이라 실물로 봐야 하는 **확인 필요**(`47`종: 소프트 외관/경질 `32`·광택어/등록 외관 `13`·온기/금속 `12`), 출처 안내인 **참고**(실측 없음 `105`). 감성 서술의 유광/무광 표현과 등록 `외관느낌`의 일치는 비교 가능 `60`클러스터에서 `80%` [`68–88%`], κ `.59`입니다(탐색적). 명시 제약(`M6`) 적용 시 `explicit_violation@5`가 **`46.88% / 47.50% → 0.00%`**로 차단됩니다. 단, 같은 추출값으로 거르고 채점한 **규칙 준수** 결과이며 실물이 조건을 만족한다는 뜻은 아닙니다(`Constraint Sat@5 100.0%`, `Compat nDCG@5 .6703`).
- **6종 이미지 표현 및 솔직한 한계 (`fig11b`):** 전체 `182`풀 크로스모달 MRR은 `명도전용 .3342` → `전체원본 .5795` → `중앙크롭 .5925` → `배경제거 .5986` → `질감패치 .6146 (R@5 79.67%)` → **`멀티뷰 통합 .6422`**(`256d R@1 53.85% / MRR .6459`) 순으로 향상되었습니다. 단, 복제쌍은 `동일사진 100% vs 타사진 50% (n=4)`로 분해되며, 사진 `소재유형` k-NN(`82.42%`)은 최빈 기준(`84.24%`)보다 낮음을 명시합니다.
- **누수 제거 `M0–M7` · 5-Fold · 다중 시드 · LOCO · CIR (`fig12a`, `fig13`):** 색인 원문 `0%` 조건에서 `M0_bm25_metadata` `.1099` → `M2_text_lora_v2` `.7902`, `M5_mm_mat` `.7728`, `M6_physical_tier_c` `.7774`, `M7_1click_sim` `.8839`*(시뮬)*입니다. Group 5-Fold는 MRR **`.5795±.0686 → .7185±.0360`**(`p=.0002`), 5시드 Text LoRA는 **`.7824±.0136` (`R@5 92.78%`)**를 유지합니다. LOCO에서는 `가전 (.3972→.5281, p=.0012)`·`생활 (.7121→.8010, p=.038)`이 개선되었으나 `뷰티 (.6355→.5431, p=.097)`는 도메인 이동 하락을 정직히 보였습니다. 60쌍 복합 질의(CIR)에서는 `text_only (.1562) > late_rrf (.1006) > 비학습 native composed (.0416)`입니다.
- **Live Web Studio E2E (`--lora-weights` + Union Fusion):** 실제 HTTP 서버에서 `eg2-cmf-lora-v2-text.pt` + 멀티뷰 캐시를 직접 구동한 결과 `full_query R@5 63.89% · MRR@20 .4591` (`p50 227.8ms`), 참고사진 복합 턴에서 비전 단독 후보 평균 **`+25.45`종** 유입 및 멀티턴 상태/필터 4/4 통과를 확인했습니다(단 `CMFSearchEngine` 내 `parse_negated_clauses`가 300토큰 장문 `10/36`건을 자가 감점하는 원인을 함께 진단함).
- **2026 최신 모델·문헌 좌표:** `google/embeddinggemma-2`를 2026 peer 모델(`SigLIP 2`, `Qwen3-VL-Embedding`, `jina-embeddings-v4`) 및 최신 CMF/촉각 연구(*Seeing Through Touch* CVPR '26, *Touch100k*, *OpenSubstance*, *Soft Contrastive Learning*)와 비교 배치했습니다.

### 7. 어휘 모호성 감사 · 오프라인 QBC 6-체제 견고성 시뮬레이션

<p align="center">
  <img src="docs/assets/paper/fig09-lexical-ambiguity-entropy.svg" alt="Fig. 09 추상 감성어 대 물리 지시어의 표준화 시편 엔트로피" width="86%" />
</p>
<p align="center"><sub><b>Fig. 09.</b> 4,032응답 표준화 시편 엔트로피: 추상 감성어(적색)는 여러 시편에 흩어지고 물리 지시어(녹색)는 좁게 접지됩니다.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig10-qbc-and-scaffolding-impact.svg" alt="Fig. 10 QBC 가설 위원회 오프라인 시뮬레이션" width="86%" />
</p>
<p align="center"><sub><b>Fig. 10.</b> 인간 연구가 아닌 오프라인 시뮬레이션: 3가지 쌍 선택 정책의 5클릭 Kendall τ.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig14-committee-robustness-and-tierc.svg" alt="Fig. 14 6-체제 QBC 견고성 시뮬레이션 및 Tier-C 물성·상충 감사" width="86%" />
</p>
<p align="center"><sub><b>Fig. 14.</b> 오프라인 6-체제 QBC 스트레스 테스트(a · 인간 실험 아님)와 190종 Tier-C 서술 물성 vs 교차 모달 상충 경보(b).</sub></p>

- **4,032응답 어휘 모호성 감사 (`cmf.nlp_alignment` · `342`어휘 · `BAAI/bge-m3`):** 추상 감성어일수록 여러 시편에 흩어집니다(**`질감`** `167`종 · `H_norm = .9606`, **`촉감`** `135` · `.9155`) 반면, 물리 지시어는 좁은 시편에 접지됩니다(**`오렌지`** `7` · `.3482`, **`우드`** `11` · `.4277`, **`헤어라인`** `11` · `.4254`). 이는 Track B **어휘-지시대상 브리지**의 실증 근거입니다.
- **오프라인 QBC & 6-체제 견고성 시뮬레이션 (`cmf.committee`):** `182` 클러스터(`127/55`)에서 `hypothesis_committee`는 모델 내 페르소나(`τ .6819 · 쌍 정확도 98.6%`) 및 2-페르소나 혼합(`.6792 · 92.5%`)에서는 선두지만, 모델 밖 취향(`.1180` vs `무작위 .2258`)·20% 클릭 노이즈(`.3438`)·물성 우선 충돌(`.3955`)에서는 하락함을 확인해 `12%` 후방 감쇠·Undo·자유검색 탈출구의 필요성을 입증했습니다 *(오프라인 시뮬레이션; 인간 파일럿 검증은 추후 진행)*.
- **역균형·홀드아웃 프로토콜 경화 (`docs/pilot-protocol.md`):** Track A를 **6-순서 균형 윌리엄스 라틴 방격**·선택적 상용 `facet_library` 기준선·3종 인간 질의(사진·브리프·수정)·`--study-lock` 16클러스터 사전 홀드아웃 격리(트윈/노출 재사용 0건, 고갈 시 무음 폴백 금지)로 업그레이드했습니다.

### 8. 실측 근거 → 설계 결정

<p align="center">
  <img src="docs/assets/research-insights-atlas.svg" alt="데이터 실측 6대 인사이트 → 시스템 설계 결정 매핑 아틀라스" width="100%" />
</p>
<p align="center"><sub><b>설계 아틀라스.</b> 왼쪽은 측정된 발견, 오른쪽은 그 발견으로 내린 설계 결정입니다.</sub></p>

### 9. 새 스캐폴딩 기능과 다음 단계

- **Track A · 모호어 되묻기 (`detect_query_ambiguity`):**
  - 질의 단어가 카탈로그에서 여러 외관·소재로 흩어지면, 검색 결과 위에 확인 질문을 띄웁니다.
    - 예: `질감` → 유광·광택 34 / 거친 표면 28 / 고무 같은 20 / 석재 같은 11.
  - 질문의 보기는 클릭 한 번으로 필터에 반영됩니다.
  - 카탈로그 근거로만 동작하며 지연은 약 1–3 ms입니다.
- **Track B · 같은 단어, 다른 시편 (`find_shared_term_referent_splits`):**
  - 두 구성원이 같은 단어를 썼는데 고른 시편의 외관·소재가 겹치지 않으면, 2×2 진단 카드에 따로 표시합니다.

<p align="center">
  <img src="docs/assets/explain/explain-06-roadmap.svg" alt="로드맵: 완료 · 사람 없이 다음 · 사람이 필요" width="100%" />
</p>
<p align="center"><sub><b>로드맵.</b> 오프라인 작업은 설계 근거를 채우고, 핵심 주장(전이)은 사람 대상 파일럿으로만 확인합니다.</sub></p>


---

## 빠른 실행

핵심 엔진은 **Python 3.10+ 표준 라이브러리만**으로 동작합니다(외부 패키지 설치 불필요). 저장소 루트에서 실행하세요(Windows는 `python3` 대신 `py -3` 또는 `python`).

### 1. 로컬 웹 스튜디오 기본 실행 (Stdlib 코어)
```sh
python3 -m cmf.webapp --open
```
`http://127.0.0.1:8765/` 로컬 고정 바인딩으로 열리며, 기본 카탈로그(`~/Desktop/CMF-private/raw/2025`)의 검증 사진 190건을 온디맨드 로딩합니다(`--no-workbook`으로 텍스트 전용 실행 가능).

### 2. 멀티모달 RAG · EmbeddingGemma 2 · Ollama 연동 실행 (선택적 ML 환경)
```sh
# A) BGE-M3 + Visual 1088d RAG + Track B 의미 진단 동시 연동
python -m cmf.webapp --open \
  --embedding-cache "mm=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-visual-multimodal.json"

# B) 오프라인 EmbeddingGemma 2 (Apache 2.0) 격리 환경 + LoRA 어댑터·멀티뷰 비전 직접 연동
HF_HUB_OFFLINE=1 "$HOME/Desktop/CMF-private/.venv-eg2/bin/python" -m cmf.webapp --open \
  --lora-weights "$HOME/Desktop/CMF-private/cache/embeddings/eg2-cmf-lora-v2-text.pt"

# C) 일반 로컬 셸 Ollama 추론 연동 (추론 전용 · PyTorch LoRA는 HF 가중치 사용)
ollama pull embeddinggemma-2:440m-bf16-text-vision
python3 -m cmf.webapp --open --ollama-model embeddinggemma-2:440m-bf16-text-vision
```
UX v2.1은 3단계 여정 안내, 브리프 입력창 참고 사진 드래그·붙여넣기, 카테고리(`전체·가전·뷰티·생활`) 즉시 필터, 상황별 다음 단계 1줄 리본, 연구자 옵션 `<details>` 접기, 1:1 대비 `1`/`2` 단축키를 기본 제공합니다.

### 3. 파일럿 실험 잠금 모드 (`docs/pilot-protocol.md`)
```sh
python3 -m cmf.webapp --study-lock --open
```
실험 진행 중 조건·검색 모드 임의 변경을 차단하고, Track B 2단계에서 멀티 기기 블라인드 참여용 구성원별 토큰 링크를 발급합니다.

<details>
<summary><strong>전체 CLI 파이프라인 및 평가 명령어 보기 (12종)</strong></summary>

| 작업 | 명령어 | 설명 |
|---|---|---|
| **원본 감사** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | 2025 카탈로그·INPUT 조인 무결성 검증 |
| **고정 분할** | `python3 -m cmf.splits responses` · `python3 -m cmf.splits catalog` | 112명 계층 분할 및 182클러스터(`116/38/36`) 분할 |
| **LOPO 평가** | `python3 -m cmf.evaluation lopo --scope within-set` | 참가자 홀드아웃 `set_macro`, `by_set`, 5,000회 부트스트랩 |
| **오류 내보내기** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | 시편별 오류 요약 및 저장소 밖 블라인드 코딩 CSV 생성 |
| **카탈로그 벤치마크** | `python3 -m cmf.benchmark --queries "<저장소 밖>/independent_queries.jsonl"` | `Recall@20`, `nDCG@5`, `avoid_violation@5`, `p50/p95` ms 지연 |
| **밀집·멀티모달** | `python3 -m cmf.adapters.multimodal check` · `index` · `vision-audit` · `lopo-eval` | MPS/HF/Ollama 점검, `64d` & `EG2` 인덱스 생성, 순수 비전/크로스모달 및 LOPO 비교 |
| **NLP & QBC 시뮬** | `python3 -m cmf.nlp_alignment ambiguity-audit`<br>`python3 -m cmf.committee simulate` · `robustness` | 4,032응답 어휘 모호성 감사(`BGE-M3`) 및 182클러스터 QBC·6-체제 견고성 시뮬레이션 실행 |
| **물성 출처 감사** | `python3 -m cmf.properties audit --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | Tier-C 서술 물성 수치 추출 및 교차 모달 상충 경보 집계 |
| **MRL / LoRA 학습** | `python -m cmf.adapters.finetune adapt-cached --split-mode double_unseen --seeds 2025,2026,2027,2028,2029`<br>`python -m cmf.adapters.finetune lora-backbone --last-n-layers 8`<br>`python -m cmf.adapters.finetune lora-embeddinggemma2 --epochs 3` | 5시드 MRL v2(`5,000`회 부트스트랩) 및 상위층 `float32`-over-`bfloat16` 트랜스포머 백본 LoRA 학습(텍스트·크로스모달) |
| **모델 비교** | `python -m cmf.adapters.model_zoo --models eg2,clip-ko,siglip2-so400m,siglip2-base --seeds 2025,2026,2027,2028,2029 --out "$HOME/Desktop/CMF-private/results/261215-model-zoo/model-zoo-main.json"` | 비슷한 크기 멀티모달 임베딩 모델을 같은 LoRA 레시피로 학습 전후 비교 (ML venv) |
| **쉬운 설명 그림** | `python3 -m cmf.explainers --svg-dir docs/assets/explain` | 처음 보는 사람용 설명 그림 6종 × 국/영문 생성 |
| **파일럿 집계** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Track A/B 조건별 익명 통계(`latency_ms`, 포커스 핀, Jaccard/Brier, 전이) |
| **시각화 보고서** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261213-v2/cmf-visual-report-v2.html"` | 국/영문 SVG 46종(종합 9쌍 + 논문용 단독 14쌍) + CSP 적용 `0o600` 오프라인 HTML 보고서 생성 |
| **터미널 데모** | `python3 -m cmf.studio individual` · `python3 -m cmf.studio group` | CLI 검색·비교 및 오프라인 HTML 비교표 ([`STUDIO.md`](STUDIO.md)) |
| **전체 테스트** | `python3 -m unittest discover -s tests` | stdlib 전체 테스트 실행 (+ `.venv-eg2`로 ML/LoRA 테스트 실행) |

</details>

---

## 시스템 아키텍처 및 프라이버시 경계

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="Multimodal CMF 시스템 아키텍처" width="100%" />
</p>
<p align="center"><sub><b>아키텍처.</b> 서로 조인하지 않는 두 데이터 자산, 선택적 ML 어댑터를 둔 stdlib 검색 코어, 저장소 밖 <code>0o600</code> 상태 저장, 두 스튜디오.</sub></p>

- **데이터 자산 완전 분리:** 선행 180종 응답 코퍼스와 2025 신규 190종 카탈로그는 신뢰할 수 있는 공통키가 없어 행 위치나 이름 유사도로 병합하지 않습니다.
- **코드 강제 저장소 밖 저장:** 세션(`*.state.json`), 추가 전용 로그(`*.events.jsonl`), `independent_queries.jsonl`, 블라인드 오류 CSV, 시각화 HTML 보고서, 임베딩 캐시는 모두 `is_relative_to(repository)` 검사와 심볼릭 링크 차단을 거쳐 **저장소 밖(`~/Desktop/CMF-private/...`)에 `0o600` 권한**으로만 저장됩니다.
- **공개 저장소 청결 유지:** 비공개 CSV/XLSX, 시편 사진, 참가자 발화 원문, 모델 가중치, API 키는 이 저장소에 포함하지 않습니다.

<details>
<summary><strong>저장소 구조 보기</strong></summary>

```text
mutlimodal-CMF/
├── cmf/
│   ├── ingest.py           # 2025 카탈로그·INPUT·선행 응답 CSV 감사
│   ├── workbook.py         # XLSX 내장 이미지 검증, SHA-256 인덱스, 온디맨드 스트리밍
│   ├── evidence.py         # 시편 근거 카드 (INPUT 검증 172, 물리 클러스터 182)
│   ├── properties.py       # Tier-C 서술 물성 추출 & 교차 모달 상충 경보 감사
│   ├── generation.py       # 한국어 문자 n-gram BM25, 근거 확장, 그룹 탐욕 커버리지
│   ├── retrieval.py        # 부정어 절 분리·감점, 클러스터 중복 제거, RRF, 단일속성 대비쌍
│   ├── committee.py        # Track A 5페르소나 QBC 능동 대비쌍 선택 & Devil's Advocate 반론
│   ├── nlp_alignment.py    # Track B 한국어 주장/범위 추출, 어휘-지시대상 브리지 & 다원적 규칙 감사
│   ├── rag.py              # 시편 번호·관측 속성 인용 잠금 멀티모달 RAG 근거 요약
│   ├── splits.py           # 세트 계층 분할, SHA-256 클러스터 분할, provenance manifest
│   ├── evaluation.py       # 5세트 동일가중 LOPO, 시편별 오류 요약, 블라인드 CSV
│   ├── benchmark.py        # 독립 질의 카탈로그 벤치마크 (Recall@20, nDCG@5)
│   ├── analyze_sessions.py # M3 파일럿 익명 통계 집계기
│   ├── sessions.py         # Track A/B 세션 상태, M2 JSONL 로그, 토큰 격리, 전이·자동 감사
│   ├── webapp.py           # 127.0.0.1 stdlib HTTP 서버, REST API, 임베딩·시각 진단 자동 연동
│   ├── adapters/           # 선택적 visual_cmf / Transformers / Ollama / EmbeddingGemma 2 / 순수 PyTorch LoRA+MRL / model_zoo 모델 비교
│   ├── studio.py           # CLI 검색·비교 데모 & 오프라인 HTML 비교표
│   ├── gallery.py          # CSP 적용 오프라인 HTML 접촉 시트 생성기
│   ├── report.py           # 재현 가능한 국/영문 SVG 대시보드 & 오프라인 HTML 종합 보고서
│   ├── paper_figures.py    # Fig01-14 논문용 단독 피규어 (이미지 내 제목 없음)
│   ├── diagrams.py         # 파이프라인·아키텍처·검색 스택·파인튜닝·아틀라스·스코어카드 도식
│   ├── explainers.py       # 처음 보는 사람용 설명 그림 6종 (문제·흐름·트랙·엔진·결과·로드맵)
│   ├── figkit.py           # 공용 미니멀 SVG 드로잉 키트
│   └── static/             # Zero-JS-dep 웹 스튜디오 UI (index.html, styles.css, app.js)
├── docs/
│   ├── guide.ko.md / guide.md  # 처음 보는 사람을 위한 5분 안내 (그림 6장 + 용어 사전 + FAQ)
│   ├── pilot-protocol.md   # Track A/B 6-순서 윌리엄스 라틴 방격·홀드아웃 격리·3종 질의 안내
│   └── assets/             # 공개 일러스트 (JPG), 대시보드 SVG 쌍, paper/ Fig01-14 SVG 쌍, explain/ 설명 그림 6쌍
├── tests/                  # 단위·로컬 HTTP 통합 테스트 스위트
├── README.md               # English README (메인)
├── README.ko.md            # 한국어 README
└── STUDIO.md               # 웹·터미널 스튜디오 상세 사용 안내
```

</details>
