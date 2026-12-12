<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**[English (`README.md`)](README.md) · 한국어**

**한국어 감성언어 기반 CMF(Color · Material · Finish) 탐색, 개인 의도 스캐폴딩(Track A), 그리고 디자인 팀의 공동 판단 기준 형성·전이(Track B)를 지원하는 무의존성 로컬 HCI 연구 시스템**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Core-1b4965?style=flat-square)](#빠른-실행)
[![Zero Core Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-235c44?style=flat-square)](#빠른-실행)
[![Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%200o600-8f5d14?style=flat-square)](#시스템-아키텍처-및-프라이버시-경계)
[![Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-a63d24?style=flat-square)](#두-연구-트랙-한눈에-보기)

[왜 필요한가](#왜-필요한가) · [전체 파이프라인](#전체-파이프라인) · [두 연구 트랙](#두-연구-트랙-한눈에-보기) · [검증된 정량 근거](#검증된-정량-근거) · [빠른 실행](#빠른-실행) · [상세 안내 (`STUDIO.md`)](STUDIO.md)

</div>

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

---

## 두 연구 트랙 한눈에 보기

<p align="center">
  <img src="docs/assets/scaffolding-tracks.jpg" alt="Track A 개인 의도 스캐폴딩 vs Track B 팀 공동 기준 정렬" width="100%" />
</p>

| 구분 | Track A · 개인 의도 스튜디오 (`Ind`) | Track B · 팀 공동 기준 스튜디오 (`Grp`) |
|---|---|---|
| **핵심 목표** | 막연한 개인 취향을 타인이 이해하고 재현할 수 있는 명시적 CMF 브리프로 구체화 | 숨은 팀 불일치를 드러내고 조건부 규칙을 합의해 도구 제거 후에도 일관 적용 |
| **시스템 개입** | 부정어 분리 RRF · 물리 클러스터 중복 제거(`190→182`) · 단일속성 대비쌍 · **QBC 가설 위원회(`hypothesis_committee`, 첫 선택 전 잠금)** · **64d 시각 RRF 및 인용 잠금 RAG(`cmf/rag.py`)** | 멀티 기기 전용 초대 링크(`403` 격리·4초 동기화) · 동시 공개 · 2×2 진단(어휘 + `BGE-M3`) · **NLP 범위/속성 충돌·어휘 브리지** · Hit/Jaccard/Brier |
| **사람의 통제** | 사진 포커스 핀 `(x, y)` · **참고사진 업로드 검색** · 가설·반론(Devil's Advocate) `승인/수정/거절` · 원클릭 필터 · **Undo 스택** | `AI 초안 → 팀 승인` 규칙(`v1→v2`) · **다원적 소수의견 보존 감사** · `scope` 가중 **경계 반례(Rule-Breaker)** · 정렬 궤적 추적 |
| **전이 검증 & 산출물** | 점수 숨김 미공개 경계 쌍(본인/타인/재검사 일치율) + `.md` / `.json` 브리프 | 점수 숨김 독립 심사 + 쌍별 일치율 + 카탈로그 `auto_constraint_audit` + `.md` / `.json` 결정 기록 |

> **두 트랙의 연결:** Track A로 각 디자이너가 자신의 긍정·반례 경계를 먼저 구체화한 뒤 팀 회의에 참여하면 논의가 선명해지고, Track B에서 발견된 팀 경계 반례(Rule-Breaker)는 다시 개인 대비 기준으로 환류됩니다.

---

## 검증된 정량 근거

**선행 확정 결과**, **현 구현 내 within-set LOPO 절제 실험**, 그리고 **향후 독립 인간 질의셋 벤치마크**를 엄격히 구분합니다.

<p align="center">
  <img src="docs/assets/benchmark-charts.svg" alt="선행 확정 신호, Dense RRF LOPO 비교 및 2025 카탈로그 검수" width="100%" />
</p>

### 1. 선행 확정 신호 (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`)
- 5개 세트(A–E 각 36종, 비중복 분할) 평균 **판별 AUC `97.0%` · Top-5 `96.0%` · Top-1 `68.6%`** (라벨 셔플 대조군 Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
- 응답 수 `1 → 10명` 집계 시 Top-1이 **`10.8% → 64.5%`**로 상승하며, 원문을 키워드로 축약하면 세트 내 Gap이 **`.041 → .023`**으로 하락합니다.

### 2. 로컬 텍스트 및 동결 Dense + BM25 하이브리드 LOPO (`112명 · 4,032질의 · set_macro`)
- Apple M3 Pro (MPS, 동결 영샷, `k_rrf = 60`, 5세트 동일 가중 평균). 자동 확장은 비교(`43.4%`)·소재/색상(`36.2%`)·부정(`13.1%`) 질의를 훼손해 Top-5가 `-1.21%p` 하락한 반면, BM25와 밀집 임베딩을 RRF로 결합하면 Top-5가 **`+10.48%p`** 상승합니다.

| 방법 (`set_macro` · within-set LOPO) | 차원 | Top-1 | Top-5 | Top-10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 자동 확장 BM25 (`M0` 대조군) | — | 23.32% | 51.91% | 69.09% | .3760 | — |
| 원문 BM25 (`M0` 기준선) | — | 23.90% | 53.12% | 70.51% | .3817 | .4448 |
| `BM-K/KoSimCSE-roberta` (Dense) | 768 | 22.30% | 54.69% | 73.27% | .3780 | .4496 |
| `BM25 + KoSimCSE-roberta` (**RRF**) | 768 | 27.67% | 61.66% | 77.97% | .4317 | .5041 |
| `BAAI/bge-m3` (Dense) | 1024 | 27.64% | 61.17% | 77.41% | .4326 | .5033 |
| **`BM25 + BAAI/bge-m3` (RRF)** | **1024** | **29.66%** | **63.60%** | **79.41%** | **.4515** | **.5234** |

> *해석 범위 주의:* 위 표는 선행 180종·4,032응답 코퍼스의 참가자 홀드아웃(within-set LOPO) 결과입니다. **2025 신규 190종 카탈로그**에서의 `EmbeddingGemma 2`(텍스트·사진·결합) 및 `BGE-M3` 비교는 상단 **`독립 질의 수집`**으로 독립 인간 질의셋(`independent_queries.jsonl`)을 축적한 뒤 `cmf.benchmark`로 별도 측정합니다.

### 3. 2025 신규 카탈로그 검수 및 경화 (`190종`)
- **멀티모달 완전성:** `190/190` 감성 원문(`가전 62 · 뷰티 62 · 생활 66`) 및 `190/190` 검증 워크북 사진 확보, 64차원 광학/질감 시각 인덱스(`cmf-visual-64d`) 및 1088차원 `BGE-M3 + Visual` 멀티모달 캐시 구축 완료.
- **엄격한 속성 조인:** NFKC·대소문자 코드 일치 **`172/190`**만 `INPUT.csv` 조인을 허용하고 **`18건`**(상충 14·누락 3·미연결 1)은 격리합니다.
- **물리 클러스터 중복 제거:** 정규화 코드 + 사진 SHA-256 Union-Find로 카테고리 간 중복 **`8쌍`**을 **`182개 실물 클러스터`**로 통합해 검색·대비쌍·고정 분할(`116/38/36`)에 일관 적용합니다.

### 4. NLP 어휘 모호성 감사 · 홀드아웃 Matryoshka 어댑터 · QBC 시뮬레이션

<p align="center">
  <img src="docs/assets/experiments-charts.svg" alt="Matryoshka 어댑터 홀드아웃 검색, 학습 곡선, 어휘 모호성 감사 및 QBC 시뮬레이션" width="100%" />
</p>

- **4,032응답 어휘 모호성 감사 (`cmf.nlp_alignment` · `342`어휘 · `BAAI/bge-m3`):** 추상 감성어일수록 여러 시편에 흩어집니다(**`질감`** `167`종 · `H_norm = .9606`, **`촉감`** `135` · `.9155`) 반면, 물리 지시어는 좁은 시편에 접지됩니다(**`오렌지`** `7` · `.3482`, **`우드`** `11` · `.4277`, **`헤어라인`** `11` · `.4254`). 이는 Track B **어휘-지시대상 브리지**의 실증 근거입니다.
- **참가자 홀드아웃 Matryoshka InfoNCE 어댑터 (`cmf.adapters.finetune`, Apple MPS):** 순수 PyTorch `ContrastiveProjectionAdapter`를 `66`명(`2,376`쌍) 학습 → `23`명 검증(`best_val_top5 = 0.6192`) → **미지 테스트 `23`명(`828`질의, `set_macro`)**으로 평가했습니다. *방법론 구분:* `adapt-cached`는 Set 1–3 **미지 참가자 일반화**를 검증하며, `google/embeddinggemma-2`용 클러스터 분리 LoRA(`110/36/36` 물리 클러스터, `116` 트리플렛)는 2스텝 그래디언트 드라이런(`grad_verified = true`, 학습 파라미터 `2,048`) 검증을 마쳤으며 `HF_TOKEN` 설정 후 본 학습을 실행합니다.

| 방법 (`set_macro` · 미지 테스트 참가자 23명 · 828질의) | 차원 | Top-1 | Top-5 | Top-10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 원문 BM25 | — | 25.14% | 55.67% | 72.15% | .3996 | .4629 |
| 동결 `BAAI/bge-m3` | 1024 | 30.42% | 63.06% | 80.78% | .4572 | .5313 |
| 어댑터 `BGE-M3` MRL (**8배 압축**) | 128 | 28.97% | 67.14% | 82.86% | .4571 | .5376 |
| 어댑터 `BGE-M3` MRL | 512 | 30.36% | 67.83% | 82.94% | .4649 | .5437 |
| 어댑터 `BGE-M3` MRL | 1024 | 29.83% | **68.00%** | 82.58% | .4629 | .5412 |
| **`BM25 + 어댑터 BGE-M3` (RRF)** | **1024** | **31.49%** | 67.31% | **85.65%** | **.4780** | **.5608** |

- **오프라인 QBC 가설 위원회 시뮬레이션 (`cmf.committee`):** `182` 물리 클러스터(`127학습/55평가`, `5` 잠재 페르소나, `5`클릭, 구조 속성 효용 기준)에서 `hypothesis_committee` 평균 Kendall $\tau$가 **`0.8944`**(5클릭 **`0.9998`**)로 `random_pair`(`0.8284`)·`single_facet`(`0.7835`)를 상회합니다 *(오프라인 시뮬레이션이며 인간 파일럿 검증은 추후 진행)*.

---

## 빠른 실행

핵심 엔진은 **Python 3.10+ 표준 라이브러리만**으로 동작합니다(외부 패키지 설치 불필요). 저장소 루트에서 실행하세요(Windows는 `python3` 대신 `py -3` 또는 `python`).

### 1. 로컬 웹 스튜디오 기본 실행 (Stdlib 코어)
```sh
python3 -m cmf.webapp --open
```
`http://127.0.0.1:8765/` 로컬 고정 바인딩으로 열리며, 기본 카탈로그(`~/Desktop/CMF-private/raw/2025`)의 검증 사진 190건을 온디맨드 로딩합니다(`--no-workbook`으로 텍스트 전용 실행 가능).

### 2. 멀티모달 참고사진 RAG + Track B 의미 진단 동시 실행 (선택적 ML 환경)
```sh
python -m cmf.webapp --open \
  --embedding-cache "mm=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-visual-multimodal.json"
```
`1088d` `BGE-M3 + Visual` 캐시 하나만 지정하면 Track A의 멀티모달 RRF·**시편 인용 잠금 참고사진 RAG**(`catalog-visual-cmf-image.json` 자동 탐지)와 **가설 위원회**(`?condition=hypothesis_committee`)가 켜지고, Track B의 `BAAI/bge-m3` 주장/어휘 의미 진단도 모델 중복 로드 없이 자동 연결됩니다.

### 3. 파일럿 실험 잠금 모드 (`docs/pilot-protocol.md`)
```sh
python3 -m cmf.webapp --study-lock --open
```
실험 진행 중 조건·검색 모드 임의 변경을 차단하고, Track B 2단계에서 멀티 기기 블라인드 참여용 구성원별 토큰 링크를 발급합니다.

<details>
<summary><strong>전체 CLI 파이프라인 및 평가 명령어 보기 (10종)</strong></summary>

| 작업 | 명령어 | 설명 |
|---|---|---|
| **원본 감사** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | 2025 카탈로그·INPUT 조인 무결성 검증 |
| **고정 분할** | `python3 -m cmf.splits responses` · `python3 -m cmf.splits catalog` | 112명 계층 분할 및 182클러스터(`116/38/36`) 분할 |
| **LOPO 평가** | `python3 -m cmf.evaluation lopo --scope within-set` | 참가자 홀드아웃 `set_macro`, `by_set`, 5,000회 부트스트랩 |
| **오류 내보내기** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | 시편별 오류 요약 및 저장소 밖 블라인드 코딩 CSV 생성 |
| **카탈로그 벤치마크** | `python3 -m cmf.benchmark --queries "<저장소 밖>/independent_queries.jsonl"` | `Recall@20`, `nDCG@5`, `avoid_violation@5`, `p50/p95` ms 지연 |
| **밀집·멀티모달** | `python3 -m cmf.adapters.multimodal check`<br>`python3 -m cmf.adapters.multimodal index --backend visual_cmf --out "<vis>.json"` · `fuse` · `lopo-eval` | MPS/HF/Ollama 점검, `64d` 시각·`1088d` 멀티모달 인덱스 생성, Dense LOPO 절제 비교 |
| **NLP & QBC 시뮬** | `python3 -m cmf.nlp_alignment ambiguity-audit`<br>`python3 -m cmf.committee simulate` | 4,032응답 어휘 모호성 감사(`BGE-M3`) 및 182클러스터 QBC 가설 시뮬레이션 실행 |
| **MRL / LoRA 학습** | `python -m cmf.adapters.finetune adapt-cached --lopo-cache "<bge-lopo>.json"`<br>`python -m cmf.adapters.finetune lora-embeddinggemma2 --dry-run` | 참가자 홀드아웃 Matryoshka 어댑터(`128–1024d`) 학습·평가 및 순수 PyTorch LoRA 드라이런 |
| **파일럿 집계** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Track A/B 조건별 익명 통계(`latency_ms`, 포커스 핀, Jaccard/Brier, 전이) |
| **시각화 보고서** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261212/cmf-visual-report.html"` | 국/영문 SVG 6종 + CSP 적용 오프라인 HTML 종합 보고서 생성 |
| **터미널 데모** | `python3 -m cmf.studio individual` · `python3 -m cmf.studio group` | CLI 검색·비교 및 오프라인 HTML 비교표 ([`STUDIO.md`](STUDIO.md)) |
| **전체 테스트** | `python3 -m unittest discover -s tests` | 전 모듈 단위·로컬 HTTP 통합 테스트 실행 |

</details>

---

## 시스템 아키텍처 및 프라이버시 경계

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="Multimodal CMF 시스템 아키텍처" width="100%" />
</p>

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
│   ├── adapters/           # 선택적 visual_cmf / Transformers / Ollama / EmbeddingGemma 2 / 순수 PyTorch LoRA+MRL
│   ├── studio.py           # CLI 검색·비교 데모 & 오프라인 HTML 비교표
│   ├── gallery.py          # CSP 적용 오프라인 HTML 접촉 시트 생성기
│   ├── report.py           # 재현 가능한 국/영문 SVG 6종 & 오프라인 HTML 종합 보고서
│   └── static/             # Zero-JS-dep 웹 스튜디오 UI (index.html, styles.css, app.js)
├── docs/
│   ├── pilot-protocol.md   # Track A/B 파일럿 실험 진행·역균형·독립 질의 수집 가이드
│   └── assets/             # 공개 일러스트 (JPG) 및 파이프라인·차트·아키텍처 SVG (국/영문)
├── tests/                  # 단위·로컬 HTTP 통합 테스트 스위트
├── README.md               # English README (메인)
├── README.ko.md            # 한국어 README
└── STUDIO.md               # 웹·터미널 스튜디오 상세 사용 안내
```

</details>
