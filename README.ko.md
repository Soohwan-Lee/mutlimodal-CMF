<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**[English](README.md) · 한국어**

**한국어 감성언어 기반 CMF(Color·Material·Finish) 탐색, 개인 판단 기준 스캐폴딩(Track A), 그리고 디자인 팀의 공동 판단 기준 형성·전이(Track B)를 지원하는 로컬 HCI 연구 시스템**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20(Stdlib%20Only)-1f4d6b?style=flat-square)](#빠른-실행-macos--windows)
[![Dependencies Zero](https://img.shields.io/badge/Dependencies-Zero-245c43?style=flat-square)](#빠른-실행-macos--windows)
[![Data Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%20Only-82520f?style=flat-square)](#데이터-분리-및-프라이버시-원칙)
[![Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-943b27?style=flat-square)](#두-연구-트랙-한눈에-보기)

[웹·터미널 상세 사용 안내 (`STUDIO.md`)](STUDIO.md) · [빠른 실행](#빠른-실행-macos--windows) · [정량 베이스라인 & 검수](#정량-근거와-2025-카탈로그-검수) · [아키텍처](#시스템-아키텍처)

</div>

---

## 왜 이 시스템이 필요한가?

제품 손잡이를 ***"차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"*** 만들자고 할 때, 은은한 금속광은 누군가에게 고급스럽고 다른 사람에게는 의료기기처럼 차갑게 읽힙니다. 실제 CMF 카탈로그와 감성언어 데이터를 분석해 보면 단순 키워드 검색이나 점수 평균 추천만으로는 두 가지가 해결되지 않습니다.

1. **부정·비교 표현이 일반 검색에서 반대로 작동하는 문제:**
   기존 문자 n-gram BM25에 `"병원 기구처럼 차갑지 않게"`를 그대로 넣으면 `차갑지` 조각이 `차가운` 시편에 높은 점수를 주어, **실제 190종 카탈로그 상위 5개 중 4개가 차가운·병원 느낌의 시편**으로 채워졌습니다.
   `cmf.retrieval`의 한국어 부정어 분리·감점 엔진 적용 후, **상위 5개 대표 후보에서 냉감·병원 오답은 0/5건**으로 내려갔고 제외 대상 시편 4건은 `가까운 반례` 트레이로 분리됩니다.
2. **구체적 예시를 통해 기준을 발견하고 팀이 함께 합의·전이하는 문제:**
   사람은 처음에 추상 단어로 자기 기준을 완벽히 말하지 못하며(1명 응답 Top-1 `10.8%`), 팀원들은 같은 단어를 쓰고도 다른 시편을 고릅니다. 이 스튜디오는 **한 가지 구조 속성(`외관느낌: Leather-like vs Rubber-like` 등)만 다른 대비 쌍**과 **블라인드 제출 → 동시 공개 → 조건부 규칙 버전 관리 → 경계 반례 점검**을 통해 시스템을 거둔 뒤에도 남는 판단 기준을 만듭니다.

---

## 두 연구 트랙 한눈에 보기

<p align="center">
  <img src="docs/assets/scaffolding-tracks.jpg" alt="Track A Individual Intent Scaffolding vs Track B Team Shared Criteria Alignment" width="100%" />
</p>

| 구분 | Track A · 개인 의도 스튜디오 (`Ind`) | Track B · 팀 공동 기준 스튜디오 (`Grp`) |
|---|---|---|
| **핵심 질문** | 처음에는 말로 설명하기 어렵던 개인의 CMF 기준을 예시·반례 대비로 찾아내어 타인이 이해할 브리프로 전달할 수 있는가? | 서로 취향과 해석이 다른 팀이 구체적인 경계 시편을 통해 공동 규칙을 만들고 새 시편 심사에서도 일관되게 적용할 수 있는가? |
| **시스템 개입** | 부정어 분리 · RRF 검색 · 구조 속성 1개 집중 대비쌍 제시 · **첫 선택 후 AI 가설 공개(앵커링 방지)** | 비공개 제출 → **동시 공개** · 2×2 불일치 진단(`가짜 합의`/`가짜 이견`/`이유 분기`) · 상호 예측 Brier 측정 |
| **사람의 통제** | 사진 포커스 핀 `(x, y)` · 가설 `승인/수정/거절` · 선택 중 카드 순서 고정 · **Undo 되돌리기** | `AI 초안 → 팀 승인` 규칙 버전 관리(`v1→v2`) · **규칙 경계 반례(Rule-Breaker)** 검토 · 팀 실물 확인 대기열 |
| **최종 산출물** | 긍정·반례·실물대기·회고가 포함된 **개인 CMF 브리프** (`.md`/`.json`) + 추천 숨김 전이 검증 | 합의 규칙·미결 예외·상호예측 오차·독립 심사 일치율이 기록된 **팀 결정 기록** (`.md`/`.json`) |

---

## 시스템 아키텍처

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="Multimodal CMF System Architecture" width="100%" />
</p>

```mermaid
flowchart LR
  Q["원문 브리프 + 로컬 참고사진"] --> N["부정어 절 분리 & 감점 (cmf.retrieval)"]
  N --> R["RRF 검색: 원문 BM25 + 코드검증 속성 (172/190)"]
  R --> P["단일 구조속성 대비쌍 (외관느낌·표면처리·소재 등)"]
  P --> G["첫 선택 후 AI 가설 공개 (승인/수정/거절 + Undo)"]
  G --> T["추천 숨긴 새 시편 전이 검증 & M2 JSONL 로깅"]
```

---

## 빠른 실행 (macOS / Windows)

외부 패키지 설치 없이 **Python 3.10 이상 표준 라이브러리만**으로 동작합니다. 저장소 루트에서 실행하세요. (Windows는 환경에 따라 `python3` 대신 `py -3` 또는 `python` 사용)

### 1. 로컬 웹 스튜디오 실행 (추천)

```sh
python3 -m cmf.webapp --open
```

- **로컬 고정 바인딩 & 실험 조건 잠금:** `--host 127.0.0.1` 고정 바인딩(`http://127.0.0.1:8765/`). 파일럿 중 `--study-lock` 또는 `?study_lock=1`로 조건·검색 인덱스 임의 변경을 차단할 수 있습니다.
- **카탈로그 사진 연동 & 물리 클러스터 중복 제거:** 기본 카탈로그 `~/Desktop/CMF-private/raw/2025`의 검증 사진 190건을 온디맨드 로딩하며(`--no-workbook`으로 텍스트 전용 실행 가능), 검색·대비쌍에서는 동일 코드/SHA-256 중복 8쌍을 `190 → 182` 클러스터로 중복 제거합니다.
- **가설 원클릭 필터 반영 & 경계 전이 검증:** Track A 단일 속성 분기 가설 카드에서 유지/회피 속성을 검색 필터에 즉시 반영(`apply_pair_facet`)하며, 추천 숨김 전이 쌍은 미공개 단일속성 경계 쌍을 우선 추출합니다.
- **멀티 기기 블라인드 Track B & 자동 제약 감사:** 진행자가 구성원별 전용 토큰 링크(`?track=grp&session=...&member=...&token=...`)를 복사해 기기별 격리(`403` 권한 차단, 4초 자동 동기화)를 실행하고, Hit/Jaccard/Brier 상호 예측·`scope` 가중 규칙·`auto_constraint_audit`를 제공합니다.
- 상단의 **`독립 질의 수집`** 버튼으로 사진을 보고 직접 작성한 질의와 적합/제외 시편을 저장소 밖 `independent_queries.jsonl`에 바로 축적할 수 있습니다.

### 2. CLI 파이프라인 & 평가 명령

| 작업 | 명령어 | 설명 |
|---|---|---|
| **원본 감사** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | 2025 카탈로그·INPUT 조인 무결성 수치 검증 |
| **고정 분할** | `python3 -m cmf.splits responses`<br>`python3 -m cmf.splits catalog` | 112명 세트 계층 분할 / 190종 코드·사진 SHA-256 클러스터 분할 (`182클러스터 → 116/38/36`) |
| **LOPO 평가** | `python3 -m cmf.evaluation lopo --scope within-set` | 참가자 홀드아웃 + 5세트 동일 가중 평균(`set_macro`, `by_set`) + 5,000회 부트스트랩 |
| **오류 분석** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | 시편별 오류 요약 및 저장소 밖 블라인드 코딩 CSV 생성 |
| **카탈로그 벤치마크** | `python3 -m cmf.benchmark --queries "<경로>/independent_queries.jsonl"` | Recall@20, nDCG@5, `avoid_violation@5`, 지연 `p50/p95` 절제 비교 (`raw` / `expanded` / `rrf_metadata` / 외부 캐시) |
| **멀티모달 어댑터** | `python3 -m cmf.adapters.multimodal check`<br>`python3 -m cmf.adapters.multimodal index --backend transformers --model BAAI/bge-m3 --local-files-only --out "$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"`<br>`python3 -m cmf.adapters.multimodal lopo-eval --backend transformers --model BAAI/bge-m3 --local-files-only --out "$HOME/Desktop/CMF-private/results/261212/lopo-bge-m3.json"` | 로컬 Apple Silicon MPS·HF·Ollama 준비 점검, 저장소 밖 밀집/멀티모달 인덱스 생성 및 Dense vs BM25 LOPO 비교 |
| **파일럿 집계기** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Track A/B 조건별 익명 통계(`latency_ms`, 포커스 핀, Brier, 전이 일치율) 집계 ([`docs/pilot-protocol.md`](docs/pilot-protocol.md)) |
| **시각화 보고서** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261212/cmf-visual-report.html"` | 재현 가능한 국문/영문 SVG 차트 및 저장소 밖 오프라인 HTML 종합 보고서 생성 |
| **터미널 데모** | `python3 -m cmf.studio individual`<br>`python3 -m cmf.studio group` | CLI 검색·비교 및 오프라인 HTML 비교표 출력 ([STUDIO.md](STUDIO.md)) |
| **전체 테스트** | `python3 -m unittest discover -s tests` | 저장소 전 모듈 단위·통합 HTTP 테스트 실행 |

---

## 정량 근거와 2025 카탈로그 검수

선행 보고서의 확정 결과, 현재 구현된 M0 텍스트 베이스라인, 그리고 향후 M3/M4 멀티모달 제안 단계를 명확히 구분합니다.

<p align="center">
  <img src="docs/assets/benchmark-charts.svg" alt="Verified Empirical Baselines, M0 LOPO, and 2025 Catalog Provenance Audit" width="100%" />
</p>

1. **선행 확정 지표 (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`):**
   - 5개 세트(A–E 각 36종) 내 비중복 분할 평균 **판별 AUC 97.0%**, **Top-1 68.6%**, **Top-5 96.0%** (라벨 무작위화 대조군 Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
   - 응답 수 민감도(1→10명) Top-1 `10.8% → 64.5%`, 원문을 키워드로 축약하면 세트 내 Gap이 `.041 → .023`으로 하락합니다.
2. **M0 로컬 텍스트 베이스라인 (`cmf.evaluation` · 112명, 4,032질의, 참가자 중심화 미적용):**
   - 5세트 동일 가중(`set_macro`): 원문 BM25 **Top-1 23.90% · Top-5 53.12% · Top-10 70.51% · MRR .382**, 자동 확장 Top-5 **51.91%**(`-1.21%p`; Top-5 이탈 221건 vs 진입 171건, 순변화 `-50`).
3. **2025 신규 카탈로그 출처 검수 (`cmf.evidence` · `cmf.splits`):**
   - `가전` 62 · `뷰티` 62 · `생활` 66 = **190건** 전원 감성 원문 및 워크북 검증 사진(190건) 확보.
   - `INPUT.csv` 조인은 NFKC·대소문자 코드 일치 **172건만 허용**하고, 코드 상충(14건)·코드 누락(3건)·미연결(1건) 총 **18건은 격리**합니다.
   - 동일 코드·동일 이미지 SHA-256 시편 **8쌍**을 Union-Find로 묶어 분할(`116 train / 38 val / 36 test`)하므로 동일 실물이 훈련·평가에 섞이지 않습니다.
4. **동결 로컬 Dense + BM25 하이브리드 절제 실험 (`cmf.adapters.multimodal lopo-eval` · Apple M3 Pro MPS, 동일 112명·4,032질의 within-set LOPO):**
   - 문자 n-gram BM25와 한국어·다국어 밀집 임베딩을 RRF(`k=60`)로 결합하면 일관되게 성능이 크게 상승합니다:

   | 모델 (`set_macro`) | 차원 | Dense Top-1 | Dense Top-5 | Dense MRR | RRF(+BM25) Top-1 | RRF(+BM25) Top-5 | RRF(+BM25) MRR |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `bm25_raw` 기준선 | — | 23.90% | 53.12% | .3817 | — | — | — |
   | `BM-K/KoSimCSE-roberta` | 768 | 22.30% | 54.69% | .3780 | 27.67% | 61.66% | .4317 |
   | `BAAI/bge-m3` | 1024 | 27.64% | 61.17% | .4326 | **29.66%** | **63.60%** | **.4515** |

   - *(주의: 위 수치는 선행 4,032응답 코퍼스의 참가자 홀드아웃 within-set LOPO 결과이며, 2025 카탈로그 사진을 보고 작성한 **독립 인간 질의셋** 벤치마크는 상단 `독립 질의 수집` 축적 후 별도 측정합니다.)*
5. **후속 단계 (M3–M4 제안):**
   - 독립 인간 질의셋(`independent_queries.jsonl`)이 축적되면 `cmf.benchmark`로 동결 **EmbeddingGemma 2**(텍스트·이미지·결합)·Ollama·`BM25 + BGE-M3` RRF를 비교하고, Track A/B 사용자 파일럿(`docs/pilot-protocol.md`)을 진행합니다.

---

## 데이터 분리 및 프라이버시 원칙

- **두 데이터 자산 분리:** 선행 180종 응답 코퍼스와 2025 신규 190종 카탈로그는 신뢰할 수 있는 공통키가 없어 행 위치나 이름 유사도로 병합하지 않습니다.
- **저장소 경계 강제:** 모든 출력 파일(세션 `.state.json`, 이벤트 `.events.jsonl`, `independent_queries.jsonl`, 블라인드 오류 CSV, 오프라인 HTML 보고서·비교표)은 코드상 `is_relative_to(repository)` 검사를 거쳐 **저장소 밖**(`~/Desktop/CMF-private/...`)에 `0o600` 권한으로만 저장됩니다.
- **공개 저장소 청결:** 비공개 원본 CSV/XLSX, 시편 이미지, 참가자 원문 발화, API 키, 모델 가중치는 절대 이 저장소에 포함하지 않습니다.

---

## 저장소 구조

```text
mutlimodal-CMF/
├── cmf/
│   ├── ingest.py         # 2025 카탈로그·INPUT·선행 응답 CSV 검증 및 조인 감사
│   ├── workbook.py       # XLSX 내장 이미지 검증, SHA-256 인덱스, 온디맨드 스트리밍
│   ├── evidence.py       # 시편별 근거 카드(코드 검증 172 vs 격리 18, 결측·모달리티 명시)
│   ├── generation.py     # 한국어 문자 n-gram BM25, 근거 확장, 그룹 후보 커버리지 선택
│   ├── retrieval.py      # 한국어 부정어 분리·감점, RRF, 단일 구조속성 대비쌍, 랭커 훅
│   ├── splits.py         # 세트 계층 분할, 복제 클러스터 분할, SHA-256 provenance manifest
│   ├── evaluation.py     # 참가자/세트 동일가중 LOPO, 시편별 오류 요약, 블라인드 CSV 내보내기
│   ├── benchmark.py      # 독립 질의 카탈로그 벤치마크 (Recall@20, nDCG@5, avoid_violation@5)
│   ├── analyze_sessions.py # M3 파일럿 세션 익명 통계 및 조건별 CSV 집계기
│   ├── sessions.py       # Track A/B 세션 상태, M2 JSONL 로깅, 블라인드·규칙·전이 엔진
│   ├── webapp.py         # 로컬 HTTP 서버 (127.0.0.1) & REST API
│   ├── adapters/         # 선택적 EmbeddingGemma 2 (MPS) / Ollama 밀집·멀티모달 훅
│   ├── studio.py         # CLI 검색 데모 & 오프라인 HTML 비교표
│   ├── gallery.py        # CSP 적용 오프라인 HTML 접촉 시트 생성기
│   ├── report.py         # 재현 가능한 SVG 차트(국문/영문) & 오프라인 시각 보고서 생성기
│   └── static/           # 웹 스튜디오 UI (index.html, styles.css, app.js — Zero-JS-dep)
├── docs/
│   ├── pilot-protocol.md # Track A/B 파일럿 실험 진행·역균형·독립 질의 수집 가이드
│   └── assets/           # 공개 일러스트 (JPG) 및 아키텍처·벤치마크 SVG 차트 (국문/영문)
├── tests/                # 전 모듈 단위·HTTP 통합 테스트
├── README.md             # English README (Primary)
├── README.ko.md          # 한국어 README
└── STUDIO.md
```
