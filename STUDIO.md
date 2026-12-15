# CMF 스튜디오 사용 안내

> 처음이라면 먼저 **[5분 안내 (`docs/guide.ko.md`)](docs/guide.ko.md)** 에서 그림으로 전체 흐름을 보세요. 이 문서는 실행 명령과 화면 기능을 다룹니다.

저장소 루트에서 Python 3.10 이상으로 실행합니다(Windows는 `python3` 대신 `py -3` 또는 `python`). 기본 카탈로그는 `~/Desktop/CMF-private/raw/2025`, 모든 세션 상태·로그는 저장소 밖 `~/Desktop/CMF-private/sessions`에 `0o600` 권한으로 저장됩니다.

---

## 1. 로컬 웹 스튜디오 (`cmf.webapp`)

```sh
# 1) 기본 실행 (외부 의존성 없음 · 127.0.0.1:8765)
python3 -m cmf.webapp --open

# 2) 로컬 멀티모달 참고사진 RAG + Track B 의미 유사도 진단 동시 활성화 (torch/transformers/PIL 환경)
python -m cmf.webapp --open \
  --embedding-cache "mm=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-visual-multimodal.json"

# 3) 오프라인 Apache 2.0 EmbeddingGemma 2 텍스트+비전 환경 (.venv-eg2) 또는 일반 셸 Ollama 추론 연동
HF_HUB_OFFLINE=1 "$HOME/Desktop/CMF-private/.venv-eg2/bin/python" -m cmf.webapp --open \
  --embedding-cache "eg2=$HOME/Desktop/CMF-private/cache/embeddings/catalog-eg2-text-768.json"
# ollama pull embeddinggemma-2:440m-bf16-text-vision && python3 -m cmf.webapp --open --ollama-model embeddinggemma-2:440m-bf16-text-vision

# 4) 파일럿 실험용 조건 잠금 모드 (중도 조건·검색모드 전환 차단 · 가설 위원회 조건 예시)
python3 -m cmf.webapp --study-lock --open
```

- **옵션 요약:** `--no-workbook` (사진 없이 텍스트·속성만 실행), `--visual-cache <JSON>` (참고사진 64d 시각 캐시 지정, 미지정 시 기본 `catalog-visual-cmf-image.json` 자동 탐지), `--transformers-model <HF_ID>` / `--ollama-model <TAG>` (Track B 의미 진단 인코더 지정), `--device auto|mps|cuda|cpu`, `--catalog <경로>`, `--sessions-dir <저장소 밖 경로>`, `--port <포트>`.
- **상단 `독립 질의 수집` 드로어:** 시편 사진을 보고 직접 작성한 질의와 적합/제외 시편을 저장소 밖 `independent_queries.jsonl`에 바로 기록할 수 있습니다.

### Track A · 개인 의도 스튜디오 (`Intent Studio` · UX v2.1)
1. **브리프 입력 & 드래그·붙여넣기 참고사진 RAG:** 첫 화면의 **3단계 여정 안내** 아래 검색 캡슐에 원문 감성어를 적고, 참고 사진은 파일 버튼뿐 아니라 **드래그 앤 드롭 또는 클립보드 붙여넣기(`Ctrl/⌘+V`)**로 바로 첨부할 수 있습니다. 한국어 부정어 절은 자동 감점되며 중복 8쌍은 `190 → 182` 물리 클러스터로 통합되고, **인용 잠금 RAG 카드(`cmf/rag.py`)**가 시편 ID·시각 특징·제외 반례·결측 경고를 함께 요약합니다.
2. **카테고리 빠른 필터 · 연구자 설정 접기 · 다음 단계 리본:** 탐색 결과 상단 바에서 **`전체 · 가전 · 뷰티 · 생활`** 카테고리를 즉시 걸러 볼 수 있고, `필터 · 실험 설정` 안의 연구자용 실험 조건/검색 인덱스 옵션은 `<details>`로 접혀 있어 초보 사용자를 방해하지 않습니다(`--study-lock` 시 자동 펼침). 화면 상단의 **다음 단계 가이드 리본**은 현재 진행 상태에 맞춰 다음 버튼을 안내합니다.
3. **1:1 대비 `1`/`2` 단축키 & 위원회·반론 잠금:** 구조 속성 1개만 다른 대비 쌍에서 선택 이유를 적은 뒤 **`1`(A) / `2`(B) 단축키** 또는 버튼으로 선택하면 **비로소 AI 가설·위원회 사후분포·Devil's Advocate 반론이 공개**됩니다. 사진 포커스 핀 `(x, y)`을 찍고, 공개된 가설을 `승인/수정/거절`하거나 **원클릭**으로 유지/회피 필터에 즉시 반영합니다(`Undo` 지원).
4. **블라인드 전이 검증 & 브리프 출력:** 점수를 숨긴 미공개 단일·소수속성 경계 쌍에서 본인·타인·재검사 일치율을 측정하고 `.md` / `.json` 브리프를 내려받습니다.

### Track B · 팀 공동 기준 스튜디오 (`Shared Criteria Studio`)
1. **단일/멀티 기기 블라인드 제출:** 2–4명이 원문 해석, 개인 선호, 프로젝트 적합 시편, 선택 이유, 상대 선택 예측(확신도 포함)을 비공개 제출합니다. 진행자는 2단계에서 **구성원별 전용 초대 링크**(`?track=grp&session=...&member=...&token=...`)를 복사해 각자 기기에서 동시 제출(4초 자동 동기화, `403` 서버 격리)을 받을 수 있습니다.
2. **동시 공개 · NLP 주장/범위 진단 · 어휘 브리지:** `같은 단어·다른 선택(가짜 합의)`, `다른 단어·같은 선택(가짜 이견)`, `같은 선택·다른 이유`와 함께 **적용 부위/속성/극성 충돌**을 탐지하고, 추상 감성어(`질감`·`촉감` 등)를 실물 기준(`우드`·`헤어라인` 등)으로 잇는 **어휘-지시대상 브리지** 및 `BGE-M3` 의미 유사도(`0.64`/`0.60`)를 표시합니다.
3. **조건부 규칙(`v1→v2`) · 소수의견 감사 · 경계 반례:** AI 초안을 팀 승인 규칙으로 고치고 **다원적 소수의견 보존 감사(`audit_rule_alignment`)**와 `scope` 가중 **경계 반례(Rule-Breaker)**를 점검하며 라운드별 정렬 궤적을 기록합니다.
4. **블라인드 독립 심사 & 자동 제약 감사:** 점수·타인 의견을 가린 미공개/경계 시편을 개별 심사한 뒤 집계 공개 시 쌍별 일치율, 자가 제약 충족률, 카탈로그 속성 기반 `auto_constraint_audit`와 `.md` / `.json` 팀 결정 기록을 제공합니다.

---

## 2. NLP 정렬 · QBC 시뮬레이션 · 멀티모달 인덱싱 / MRL 학습 CLI

```sh
# 4,032응답 어휘 모호성 감사 (BGE-M3 LOPO 캐시 활용)
python3 -m cmf.nlp_alignment ambiguity-audit \
  --lopo-cache "$HOME/Desktop/CMF-private/cache/embeddings/lopo-bge-m3.json" \
  --out "$HOME/Desktop/CMF-private/results/261212/cmf-ambiguity-audit.json"

# Track A 5-페르소나 QBC 가설 위원회 182클러스터 오프라인 시뮬레이션
python3 -m cmf.committee simulate \
  --out "$HOME/Desktop/CMF-private/results/261212/committee-simulation.json"

# 64d 시각 캐시 생성 → BGE-M3 + 시각 1088d 멀티모달 결합 캐시 생성 (ML 환경)
python -m cmf.adapters.multimodal index --backend visual_cmf --modality image --model cmf-visual-64d \
  --out "$HOME/Desktop/CMF-private/cache/embeddings/catalog-visual-cmf-image.json"
python -m cmf.adapters.multimodal fuse \
  --text-cache "$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json" \
  --image-cache "$HOME/Desktop/CMF-private/cache/embeddings/catalog-visual-cmf-image.json" \
  --out "$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-visual-multimodal.json"

# 3종 미지 분할 5시드 Matryoshka 어댑터 & 상위층 트랜스포머 백본 LoRA (텍스트·크로스모달)
python -m cmf.adapters.finetune adapt-cached \
  --lopo-cache "$HOME/Desktop/CMF-private/cache/embeddings/lopo-bge-m3.json" \
  --split-mode double_unseen --seeds 2025,2026,2027,2028,2029 \
  --out "$HOME/Desktop/CMF-private/results/261213/finetune-bge-v2-double.json"
python -m cmf.adapters.finetune lora-backbone \
  --model-id BAAI/bge-m3 --last-n-layers 8 --split-mode double_unseen \
  --out "$HOME/Desktop/CMF-private/results/261213/finetune-bge-m3-lora-double-unseen.json"
HF_HUB_OFFLINE=1 "$HOME/Desktop/CMF-private/.venv-eg2/bin/python" -m cmf.adapters.finetune lora-embeddinggemma2 \
  --epochs 3 --batch-size 4 --last-n-text-layers 4 --last-n-vision-layers 2 \
  --out "$HOME/Desktop/CMF-private/results/261213/finetune-eg2-crossmodal-lora-2025.json"
```

---

## 3. 터미널 데모 & 오프라인 HTML 비교표 (`cmf.studio`)

```sh
# 개인 검색 및 속성 비교
python3 -m cmf.studio individual "차분한 무광" --top 5

# 그룹 평균 vs 최저 구성원 우선(탐욕 커버리지) 비교
python3 -m cmf.studio group --member "A=차분한 무광" --member "B=화려한 광택" --top 3

# 저장소 밖 오프라인 HTML 비교표 (검증 사진 포함)
python3 -m cmf.studio individual "차분한 무광" \
  --html "$HOME/Desktop/CMF-private/results/261212/cmf-individual.html" \
  --workbook "$HOME/Desktop/CMF-private/raw/2025/250602_CMF_DATA_통합.xlsx"
```

HTML 출력에는 입력 감성어·시편 ID·검증 사진이 포함될 수 있으므로 반드시 저장소 밖의 새 파일 경로에만 저장됩니다.
