# CMF 스튜디오 실행 안내

저장소 루트에서 Python 3.10 이상으로 실행합니다. Windows에서는 환경에 따라 `python3`를 `python` 또는 `py -3`으로 바꿉니다. 기본 카탈로그는 사용자 홈의 `Desktop/CMF-private/raw/2025`이며, 세션 로그와 상태는 저장소 밖 `Desktop/CMF-private/sessions`에만 저장됩니다.

## 로컬 웹 스튜디오 (`cmf.webapp`)

```sh
python3 -m cmf.webapp --open
python3 -m cmf.webapp --port 8765 --catalog "$HOME/Desktop/CMF-private/raw/2025" --sessions-dir "$HOME/Desktop/CMF-private/sessions"
python3 -m cmf.webapp --study-lock --embedding-cache "bge=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"
```

기본 바인딩은 `127.0.0.1`입니다. 기본 워크북(`.xlsx`)이 카탈로그 폴더에 있으면 검증된 시편 사진(190건)을 온디맨드로 불러오며, 사진 없이 텍스트·속성만 띄우려면 `--no-workbook`을 붙입니다. 실험 파일럿 중 참가자가 조건·검색 모드를 임의로 바꾸지 못하게 하려면 `--study-lock`(또는 URL `?study_lock=1`)을 사용합니다.

### Track A · 개인 의도 스튜디오 (Intent Studio)
- **브리프·조건 고정 & 클러스터 중복 제거:** 원문 감성어, 로컬 참고 사진 미리보기(외부 업로드 없음), 유지/회피 키워드, 유보 메모, 관측 속성 필터(결측과 불일치 구분)를 분리 관리하며, 동일 코드·사진 SHA-256 중복 시편(190행 → 182개 물리 클러스터)은 대표 1건으로 정리합니다.
- **검색·절제 비교:** 원문 BM25(`raw`), 원문+검증속성 RRF(`rrf_metadata`), 자동 확장 대조군(`expanded`)과 외부 캐시 랭커(`--embedding-cache`)를 전환할 수 있습니다.
- **가설 공개 잠금 · 원클릭 필터 반영 · Undo:** 대비 쌍 비교 시 첫 선택과 이유를 제출한 뒤에야 AI 대비 가설이 공개되며, 단일 속성 분기일 때는 공개된 가설 카드에서 `이 속성 차이를 검색 필터에 적용`으로 유지/회피 속성을 한 번에 반영할 수 있습니다.
- **경계선 전이 검증 & 내보내기:** 추천 점수를 숨긴 미공개 시편 쌍(단일·소수 구조속성 차이 경계 쌍 우선 추출)에서 본인·타인·재검사 일치율을 측정하고 개인 판단 브리프(`.md` / `.json`)를 내려받습니다.

### Track B · 팀 공동 기준 스튜디오 (Shared Criteria Studio)
- **단일 기기 / 멀티 기기 블라인드 제출 → 동시 공개:** 2–4명 구성원이 각자 원문 해석, 개인 선호, 프로젝트 적합 시편, 선택 이유, 상대 선택 예측(확신도 포함)을 비공개 제출합니다. 진행자는 2단계에서 **구성원별 전용 초대 링크**(`?track=grp&session=...&member=...&token=...`)를 복사해 각자 브라우저에서 동시·독립 제출(4초 자동 동기화)을 받을 수 있으며, 토큰 사용자는 동시 공개 전 타인 응답 조회 및 진행자 제어(`reveal`, `reveal_transfer`)가 서버에서 차단됩니다.
- **정렬 진단 & 상호 예측:** 동시 공개 후 `같은 단어·다른 선택`, `다른 단어·같은 선택`, `같은 선택·다른 이유` 진단과 경계 대비 시편, 상대 선택 적중률(`≥1개`), 예측 Jaccard 평균, Brier·Jaccard Brier 점수를 계산합니다. `--ollama-model` 연동 시 어휘 Jaccard에 더해 임베딩 의미 유사도를 함께 계산합니다.
- **조건부 규칙 버전 관리(`scope` 가중치) & 경계 반례:** AI 초안을 팀 승인 규칙(`v1 → v2`)으로 갱신하고, 적용 범위를 반영해 승인된 규칙에 걸리는 경계 반례(Rule-Breakers)를 의도적으로 노출합니다.
- **독립 심사 · 자동 제약 감사 · 결정 기록:** 규칙 경계 및 미공개 시편에서 점수·타인 의견을 가린 독립 심사를 수행하고, 집계 공개 시 쌍별 일치율·자가 제약 충족률과 함께 카탈로그 속성 기반 `auto_constraint_audit`를 제공하며 팀 결정 기록(`.md` / `.json`)을 저장합니다.

---

## 터미널 검색 & 오프라인 HTML 비교표 (`cmf.studio`)

### 개인 검색

```sh
python3 -m cmf.studio individual
python3 -m cmf.studio individual "차분한 무광" --top 5
```

검색어를 명령에 넣으면 대화 없이 결과를 표시하고 `--accept "<제안어>"`, `--compare "<시편 ID>" "<시편 ID>"`로 재검색·비교할 수 있습니다.

### 그룹 추천

```sh
python3 -m cmf.studio group
python3 -m cmf.studio group --member "A=차분한 무광" --member "B=화려한 광택" --top 3
```

각 구성원의 최고 검색 점수를 1로 맞춘 뒤 평균 점수순과 낮은 구성원 점수를 우선 개선하는 목록을 비교합니다.

### HTML 비교표

```sh
python3 -m cmf.studio individual "차분한 무광" --html "<저장소 밖 폴더>/cmf-individual.html"
python3 -m cmf.studio group --member "A=차분한 무광" --member "B=화려한 광택" --top 3 --html "<저장소 밖 폴더>/cmf-group.html" --workbook "<로컬 워크북>.xlsx"
```

HTML에는 입력한 감성어, 시편 ID, 검색 점수와 검증된 사진이 들어갈 수 있으므로 저장소 밖에 아직 이름이 사용되지 않은 새 파일로 저장합니다.
