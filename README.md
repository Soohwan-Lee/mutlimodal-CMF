# mutlimodal-CMF

한국어 감성언어 검색, 근거 기반 개인 의도 스튜디오, 팀 공동 기준 스튜디오를 실행·검증하는 로컬 CMF 프로토타입입니다. Python 3.10 이상이 필요하며 외부 패키지 설치는 필요하지 않습니다. [웹·터미널 스튜디오 실행 방법](STUDIO.md)

## 실행

저장소 루트에서 실행합니다. Windows에서는 환경에 따라 `python3`를 `python` 또는 `py -3`으로 바꿉니다.

```sh
python3 -m cmf.webapp --open
python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"
python3 -m cmf.splits responses
python3 -m cmf.splits catalog
python3 -m cmf.evaluation search "부드럽고 차분한 표면" --top 5
python3 -m cmf.evaluation search "부드럽고 차분한 표면" --expand
python3 -m cmf.evaluation lopo --scope within-set
python3 -m cmf.evaluation lopo --scope global
python3 -m cmf.evaluation errors --scope within-set --top 20
python3 -m cmf.evaluation group
python3 -m unittest discover -s tests
```

카탈로그와 워크북 사진은 홈 디렉터리 아래 `Desktop/CMF-private/raw/2025`에서 읽고, 세션 상태와 이벤트 로그(`*.state.json`, `*.events.jsonl`)는 `Desktop/CMF-private/sessions`에 저장합니다. 오프라인 평가는 `Desktop/github/smartCMF-quantitative/data/responses_long.csv`를 읽습니다. 경로는 각각 `--catalog`, `--workbook`, `--sessions-dir`, `--responses`로 지정할 수 있으며 원본·세션·내보내기 파일은 모두 저장소 밖에 보관합니다.

## 평가 및 분할 해석

- **고정 분할 (`cmf.splits`)** 기존 응답 코퍼스는 세트(`A–E`)별로 참여자·시편을 비중복 `train/val/test`로 계층 분할합니다. 2025 카탈로그는 동일 `샘플 코드명`과 동일 워크북 이미지 SHA-256을 Union-Find로 묶은 뒤 분할해 동일 실물 후보가 훈련/평가에 흩어지지 않도록 합니다.
- **개인 (`lopo` & `errors`)** 각 평가 참가자의 전체 답변을 인덱싱 및 쿼리 확장 자료에서 제외합니다. 기본 범위는 참가자의 실험 세트(`within-set`)이며, 참가자 평균(`participant_macro`)과 함께 5개 세트에 동일 가중치를 주는 세트 평균(`set_macro`, `by_set`)을 보고합니다. `errors` 명령은 시편별 오류 요약과 `--export-cases <저장소 밖 CSV>`를 통한 블라인드 코딩 시트 생성을 지원합니다.
- **그룹 (`group`)** 같은 실험 세트의 세 명을 한 팀으로 묶고 팀원 답변 전체를 인덱싱에서 제외합니다. 팀마다 기본 10회씩 공통 목표, 다수 2명과 별도 목표 1명, 세 명의 서로 다른 목표를 평가합니다. 지표는 정답 시편의 추천 포함 여부이며 실제 합의 형성·독립 적용은 `cmf.webapp`의 팀 공동 기준 스튜디오에서 실험합니다.
- **불확실성 및 재현성** 모든 평가 출력에는 `tool_git_head`, `split_version`, 파일 SHA-256, 실행 설정을 담은 `manifest`가 포함됩니다. 개인 Top-5와 2:1 그룹 차이의 95% 구간은 참여자 또는 팀 단위 대응 부트스트랩 5,000회로 계산합니다.
- **빠른 실행** `lopo --max-folds 3`과 `group --max-teams 3 --trials-per-team 2`로 소수의 폴드나 팀만 실행할 수 있습니다.
