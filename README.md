# mutlimodal-CMF

한국어 감성언어 검색과 그룹 시편 추천을 검증하는 로컬 CMF 프로토타입입니다. Python 3.10 이상이 필요하며 별도 패키지 설치는 필요하지 않습니다. [터미널 데모 실행 방법](STUDIO.md)

## 실행

저장소 루트에서 실행합니다. Windows에서는 환경에 따라 `python3`를 `python` 또는 `py -3`으로 바꿉니다.

```sh
python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"
python3 -m cmf.evaluation search "부드럽고 차분한 표면" --top 5
python3 -m cmf.evaluation search "부드럽고 차분한 표면" --expand
python3 -m cmf.evaluation lopo
python3 -m cmf.evaluation lopo --scope global
python3 -m cmf.evaluation group
python3 -m unittest discover -s tests
```

검색은 홈 디렉터리 아래 `Desktop/CMF-private/raw/2025`의 카탈로그를 읽습니다. 오프라인 평가는 `Desktop/github/smartCMF-quantitative/data/responses_long.csv`를 읽습니다. 경로는 각각 `--catalog`, `--responses`로 지정할 수 있습니다. 원본은 저장소 밖에 보관합니다.

## 평가 해석

- **개인** 각 평가 참가자의 전체 답변을 인덱싱 및 쿼리 확장 자료에서 제외합니다. 같은 검색기로 원문과 검색 근거 기반 어휘 확장을 비교합니다. 기본 범위는 참가자의 실험 세트이며, `--scope global`은 전체 시편을 검색합니다. 정답 시편의 Top-1/5/10, MRR, nDCG@10을 참가자 단위로 평균하고 동점은 가능한 순위에 걸쳐 평균합니다.
- **그룹** 같은 실험 세트의 세 명을 한 팀으로 묶고 팀원 답변 전체를 인덱싱에서 제외합니다. 팀마다 기본 10회씩 공통 목표, 다수 2명과 별도 목표 1명, 세 명의 서로 다른 목표를 평가합니다. 개인별로 정규화한 검색 점수의 단순 평균과 팀원별 시편 커버리지를 우선하는 추천을 비교합니다. 지표는 정답 시편의 추천 포함 여부이며 실제 선호도나 합의 형성은 별도 사용자 연구 대상입니다.
- **불확실성** 개인 Top-5와 2:1 그룹의 다수·소수 목표 적중률 차이는 참가자 또는 팀 단위의 대응 부트스트랩 5,000회로 95% 구간을 계산합니다. 이 구간은 현재 평가 폴드와 합성 팀에서 관찰한 차이의 변동 범위를 기술합니다.
- **빠른 실행** `lopo --max-folds 3`와 `group --max-teams 3 --trials-per-team 2`로 소수의 폴드나 팀만 실행할 수 있습니다.
