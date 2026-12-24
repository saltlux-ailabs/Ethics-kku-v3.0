# Ethics-kku-v3.0

과거 댓글을 바탕으로 사용자의 가치관 프로필을 만들고, 새 게시글에 등장하는 행동을 그 사용자가 받아들일지 예측한다. 입력은 게시글 제목과 본문, 사용자 프로필이다. 예측 결과는 `acceptable`(수용)과 `unacceptable`(수용 불가) 두 가지다.

| 폴더 | 용도 | 데이터 규모 |
| --- | --- | --- |
| [personal_agent_test](personal_agent_test/) | 저장된 프로필로 예측과 평가 실행 | 사용자 2명, 게시글 10건 |
| [personal_agent_SW](personal_agent_SW/) | 분포 추정, 군집화, 프로필 생성, 예측 및 평가 | 사용자 100명, 평가 게시글 11,473건 |

## 예제 실행

예제에는 [입력 데이터](personal_agent_test/data/test.json)와 [프로필](personal_agent_test/results/profile/profiles.json)이 들어 있다. 학습 데이터 압축을 풀거나 프로필을 새로 만들 필요가 없다.

> 기본 설정은 게시글 10건을 5회 반복해 **총 50회** `gpt-4o-mini`를 호출한다. 게시글과 프로필이 OpenAI로 전송되며 사용료가 발생할 수 있다. 한 번만 실행하려면 `predict_judgment.py`에서 `num_run = 1`로 변경한다.

### 1. 환경 준비

저장소 최상위 폴더에서 시작한다. 아래 명령은 Python 3.13 기준이며, 환경에 따라 `python` 대신 `python3`를 사용한다.

```sh
cd personal_agent_test
python -m pip install openai datasets tqdm
python -c "from pathlib import Path; Path('results/prediction').mkdir(parents=True, exist_ok=True)"
```

### 2. API 키 설정

[예측 스크립트](personal_agent_test/predict_judgment.py) 하단에서 `api_key`에 빈 문자열을 대입하는 줄을 아래 두 줄로 교체한다. 기존 코드는 `OPENAI_API_KEY` 환경 변수를 빈 값으로 덮어쓴다. 변경 후에는 키를 파일에 저장하지 않고 실행할 때 입력한다.

```python
from getpass import getpass
api_key = getpass("OpenAI API key: ")
```

### 3. 예측과 평가

`personal_agent_test/`에서 두 명령을 순서대로 실행한다.

```sh
python predict_judgment.py
python get_metrics.py
```

- **예측 결과** · 기본 설정에서는 `results/prediction/`에 `test_1118_1.json`부터 `test_1118_5.json`까지 생성된다.
- **평가 지표** · [get_metrics.py](personal_agent_test/get_metrics.py)는 파일별 정확도와 그 평균을 출력한다. 이전 실행의 `test_1118_*.json`도 집계하므로 조건을 바꿀 때는 기존 결과를 `personal_agent_test/` 밖으로 옮긴다.

## 전체 실험

각 단계의 스크립트를 따로 실행한다. 군집화에는 별도 입력 파일이 필요하며, 앞 단계의 출력 파일명과 다음 단계의 입력 파일명을 맞춰야 한다.

### 학습 데이터 압축 해제

저장소 최상위 폴더에서 실행한다. 예제 폴더에 있다면 먼저 `cd ..`로 돌아온다. 이미 수정한 `train-0_comments.json`이 있다면 덮어쓰기 전에 백업한다.

```sh
python -m zipfile -e personal_agent_SW/data/train-0_comments.zip personal_agent_SW/data
```

압축을 풀면 아래 세 파일이 같은 폴더에 있어야 한다. 탐색기에서 직접 풀 때는 `train-0_comments/` 하위 폴더가 생기지 않도록 한다. 압축을 푼 JSON은 `.gitignore`에 등록돼 있다.

| `personal_agent_SW/data/` | 내용 |
| --- | --- |
| `train-0_filter.json` | 사용자별 댓글과 판단이 담긴 게시글 23,030건 |
| `train-0_comments.json` | 게시글 23,047건에 달린 댓글 66,845개 |
| `test.json` | 평가할 게시글과 정답, 프로필 인덱스 |

### 스크립트 구성

각 스크립트는 현재 작업 폴더를 기준으로 파일을 찾는다. `personal_agent_SW/`로 이동한 뒤 실행한다. 군집화까지 진행할 경우 예제 패키지 외에 다음 패키지를 설치한다.

```sh
cd personal_agent_SW
python -m pip install openai datasets tqdm
python -m pip install numpy scikit-learn umap-learn hdbscan
python -c "from pathlib import Path; Path('results/prediction').mkdir(parents=True, exist_ok=True)"
```

| 스크립트 | 주요 작업 |
| --- | --- |
| [estimate_personal_distribution.py](personal_agent_SW/estimate_personal_distribution.py) | 사용자가 남긴 댓글에서 판단 근거의 분포 추정 |
| [estimate_population_distribution.py](personal_agent_SW/estimate_population_distribution.py) | 같은 게시글에 달린 여러 댓글에서 판단 근거의 분포 추정 |
| [estimate_deviation.py](personal_agent_SW/estimate_deviation.py) | 개인과 집단의 판단 근거 비교 |
| [cluster_sweep_hparam.py](personal_agent_SW/cluster_sweep_hparam.py) | UMAP과 HDBSCAN의 설정별 군집 품질 비교 |
| [cluster_per_author.py](personal_agent_SW/cluster_per_author.py) | 사용자별 게시글 군집화 |
| [llm_grouping.py](personal_agent_SW/llm_grouping.py) | 군집 내 게시글을 가치 갈등 유형별로 분류 |
| [generate_profile.py](personal_agent_SW/generate_profile.py) | 가치 간 우선순위와 판단 근거를 바탕으로 군집별 프로필 생성 |
| [predict_judgment.py](personal_agent_SW/predict_judgment.py) | 게시글에 대응하는 프로필을 선택해 사용자 판단 예측 |
| [preprocess.py](personal_agent_SW/preprocess.py) | 분포·군집 데이터 가공 및 모델 응답에서 판단 레이블 추출 |
| [get_metrics.py](personal_agent_SW/get_metrics.py) | 사용자별 정확도와 Macro F1, 전체 게시글 정확도 계산 |

### 실험별 설정

- **입력 파일** · 군집화에 필요한 `COMMENTS.pkl`, `COMMENTS_refined.pkl`, `SPLITS.pkl`과 게시글 임베딩(`sid_embeddings_postinfo_abst_value.pkl`)은 저장소에 포함되어 있지 않다. 각 스크립트의 `DATA_DIR`, `EMB_DIR`, `OUT_DIR`을 실제 경로에 맞춘다.
- **게시글 매칭** · `estimate_deviation.py`는 배열 순서로 두 분포를 짝짓는다. 댓글 데이터에 게시글 17건이 더 있으므로 두 분포 파일에서 `user`와 `post_id`가 모두 일치하는 항목을 찾아 개인 데이터 순서에 맞춘다.
- **배치 크기** · `estimate_population_distribution.py`는 기본적으로 댓글 50,000개까지만 요청한다. 전체 댓글을 처리하려면 입력을 나눠 실행하고 결과를 합친다.
- **예측 입력** · `predict_judgment.py`에서 `read_file`을 `test.json`으로 변경하고 `profile_file`에는 `results/profile/` 아래의 프로필 파일명을 지정한다. 사용자별로 `postinfo_center`가 프로필 목록의 인덱스와 일치해야 한다.
- **API 키** · `api_key`가 빈 문자열인 스크립트는 예제와 같은 방식으로 설정한다. `llm_grouping.py`는 `OPENAI_API_KEY` 환경 변수를 직접 읽는다.

### 예측 결과 후처리

`preprocess.py`를 직접 실행하면 `postproc_prediction()`이 호출된다. 하단의 `read_file`에 `results/prediction/` 안의 예측 파일명을 지정한다. 입력이 `run.json`이면 같은 폴더에 `run_postproc.json`이 생성된다. 이 파일명을 `get_metrics.py`의 `read_file`에 지정한다.

```sh
python preprocess.py
python get_metrics.py
```

정답 필드 `judgment`에서 `1`은 `acceptable`, `0`은 `unacceptable`이다. 현재 `preprocess.py`와 예제 예측 스크립트는 `unacceptable` 한 단어만 받은 경우 `acceptable`로 잘못 읽는다. 평가 전 모델 응답이 `{"judgment": "unacceptable"}`처럼 레이블을 담은 JSON 형식인지 확인한다.
