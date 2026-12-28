# Ethics-kku-v3.0

## 학습 데이터 준비

사용자별 학습 데이터는 `train-0_filter.json`을 그대로 사용한다. 댓글 데이터는 `train-0_comments.zip`을 같은 폴더에 풀어 사용한다.

저장소 최상위 폴더에서 다음 명령을 실행한다. 이미 수정한 `train-0_comments.json`이 있다면 덮어쓰기 전에 백업한다.

```sh
python -m zipfile -e personal_agent_SW/data/train-0_comments.zip personal_agent_SW/data
```

압축을 푼 뒤의 파일 구성은 다음과 같다.

```text
personal_agent_SW/data/
├── test.json
├── train-0_comments.json
├── train-0_comments.zip
└── train-0_filter.json
```

탐색기에서 직접 풀 때는 `train-0_comments` 하위 폴더가 생기지 않도록 한다. 압축을 푼 JSON은 `.gitignore`에 등록돼 있다.

## 그룹화 실행 전 설정

[`llm_grouping.py`](personal_agent_SW/llm_grouping.py)의 `_case_prompt()`는 기본값으로 빈 문자열을 반환한다. `submit`과 `sync`를 실행하려면 로컬에서 이 함수가 사용할 프롬프트를 지정해야 한다. 비어 있으면 API 요청 전에 실행이 중단된다.
