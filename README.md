# Ethics-kku-v3.0

## 학습 데이터 준비

댓글 데이터를 사용하려면 `personal_agent_SW/data/train-0_comments.zip`을 한 번 풀어 주세요. 같은 폴더의 `train-0_filter.json`은 그대로 사용합니다.

1. 저장소 최상위 폴더에서 터미널을 엽니다. 이미 `train-0_comments.json`을 수정했다면 덮어쓰기 전에 백업해 주세요.
2. Python 3으로 아래 명령을 실행합니다. 환경에 따라 `python` 대신 `python3`를 사용하세요.

   ```sh
   python -m zipfile -e personal_agent_SW/data/train-0_comments.zip personal_agent_SW/data
   ```

3. `personal_agent_SW/data/`에 아래 세 파일이 나란히 있는지 확인합니다.

   ```text
   personal_agent_SW/data/
   ├── train-0_comments.json
   ├── train-0_comments.zip
   └── train-0_filter.json
   ```

파일 탐색기로 직접 풀 때도 `train-0_comments` 하위 폴더가 생기지 않도록 주의하세요. 압축을 푼 JSON 파일은 `.gitignore`에 등록되어 있어 Git에 다시 추가할 필요가 없습니다.
