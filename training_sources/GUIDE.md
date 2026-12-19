# 여백 자동 학습 자료 폴더 (`training_sources/`)

이 폴더 안에 **아무 `.txt`, `.md`, `.json`, `.csv`, 코드 파일(`.ts`, `.tsx`, `.js`, `.py`, `.java`, `.c`, `.cpp`, `.go`, `.rs`, `.html`, `.css`, `.sql` 등)**을 넣기만 하면 GitHub Actions가 자동으로 모든 파일을 읽어 **수백~수천 스텝** 학습한 뒤 `public/model/yeobaek_model.json`을 업데이트합니다.

- 이미지/압축/실행 파일 같은 바이너리 파일은 자동으로 건너뜁니다.
- 하위 폴더를 여러 개 만들어도 끝까지 재귀적으로 탐색합니다.
- `GUIDE.md`는 학습에서 자동으로 제외됩니다.

## 지원하는 학습 형식

### 1. 일반 텍스트 / 코딩 파일 (자동 포함)
그냥 `.txt`, `.py`, `.ts`, `.js`, `.md` 등을 넣으면 `TinyGPT` 디코더의 말뭉치에 파일 경로와 함께 자동으로 합쳐집니다.

### 2. 질문/답변 형식 `.txt` 또는 `.md`
아래처럼 적으면 **인코더(의도 분류기)**와 **GPT 디코더** 둘 다에 자동으로 학습됩니다.

```text
질문: 파이썬 리스트와 튜플 차이가 뭐야
답변: 리스트는 수정할 수 있지만 튜플은 한번 만들면 바꿀 수 없는 자료형이야.

Q: 깃허브 액션은 뭐야
A: 저장소에 코드를 올릴 때 테스트나 학습을 자동으로 돌려주는 기능이야.
```

### 3. 구조화된 `.json` 파일
배열 형태로 넣으면 자동으로 기존 `training_data/dataset.json`과 병합됩니다.

```json
[
  {
    "id": "custom_greeting",
    "label": "커스텀 인사",
    "canonical": "여백아 반가워",
    "answer": "반가워! 오늘 어떤 이야기를 나눠볼까?",
    "examples": ["여백아 반가워", "여백 안녕", "오 여백아"]
  }
]
```

## GitHub에서 수천 번 자동 학습 돌리는 법

1. 이 저장소를 GitHub에 푸시합니다.
2. `training_sources/` 폴더에 원하는 `.txt` / 코드 파일을 올리면 **자동으로 학습이 시작**됩니다.
3. 스텝 수를 직접 지정해 수천~만 번 학습하려면 GitHub 상단 **Actions → Auto-Train Yeobaek LLM → Run workflow**에서 `gpt_steps`(예: `5000`), `encoder_steps`(예: `500`)를 입력해 실행하세요.
4. 학습이 끝나면 GitHub 봇이 `public/model/yeobaek_model.json`과 `public/model/training_report.json`을 자동으로 커밋합니다.

## 내 컴퓨터에서 바로 실행하기

```bash
npm run train:auto -- --gpt-steps 3000 --encoder-steps 400
```

저장소의 모든 코드 파일까지 함께 학습시키려면:

```bash
npm run train:auto -- --gpt-steps 4000 --include-repo-code
```
