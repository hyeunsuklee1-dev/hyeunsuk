# NotebookLM PDF → 편집 가능한 PPTX

NotebookLM으로 만든 PDF(페이지 전체가 이미지)를 **글자를 고칠 수 있는 PPTX**로 바꾸는 로컬 앱입니다.
외부 API를 쓰지 않고, 모든 처리는 이 컴퓨터에서만 실행됩니다.

| 단계 | 하는 일 | 사용 도구 |
|---|---|---|
| ① 글자 찾기 | 2배 확대 후 글자 위치와 내용 인식 | PaddleOCR (한국어) |
| ② 글자 지우기 | 인식한 글자 영역을 배경으로 채움 | LaMa(깨끗함) 또는 opencv(빠름) |
| ③ 확인·수정 | 표에서 글자, 크기, 굵게, 색, 정렬 수정 | Gradio 화면 |
| ④ PPTX 만들기 | 지운 배경 + 편집 가능한 텍스트 상자 | python-pptx |

## 설치 (Windows, PowerShell, 이 폴더에서)

```
winget install Python.Python.3.12
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps simple-lama-inpainting
```

- 실행 정책 오류가 나면 먼저 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`을 실행합니다.
- 처음 변환할 때 PaddleOCR 모델과 LaMa 모델(약 200MB)을 내려받습니다.
  회사·기관망이라면 `paddle-model-ecology.bj.bcebos.com`과 `github.com` 접속 허용이 필요할 수 있습니다.

## 실행

`run.bat`을 더블클릭하거나, 다음 명령을 실행합니다.

```
.\.venv\Scripts\python.exe app.py
```

브라우저에서 `http://127.0.0.1:7860` 화면이 열립니다. 작업 결과는 `ui_work\` 폴더에 쪽별로 저장되어,
나중에 **폴더 열기**로 이어서 고칠 수 있습니다.

## 화면 사용법

| 항목 | 설명 |
|---|---|
| 상자 색 | 초록 = 신뢰도 0.9 이상, 주황 = 0.8~0.9, 빨강 = 0.8 미만 (확인 필요) |
| 텍스트 | `↵` 표시가 줄바꿈입니다 |
| 지움 | 체크하면 원본 글자를 배경에서 지웁니다 |
| 상자 | 체크하면 PPT에 편집 가능한 텍스트 상자를 만듭니다 |
| 변경 적용 | 표 수정 내용을 반영하고 글자를 다시 지웁니다 |
| 삭제 / 병합 / 줄 단위 분리 | 블록 ID에 `3` 또는 `3,4`처럼 입력 후 누릅니다 |
| 원본 숨김 레이어 | 원본 그림을 PPT 맨 뒤에 숨긴 채로 넣습니다 (선택 창에서 다시 보이게 할 수 있음) |

## 알려진 한계

- 띄어쓰기, 기호(➡, ①), 일부 글자는 OCR이 틀릴 수 있어 표에서 확인이 필요합니다.
- 굵게 여부는 글자 크기(16pt 이상)로 추정합니다.
- 글자 크기와 위치는 맑은 고딕 기준 추정값입니다. PowerPoint에서 실제 모습을 확인해 주세요.
