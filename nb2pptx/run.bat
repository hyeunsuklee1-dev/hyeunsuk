@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo [안내] .venv 가상환경이 없습니다. README.md 의 설치 순서를 먼저 진행해 주세요.
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py
pause
