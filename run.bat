@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not defined HF_HOME set HF_HOME=D:\huggingface
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
if not exist .venv\Scripts\python.exe (
  echo [setup] creating virtual environment...
  py -3.12 -m venv .venv || goto :error
  .venv\Scripts\python -m pip install -e ".[cuda]" || goto :error
)
start "" http://localhost:8000
.venv\Scripts\python -m meeting_notes %*
goto :eof
:error
echo Setup failed.
pause
