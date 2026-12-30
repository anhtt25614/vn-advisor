@echo off
rem Mo web VN-Advisor tren may (trinh duyet tu mo http://localhost:8501)
chcp 65001 >nul
cd /d "%~dp0"
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
%PY% -m streamlit run app.py --server.headless false
pause
