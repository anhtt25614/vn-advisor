@echo off
rem Mot nut: tai them du lieu moi, tinh lai toan bo, tinh bang do nhay. Loi o buoc nao thi dung o buoc do.
chcp 65001 >nul
cd /d "%~dp0"
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
set PYTHONIOENCODING=utf-8
%PY% tai_du_lieu.py --cap_nhat || goto loi
%PY% chay_pipeline.py || goto loi
%PY% phan_tich_bo_sung.py || goto loi
echo Xong. Nhat ky: ket_qua\nhat_ky_chay.txt
pause
exit /b 0
:loi
echo Co loi. Xem dong bao loi phia tren va ket_qua\nhat_ky_chay.txt. Web van dung ket qua cua lan chay truoc.
pause
exit /b 1
