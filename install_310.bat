@echo off
cd /d "%~dp0"
py -3.10 -V || (echo Need Python 3.10 x64 & pause & exit /b 1)
py -3.10 -m venv .venv310
call .venv310\Scripts\activate.bat
python -m pip install --upgrade pip
pip install numpy pillow requests python-dotenv opencv-python
pip install dlib-bin==19.24.6
pip install face_recognition==1.3.0
echo Done. Now run run_all.bat or:
echo   python bot_handler.py
echo   python recognize_and_notify.py
pause
