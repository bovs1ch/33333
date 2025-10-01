@echo off
cd /d %~dp0
call .venv\Scripts\activate
start "Recognizer" cmd /k python recognize_and_notify.py
start "Bot"        cmd /k python bot_handler.py
