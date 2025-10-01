# test_send.py — финальная проверка
from pathlib import Path
import os, requests
from dotenv import load_dotenv

# Явно укажем путь к .env рядом со скриптом
DOTENV = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=DOTENV, override=True)

TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
CHAT  = (os.getenv("ADMIN_CHAT_ID") or "").strip()

print("Interpreter:", os.sys.executable)
print("CWD:", os.getcwd())
print("ENV file exists:", DOTENV.exists())
print("TOKEN is None?", not bool(TOKEN))
print("CHAT is None?", not bool(CHAT))

assert TOKEN, "Нет TELEGRAM_BOT_TOKEN"
assert CHAT,  "Нет ADMIN_CHAT_ID"

# 1) Проверим токен
gm = requests.get(f"https://api.telegram.org/bot{TOKEN}/getMe")
print("getMe:", gm.status_code, gm.text)
gm.raise_for_status()

# 2) Если токен ОК — отправим сообщение
r = requests.get(
    f"https://api.telegram.org/bot{TOKEN}/sendMessage",
    params={"chat_id": CHAT, "text": "ping от бота ✅"}
)
print("sendMessage:", r.status_code, r.text)
