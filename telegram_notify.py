# telegram_notify.py
import os
import json
import requests
from typing import List, Optional, Dict
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
ADMIN_CHAT_ID      = (os.getenv("ADMIN_CHAT_ID") or "").strip()


# ----------------------- low-level helpers -----------------------
def _api(method: str) -> str:
    assert TELEGRAM_BOT_TOKEN, "Встановіть TELEGRAM_BOT_TOKEN у .env"
    return f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"

def _send_message(chat_id: str, text: str, **kw) -> Dict:
    data = {"chat_id": chat_id, "text": text}
    data.update(kw)
    resp = requests.post(_api("sendMessage"), data=data, timeout=60)
    return resp.json()

def _send_photo(chat_id: str,
                photo_path: str,
                caption: str = "",
                reply_markup: Dict | None = None,
                parse_mode: str | None = None) -> Dict:
    with open(photo_path, "rb") as f:
        files = {"photo": f}
        data = {"chat_id": chat_id}
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if reply_markup:
            data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
        resp = requests.post(_api("sendPhoto"), data=data, files=files, timeout=60)
    return resp.json()

def _send_media_group(chat_id: str, media: List[Dict], files: Dict[str, object]) -> Dict:
    """
    Альбом: media — список объектов {"type":"photo","media":"attach://<key>","caption": "..."}
    files — dict с открытыми файловыми объектами {key: file}
    """
    try:
        resp = requests.post(
            _api("sendMediaGroup"),
            data={"chat_id": chat_id, "media": json.dumps(media, ensure_ascii=False)},
            files=files,
            timeout=60,
        )
        return resp.json()
    finally:
        # аккуратно закрываем все файловые дескрипторы
        for f in files.values():
            try:
                f.close()
            except Exception:
                pass


# ----------------------- formatting helpers -----------------------
def _format_prefs(preferences: dict, phone: Optional[str] = None) -> str:
    """
    Возвращает текст блока «• ключ: значение».
    Телефон показываем первой строкой, если есть, и не дублируем его,
    если он уже присутствует в словаре prefs как 'телефон' / 'phone'.
    """
    prefs = (preferences or {}).copy()

    # вытащим телефон из prefs, если его туда уже положили
    if not phone:
        phone = prefs.pop("телефон", None) or prefs.pop("phone", None)
    else:
        # если телефон передан отдельно, удалим возможные ключи из prefs, чтобы не дублировать
        prefs.pop("телефон", None)
        prefs.pop("phone", None)

    lines: List[str] = []
    if phone:
        lines.append(f"• *телефон*: {phone}")

    for k, v in prefs.items():
        lines.append(f"• *{k}*: {v}")

    return "\n".join(lines)


def _snooze_keyboard(client_id: Optional[int]) -> Optional[Dict]:
    """
    Инлайн-клавиатура таймера.
    Формат callback_data:  sz|<client_id>|<minutes>  (сброс = 0 минут)
    """
    if client_id is None:
        return None
    row1 = [
        {"text": "⏱ 5м",  "callback_data": f"sz|{client_id}|5"},
        {"text": "10м",   "callback_data": f"sz|{client_id}|10"},
        {"text": "20м",   "callback_data": f"sz|{client_id}|20"},
    ]
    row2 = [
        {"text": "30м",   "callback_data": f"sz|{client_id}|30"},
        {"text": "60м",   "callback_data": f"sz|{client_id}|60"},
        {"text": "120м",  "callback_data": f"sz|{client_id}|120"},
    ]
    row3 = [
        {"text": "❌ Вимкнути таймер", "callback_data": f"sz|{client_id}|0"}
    ]
    return {"inline_keyboard": [row1, row2, row3]}


# ----------------------- public API -----------------------
def send_client_card(name: str,
                     preferences: dict,
                     photo_path: str,
                     chat_id: Optional[str] = None,
                     client_id: Optional[int] = None,
                     phone: Optional[str] = None) -> Dict:
    """
    Отправляет карточку клиента с фото.
    Если передан client_id — добавляет кнопки выбора таймера (snooze).
    Телефон можно передать отдельным аргументом `phone` или положить в preferences
    под ключом 'телефон' / 'phone'.
    """
    chat_id = chat_id or ADMIN_CHAT_ID
    assert chat_id, "Встановіть ADMIN_CHAT_ID у .env"

    caption = f"🔔 Клієнт повернувся: *{name}*"
    prefs_text = _format_prefs(preferences, phone=phone)
    if prefs_text:
        caption += "\n" + prefs_text

    kb = _snooze_keyboard(client_id)
    return _send_photo(chat_id, photo_path, caption=caption, reply_markup=kb, parse_mode="Markdown")


def send_unknown_face_alert(photo_path: str, token: str, chat_id: Optional[str] = None) -> Dict:
    """
    Одиночное фото unknown: кнопки 'Додати в базу' / 'Ігнорувати'.
    Обработчики callback’ів (add|<token> / ignore|<token>) реалізовані у bot_handler.py.
    """
    chat_id = chat_id or ADMIN_CHAT_ID
    assert chat_id, "Встановіть ADMIN_CHAT_ID у .env"

    kb = {
        "inline_keyboard": [
            [{"text": "➕ Додати в базу", "callback_data": f"add|{token}"}],
            [{"text": "🚫 Ігнорувати",   "callback_data": f"ignore|{token}"}]
        ]
    }
    return _send_photo(chat_id, photo_path,
                       caption="Знайдено нове обличчя. Додати до бази?",
                       reply_markup=kb)


def send_unknown_batch_alert(
    photo_paths: List[str],
    tokens: List[str],
    chat_id: Optional[str] = None,
    group_prefix: Optional[str] = None,
) -> Dict:
    """
    Шлём альбом фото unknown + сообщение с кнопками выбора (add|<token>)
    и кнопкой '🚫 Ігнорувати пакет' (ignoregrp|<prefix>).
    Префикс берём из аргумента group_prefix, а если он не задан — из первой части tokens[0] до '-'.
    """
    chat_id = chat_id or ADMIN_CHAT_ID
    assert chat_id, "Встановіть ADMIN_CHAT_ID у .env"
    assert len(photo_paths) == len(tokens) and len(photo_paths) > 0

    # 1) Альбом
    media: List[Dict] = []
    files: Dict[str, object] = {}
    for i, p in enumerate(photo_paths):
        key = f"photo{i}"
        files[key] = open(p, "rb")
        item = {"type": "photo", "media": f"attach://{key}"}
        if i == 0:
            item["caption"] = "Знайдено нове обличчя"
        media.append(item)

    resp = _send_media_group(chat_id, media, files)

    # 2) Клавиатура выбора + «Ігнорувати пакет»
    #   раскладка по 3 кнопки в ряд
    rows: List[List[Dict]] = []
    row: List[Dict] = []
    for i, tok in enumerate(tokens, 1):
        row.append({"text": str(i), "callback_data": f"add|{tok}"})
        if len(row) == 3:
            rows.append(row); row = []
    if row:
        rows.append(row)

    # Вычислить префикс пакета (если не передан явно)
    if not group_prefix:
        parts = tokens[0].split("-", 1)
        if len(parts) == 2 and parts[0]:
            group_prefix = parts[0]

    # Кнопка "игнорировать пакет" (если есть понятный префикс)
    if group_prefix:
        rows.append([{"text": "🚫 Ігнорувати пакет", "callback_data": f"ignoregrp|{group_prefix}"}])

    kb = {"inline_keyboard": rows}
    _send_message(chat_id, "Оберіть фото для додавання:", reply_markup=json.dumps(kb, ensure_ascii=False))

    return resp
