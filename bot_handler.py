# bot_handler.py
from db import init_all
init_all()  # створюємо всі таблиці (clients, pendings, admin_states)

import os, time, json, requests, shutil, re, math, sqlite3
import numpy as np
import cv2
import face_recognition
from dotenv import load_dotenv
from db import (
    pending_get, pending_pop,
    admin_state_set, admin_state_get, admin_state_clear,
    add_client, get_all_clients, get_client_by_id,
    delete_client,
    update_client_name, update_client_prefs,
    DB_PATH,
)

PERMA_SNOOZE_MINUTES = 60 * 24 * 365 * 50  # 50 років (~ назавжди)

# ─ телефон (якщо є у db.py)
try:
    from db import update_client_phone  # type: ignore
except Exception:
    update_client_phone = None

# ─ пакетне видалення pending за префіксом (для ignoregrp)
try:
    from db import pending_pop_group  # type: ignore
except Exception:
    def pending_pop_group(prefix: str) -> int:
        like = f"{prefix}-%"
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM pendings WHERE token LIKE ?", (like,))
        cnt = int(c.fetchone()[0] or 0)
        c.execute("DELETE FROM pendings WHERE token LIKE ?", (like,))
        conn.commit(); conn.close()
        return cnt

# ─ «скидання годинного КД» unknown (після видалення клієнта)
try:
    from db import reset_unknown_cooldowns  # type: ignore
except Exception:
    def reset_unknown_cooldowns() -> None:
        conn = sqlite3.connect(DB_PATH); c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS unknown_snoozes(sig TEXT PRIMARY KEY, until_ts INTEGER NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS unknown_pending(sig TEXT PRIMARY KEY, token TEXT NOT NULL, created_at INTEGER NOT NULL)""")
        c.execute("DELETE FROM unknown_snoozes")
        c.execute("DELETE FROM unknown_pending")
        conn.commit(); conn.close()

# ─ таймер (snooze)
try:
    from db import set_snooze_minutes, clear_snooze  # type: ignore
except Exception:
    import sqlite3 as _sqlite3
    def _ensure_snooze_table():
        conn = _sqlite3.connect(DB_PATH); c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS client_snoozes(
            client_id INTEGER PRIMARY KEY,
            until_ts  INTEGER NOT NULL
        )""")
        conn.commit(); conn.close()
    def set_snooze_minutes(client_id: int, minutes: int) -> int:
        _ensure_snooze_table()
        until = int(time.time()) + int(minutes) * 60
        conn = _sqlite3.connect(DB_PATH); c = conn.cursor()
        c.execute("INSERT OR REPLACE INTO client_snoozes(client_id, until_ts) VALUES (?,?)",
                  (int(client_id), until))
        conn.commit(); conn.close()
        return until
    def clear_snooze(client_id: int) -> None:
        _ensure_snooze_table()
        conn = _sqlite3.connect(DB_PATH); c = conn.cursor()
        c.execute("DELETE FROM client_snoozes WHERE client_id=?", (int(client_id),))
        conn.commit(); conn.close()

load_dotenv()
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
ADMIN = os.environ.get("ADMIN_CHAT_ID")

API = f"https://api.telegram.org/bot{TOKEN}"

# ============ експорт БД (TXT) ============
EXPORTS_DIR = os.path.join(os.path.dirname(__file__), "exports")

def _send_document(chat_id: str, path: str, caption: str = ""):
    with open(path, "rb") as f:
        files = {"document": f}
        data = {"chat_id": chat_id, "caption": caption or os.path.basename(path)}
        return requests.post(f"{API}/sendDocument", data=data, files=files, timeout=60).json()

def export_clients_to_txt() -> str:
    clients = get_all_clients()
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(EXPORTS_DIR, f"clients_{ts}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Експорт клієнтів — {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Всього записів: {len(clients)}\n")
        f.write("=" * 40 + "\n\n")
        for c in clients:
            prefs = c.get("preferences") or {}
            phone = (c.get("phone") or prefs.get("телефон") or prefs.get("phone") or "")
            prefs_no_phone = {k: v for k, v in prefs.items() if k.lower() not in ("телефон", "phone")}
            f.write(f"ID: {c['id']}\n")
            f.write(f"Ім’я: {c['name']}\n")
            if phone:
                f.write(f"Телефон: {phone}\n")
            if prefs_no_phone:
                f.write("Переваги:\n")
                for k, v in prefs_no_phone.items():
                    f.write(f"  - {k}: {v}\n")
            f.write("-" * 40 + "\n\n")
    return path

# -----------------------------
# Telegram helpers
# -----------------------------
def tg(method, **params):
    return requests.get(f"{API}/{method}", params=params, timeout=60).json()

def tg_send(chat_id, text, **kw):
    return tg("sendMessage", chat_id=chat_id, text=text, **kw)

def slugify(name: str) -> str:
    s = re.sub(r'[^A-Za-z0-9а-яА-ЯёЁіїєґІЇЄҐ _-]+', '', name or '')
    s = s.strip().replace(' ', '_')
    return s or 'client'

# телефон → нормализация
def normalize_phone(s: str) -> str:
    if not s: return ""
    s = s.strip()
    if s in ("-", "—", "нет", "no", "Ні", "ні"):
        return ""
    plus = "+" if s.startswith("+") else ""
    digits = "".join(ch for ch in s if ch.isdigit())
    return plus + digits if digits else ""

# -----------------------------
# Face encoding (устойчивый)
# -----------------------------
def _first_encoding(img_rgb, model="hog", up=0, num_jitters=1):
    boxes = face_recognition.face_locations(img_rgb, number_of_times_to_upsample=up, model=model)
    if not boxes:
        return None
    encs = face_recognition.face_encodings(img_rgb, boxes, num_jitters=num_jitters)
    return encs[0] if encs else None

def encode_face_from_file(path):
    img = face_recognition.load_image_file(path)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    if not img.flags["C_CONTIGUOUS"]:
        img = np.ascontiguousarray(img)

    h, w = img.shape[:2]
    min_side = min(h, w)

    for up in (0, 1, 2):
        enc = _first_encoding(img, model="hog", up=up, num_jitters=1)
        if enc is not None:
            return enc

    if min_side < 160:
        scale = (160.0 / max(1, min_side)) * 1.4
        big = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        big = np.ascontiguousarray(big)
        for up in (0, 1, 2):
            enc = _first_encoding(big, model="hog", up=up, num_jitters=1)
            if enc is not None:
                return enc

    try:
        enc = _first_encoding(img, model="cnn", up=0, num_jitters=1)
        if enc is not None:
            return enc
    except Exception:
        pass

    big2 = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    big2 = np.ascontiguousarray(big2)
    enc = _first_encoding(big2, model="hog", up=1, num_jitters=1)
    return enc

# -----------------------------
# Клавіатури
# -----------------------------
def admin_reply_kb():
    kb = {
        "keyboard": [
            [{"text": "📋 Клієнти"}],
            [{"text": "📤 Вигрузка бази"}],
        ],
        "resize_keyboard": True,
        "one_time_keyboard": False,
    }
    return json.dumps(kb, ensure_ascii=False)

def send_clients_page(chat_id: str, page: int = 0, page_size: int = 8):
    clients = get_all_clients()
    if not clients:
        tg_send(chat_id, "База клієнтів порожня.", reply_markup=admin_reply_kb())
        return

    total = len(clients)
    pages = max(1, math.ceil(total / page_size))
    page = max(0, min(page, pages - 1))

    start = page * page_size
    end = min(start + page_size, total)
    chunk = clients[start:end]

    text_lines = [f"📋 Клієнти ({start+1}–{end} з {total})"]
    rows = []
    for c in chunk:
        title = f"👤 {c['name']}"
        rows.append([{"text": title, "callback_data": f"show|{c['id']}"}])

    # інлайн-експорт в кінці
    rows.append([{"text": "📤 Вигрузка", "callback_data": "export"}])

    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": f"clients|{page-1}"})
    nav.append({"text": f"{page+1}/{pages}", "callback_data": "noop"})
    if page < pages - 1:
        nav.append({"text": "▶️", "callback_data": f"clients|{page+1}"})
    if nav:
        rows.append(nav)

    markup = json.dumps({"inline_keyboard": rows}, ensure_ascii=False)
    tg_send(chat_id, "\n".join(text_lines), reply_markup=markup)

def client_actions_markup(cid: int):
    rows = [
        [{"text": "🗑️ Видалити", "callback_data": f"del|{cid}"}],
        [{"text": "✏️ Змінити ім’я", "callback_data": f"rename|{cid}"}],
        [{"text": "💇 Змінити переваги", "callback_data": f"reprefs|{cid}"}],
        [{"text": "📞 Змінити телефон", "callback_data": f"rephone|{cid}"}],
        [{"text": "⏱️ Таймер", "callback_data": f"timer|{cid}"}],
        [{"text": "🧹 Скинути таймер", "callback_data": f"snooze_clear|{cid}"}],
        [{"text": "⬅️ До списку", "callback_data": "clients|0"}],
    ]
    return json.dumps({"inline_keyboard": rows}, ensure_ascii=False)

def timer_menu_markup(cid: int):
    mins = [5, 10, 20, 30, 60, 120]
    row1 = [{"text": f"{m} хв", "callback_data": f"snooze|{cid}|{m}"} for m in mins[:3]]
    row2 = [{"text": f"{m} хв", "callback_data": f"snooze|{cid}|{m}"} for m in mins[3:]]

    # новая кнопка «назавжди» ставит дуже великий таймер
    row_perm = [{"text": "♾️ Ігнорувати назавжди", "callback_data": f"snooze|{cid}|{PERMA_SNOOZE_MINUTES}"}]

    rows = [
        row1,
        row2,
        row_perm,  # ⬅️ новий ряд
        [{"text": "🧹 Скинути таймер", "callback_data": f"snooze_clear|{cid}"}],
        [{"text": "◀️ Назад", "callback_data": f"show|{cid}"}],
    ]
    return json.dumps({"inline_keyboard": rows}, ensure_ascii=False)

def send_client_card(chat_id: str, c: dict):
    caption_lines = [f"👤 *{c['name']}*"]
    ph = (c.get("phone") or "").strip()
    if not ph:
        prefs_tmp = c.get("preferences") or {}
        ph = (prefs_tmp.get("телефон") or prefs_tmp.get("phone") or "").strip()
    if ph:
        caption_lines.append(f"📞 {ph}")
    prefs = c.get("preferences") or {}
    for k, v in prefs.items():
        if k.lower() in ("телефон", "phone"):
            continue
        caption_lines.append(f"• *{k}*: {v}")
    cap = "\n".join(caption_lines) if caption_lines else c['name']

    markup = client_actions_markup(c["id"])
    p = c.get("photo_path")
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            requests.post(
                f"{API}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": cap,
                    "parse_mode": "Markdown",
                    "reply_markup": markup,
                },
                files={"photo": f},
                timeout=60,
            )
    else:
        tg_send(chat_id, cap, parse_mode="Markdown", reply_markup=markup)

# -----------------------------
# Helpers
# -----------------------------
def _pending_exists(token: str):
    """Вертає dict(pending) якщо запис існує і файл на диску присутній, інакше None."""
    p = pending_get(token)
    if not p:
        return None
    path = p.get("photo_path")
    if not path or not os.path.exists(path):
        return None
    return p

# -----------------------------
# Main polling loop
# -----------------------------
def main():
    tg("deleteWebhook")  # long polling

    offset = 0
    print("bot_handler: polling started")
    while True:
        try:
            upd = tg("getUpdates", offset=offset, timeout=50)
            if not upd.get("ok"):
                time.sleep(2)
                continue

            for u in upd.get("result", []):
                offset = u["update_id"] + 1

                # ===== 1) Inline-кнопки =====
                if "callback_query" in u:
                    cq = u["callback_query"]
                    chat_id = str(cq["message"]["chat"]["id"])
                    data = cq.get("data") or ""

                    if ADMIN and chat_id != str(ADMIN):
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text="Не дозволено")
                        continue

                    # --- із unknown: додати / ігнорувати ---
                    if data.startswith("add|"):
                        token = data.split("|", 1)[1]

                        p = _pending_exists(token)
                        if not p:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Фото вже недоступне")
                            # прибираємо клавіатуру
                            tg("editMessageReplyMarkup",
                               chat_id=chat_id,
                               message_id=cq["message"]["message_id"],
                               reply_markup=json.dumps({"inline_keyboard": []}))
                            continue

                        # фіксуємо шлях до фото одразу
                        admin_state_set(chat_id, {"step": "await_name", "token": token, "src": p["photo_path"]})
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text="Введіть ім’я клієнта")
                        tg_send(chat_id, "Введіть *ім’я* клієнта:", parse_mode="Markdown")
                        continue

                    # ігнорувати одне фото
                    if data.startswith("ignore|"):
                        token = data.split("|", 1)[1]
                        try:
                            pending_pop(token)
                        except Exception:
                            pass
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text="Ігноровано")
                        tg("editMessageCaption",
                           chat_id=chat_id,
                           message_id=cq["message"]["message_id"],
                           caption="(Ігноровано)",
                           reply_markup=json.dumps({"inline_keyboard": []}))
                        continue

                    # ігнорувати весь пакет: ignoregrp|<prefix>
                    if data.startswith("ignoregrp|"):
                        prefix = data.split("|", 1)[1]
                        cnt = pending_pop_group(prefix)
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text=f"Ігноровано {cnt} фото")
                        tg_send(chat_id, f"🚫 Пакет *{prefix}* — ігноровано {cnt} фото.", parse_mode="Markdown")
                        continue

                    # --- список клієнтів і картка ---
                    if data.startswith("clients|"):
                        try:
                            page = int(data.split("|", 1)[1])
                        except Exception:
                            page = 0
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        send_clients_page(chat_id, page=page)
                        continue

                    if data.startswith("show|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        c = get_client_by_id(cid)
                        if not c:
                            tg_send(chat_id, "Клієнта не знайдено.", reply_markup=admin_reply_kb())
                            continue
                        send_client_card(chat_id, c)
                        continue

                    # --- Експорт з інлайн-кнопки ---
                    if data == "export":
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        path = export_clients_to_txt()
                        _send_document(chat_id, path, caption="Експорт клієнтів")
                        tg_send(chat_id, f"Файл збережено: {path}")
                        continue

                    # --- видалити ---
                    if data.startswith("del|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        c = get_client_by_id(cid)
                        if not c:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Вже видалено/не знайдено")
                            continue
                        del_kb = {
                            "inline_keyboard": [
                                [{"text": "✅ Так, видалити", "callback_data": f"delconfirm|{cid}"}],
                                [{"text": "↩️ Скасувати",     "callback_data": "delcancel"}]
                            ]
                        }
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        tg_send(
                            chat_id,
                            f"❗ Ви дійсно хочете *видалити* клієнта **{c['name']}** (id={cid})?\nДія незворотна.",
                            parse_mode="Markdown",
                            reply_markup=json.dumps(del_kb, ensure_ascii=False),
                        )
                        continue

                    if data.startswith("delconfirm|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        ok, photo_path = delete_client(cid)
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        if ok:
                            if photo_path and os.path.exists(photo_path):
                                try: os.remove(photo_path)
                                except Exception: pass
                            # важливо: повний ресет unknown-кд/пакетів
                            reset_unknown_cooldowns()
                            tg_send(chat_id, f"🗑️ Клієнта (id={cid}) *видалено*.\n⟲ Unknown-кулдауни скинуто.", parse_mode="Markdown")
                            send_clients_page(chat_id, page=0)
                        else:
                            tg_send(chat_id, "⛔ Не вдалось видалити (можливо, вже видалено).")
                        continue

                    if data == "delcancel":
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text="Скасовано")
                        continue

                    # --- змінити ім'я ---
                    if data.startswith("rename|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        c = get_client_by_id(cid)
                        if not c:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Не знайдено")
                            continue
                        admin_state_set(chat_id, {"step": "await_new_name", "cid": cid})
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        tg_send(chat_id, f"Введіть *нове ім’я* для клієнта (id={cid}):", parse_mode="Markdown")
                        continue

                    # --- змінити переваги ---
                    if data.startswith("reprefs|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        c = get_client_by_id(cid)
                        if not c:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Не знайдено")
                            continue
                        admin_state_set(chat_id, {"step": "await_new_prefs", "cid": cid})
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        tg_send(chat_id, f"Опишіть *нові переваги по стрижці* (вільний текст) для id={cid}:", parse_mode="Markdown")
                        continue

                    # --- змінити телефон ---
                    if data.startswith("rephone|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        c = get_client_by_id(cid)
                        if not c:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Не знайдено")
                            continue
                        admin_state_set(chat_id, {"step": "await_new_phone", "cid": cid})
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        tg_send(chat_id, f"Введіть *телефон* для клієнта (id={cid}) або `-` щоб очистити:", parse_mode="Markdown")
                        continue

                    # --- ТАЙМЕР: меню ---
                    if data.startswith("timer|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        tg_send(chat_id, f"⏱️ Виберіть таймер для id={cid}:", reply_markup=timer_menu_markup(cid))
                        continue

                    # --- ТАЙМЕР: встановити/скинути ---
                    if data.startswith("snooze|") or data.startswith("sz|"):
                        try:
                            _, cid_s, mins_s = data.split("|", 2)
                            cid = int(cid_s); mins = int(mins_s)
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка параметрів")
                            continue
                        if mins <= 0:
                            clear_snooze(cid)
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Таймер скинуто")
                            tg_send(chat_id, f"🧹 Таймер *скинуто* (id={cid}).", parse_mode="Markdown")
                        else:
                            set_snooze_minutes(cid, mins)
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text=f"Таймер: {mins} хв")
                            tg_send(chat_id, f"✅ Таймер встановлено на *{mins} хв* (id={cid}).", parse_mode="Markdown")
                        c = get_client_by_id(cid)
                        if c: send_client_card(chat_id, c)
                        continue

                    if data.startswith("snooze_clear|"):
                        try:
                            cid = int(data.split("|", 1)[1])
                        except Exception:
                            tg("answerCallbackQuery", callback_query_id=cq["id"], text="Помилка id")
                            continue
                        clear_snooze(cid)
                        tg("answerCallbackQuery", callback_query_id=cq["id"], text="Таймер скинуто")
                        c = get_client_by_id(cid)
                        if c:
                            tg_send(chat_id, f"🧹 Таймер *скинуто* (id={cid}).", parse_mode="Markdown")
                            send_client_card(chat_id, c)
                        continue

                    if data == "noop":
                        tg("answerCallbackQuery", callback_query_id=cq["id"])
                        continue

                    continue  # кінець callback_query

                # ===== 2) Звичайні повідомлення =====
                msg = u.get("message")
                if not msg:
                    continue
                chat_id = str(msg["chat"]["id"])
                text = (msg.get("text") or "").strip()

                if ADMIN and chat_id != str(ADMIN):
                    continue

                # Команди
                if text.lower() in ("/start", "start", "меню", "menu"):
                    tg_send(chat_id, "Вітаю! Оберіть дію:", reply_markup=admin_reply_kb()); continue
                if text in ("/clients", "📋 Клієнти", "клієнти"):
                    send_clients_page(chat_id, page=0); continue
                if text in ("/export", "експорт", "выгрузка", "📤 Вигрузка бази"):
                    path = export_clients_to_txt()
                    _send_document(chat_id, path, caption="Експорт клієнтів")
                    tg_send(chat_id, f"Файл збережено: {path}")
                    continue
                # ручний ресет unknown-кд/пакетів
                if text.lower() in ("/reset_unknown", "reset unknown"):
                    reset_unknown_cooldowns()
                    tg_send(chat_id, "⟲ Unknown-кулдауни та пакети очищено.")
                    continue

                # Стан діалогу
                st = admin_state_get(chat_id)
                if not st:
                    continue

                if st.get("step") == "await_name":
                    st["name"] = text
                    st["step"] = "await_prefs"
                    admin_state_set(chat_id, st)
                    tg_send(chat_id, "Введіть *переваги по стрижці* (вільний текст):", parse_mode="Markdown")
                    continue

                if st.get("step") == "await_prefs":
                    st["prefs"] = text
                    st["step"] = "await_phone"
                    admin_state_set(chat_id, st)
                    tg_send(chat_id, "Введіть *телефон* (або `-`, щоб пропустити):", parse_mode="Markdown")
                    continue

                if st.get("step") == "await_phone":
                    phone = normalize_phone(text)
                    token = st.get("token") or ""
                    src = (st.get("src") or "").strip()

                    # якщо з якоїсь причини src не збережено — спробувати підтягнути зараз
                    if not src or not os.path.exists(src):
                        p = _pending_exists(token)
                        if p:
                            src = p["photo_path"]

                    if not src or not os.path.exists(src):
                        tg_send(chat_id, "⛔ Фото для цього токена не знайдено (прострочено).")
                        admin_state_clear(chat_id); continue

                    enc = encode_face_from_file(src)
                    if enc is None:
                        tg_send(chat_id, "⛔ Не вдалось зчитати обличчя з фото.")
                        admin_state_clear(chat_id); continue

                    os.makedirs("client_photos", exist_ok=True)
                    safe = slugify(st.get("name") or "client")
                    dst = os.path.join("client_photos", f"{int(time.time())}_{safe}_{(token or 'x')}.jpg")
                    try:
                        shutil.move(src, dst)
                    except Exception:
                        shutil.copyfile(src, dst)
                        try: os.remove(src)
                        except Exception: pass

                    prefs = {"notes": st.get("prefs", "")}
                    # збереження з телефоном (сумісність)
                    try:
                        client_id = add_client(st["name"], prefs, dst, enc.tolist(), phone=phone)
                    except TypeError:
                        client_id = add_client(st["name"], prefs, dst, enc.tolist())
                        if update_client_phone:
                            update_client_phone(client_id, phone)

                    # видаляємо pending тільки тепер
                    try:
                        if token:
                            pending_pop(token)
                    except Exception:
                        pass

                    admin_state_clear(chat_id)
                    ph_txt = f"\n📞 {phone}" if phone else ""
                    tg_send(chat_id, f"✅ Додано клієнта: *{st['name']}* (id={client_id}){ph_txt}", parse_mode="Markdown")
                    send_client_card(chat_id, {"id": client_id, "name": st["name"], "preferences": prefs, "photo_path": dst, "phone": phone})
                    continue

                if st.get("step") == "await_new_name":
                    cid = int(st.get("cid"))
                    new_name = text
                    if not new_name:
                        tg_send(chat_id, "Ім’я не може бути порожнім. Введіть знову:"); continue
                    ok = update_client_name(cid, new_name)
                    admin_state_clear(chat_id)
                    if ok:
                        tg_send(chat_id, f"✏️ Ім’я оновлено: *{new_name}*", parse_mode="Markdown")
                        c = get_client_by_id(cid)
                        if c: send_client_card(chat_id, c)
                    else:
                        tg_send(chat_id, "⛔ Не вдалось оновити ім’я (клієнта не знайдено).")
                    continue

                if st.get("step") == "await_new_prefs":
                    cid = int(st.get("cid"))
                    prefs = {"notes": text}
                    ok = update_client_prefs(cid, prefs)
                    admin_state_clear(chat_id)
                    if ok:
                        tg_send(chat_id, f"💇 Переваги оновлено.", parse_mode="Markdown")
                        c = get_client_by_id(cid)
                        if c: send_client_card(chat_id, c)
                    else:
                        tg_send(chat_id, "⛔ Не вдалось оновити переваги (клієнта не знайдено).")
                    continue

                if st.get("step") == "await_new_phone":
                    if update_client_phone is None:
                        tg_send(chat_id, "⛔ Оновлення телефону недоступне (оновіть db.py).")
                        admin_state_clear(chat_id); continue
                    cid = int(st.get("cid"))
                    phone = normalize_phone(text)
                    ok = update_client_phone(cid, phone)
                    admin_state_clear(chat_id)
                    if ok:
                        ph_txt = phone if phone else "(очищено)"
                        tg_send(chat_id, f"📞 Телефон оновлено: *{ph_txt}*", parse_mode="Markdown")
                        c = get_client_by_id(cid)
                        if c: send_client_card(chat_id, c)
                    else:
                        tg_send(chat_id, "⛔ Не вдалось оновити телефон (клієнта не знайдено).")
                    continue

        except Exception as e:
            print("loop error:", e)
            time.sleep(2)

if __name__ == "__main__":
    main()
