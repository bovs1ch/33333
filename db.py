# db.py
import os
import json
import time
import sqlite3
from typing import Optional, List, Dict, Tuple

# База рядом с проектом
DB_PATH = os.path.join(os.path.dirname(__file__), "clients.db")

# ──────────────────────────────────────────────────────────────────────────────
# Вспомогательное: добавить колонку, если её нет (миграции без потери данных)
def _ensure_column(conn: sqlite3.Connection, table: str, col: str, col_def: str):
    cur = conn.cursor()
    info = cur.execute(f"PRAGMA table_info({table})").fetchall()
    cols = {r[1] for r in info}
    if col not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
        conn.commit()

# ──────────────────────────────────────────────────────────────────────────────
# ИНИЦИАЛИЗАЦИЯ ТАБЛИЦ
def init_db():
    """Основная таблица клиентов."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS clients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        preferences TEXT,          -- JSON
        photo_path TEXT,
        encoding BLOB,             -- JSON: 1 вектор (list[float]) или список векторов
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    # миграция: колонка телефона
    _ensure_column(conn, "clients", "phone", "TEXT")
    conn.close()

def init_extra():
    """Доп. таблицы: pending-заявки и состояния диалога админа."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS pendings (
        token TEXT PRIMARY KEY,
        photo_path TEXT NOT NULL,
        created_at INTEGER NOT NULL
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS admin_states (
        chat_id TEXT PRIMARY KEY,
        state_json TEXT NOT NULL
    )
    """)
    conn.commit()
    conn.close()

def init_snoozes():
    """Таймеры (заглушки) уведомлений для клиентов."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS client_snoozes (
        client_id INTEGER PRIMARY KEY,
        until_ts  INTEGER NOT NULL
    )
    """)
    conn.commit()
    conn.close()

def init_unknown():
    """
    Таблицы для unknown-логики:
      - unknown_snoozes(sig, until_ts) — 1-годинні/1-годинні (у нас 1 год) заглушки на конкретну unknown-сигнатуру
      - unknown_pending(sig, token, created_at) — «висящий» батч/запит на додавання в базу
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS unknown_snoozes(
        sig TEXT PRIMARY KEY,
        until_ts INTEGER NOT NULL
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS unknown_pending(
        sig TEXT PRIMARY KEY,
        token TEXT NOT NULL,
        created_at INTEGER NOT NULL
    )
    """)
    conn.commit()
    conn.close()

def init_all():
    """Вызвать один раз при старте приложения/бота."""
    init_db()
    init_extra()
    init_snoozes()
    init_unknown()   # ⬅️ додано

# ──────────────────────────────────────────────────────────────────────────────
# ОПЕРАЦИИ С КЛИЕНТАМИ
def add_client(
    name: str,
    preferences: Dict,
    photo_path: str,
    encoding: List[float],
    phone: Optional[str] = None
) -> int:
    """phone необязательный — старые вызовы не ломаются."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    enc_json = json.dumps(encoding, ensure_ascii=False)
    prefs_json = json.dumps(preferences, ensure_ascii=False)
    c.execute(
        "INSERT INTO clients (name, preferences, photo_path, encoding, phone) VALUES (?,?,?,?,?)",
        (name, prefs_json, photo_path, enc_json, phone)
    )
    client_id = c.lastrowid
    conn.commit()
    conn.close()
    return client_id

def get_all_clients() -> List[Dict]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, preferences, photo_path, encoding, phone FROM clients ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    results = []
    for r in rows:
        results.append({
            "id": r[0],
            "name": r[1],
            "preferences": json.loads(r[2]) if r[2] else {},
            "photo_path": r[3],
            "encoding": json.loads(r[4]) if r[4] else None,
            "phone": r[5] or ""
        })
    return results

def get_client_by_id(cid: int) -> Optional[Dict]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, preferences, photo_path, encoding, phone FROM clients WHERE id=?", (cid,))
    r = c.fetchone()
    conn.close()
    if not r:
        return None
    return {
        "id": r[0],
        "name": r[1],
        "preferences": json.loads(r[2]) if r[2] else {},
        "photo_path": r[3],
        "encoding": json.loads(r[4]) if r[4] else None,
        "phone": r[5] or ""
    }

def update_client_name(cid: int, new_name: str) -> bool:
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("UPDATE clients SET name=? WHERE id=?", (new_name, cid))
    ok = c.rowcount > 0; conn.commit(); conn.close(); return ok

def update_client_prefs(cid: int, prefs: Dict) -> bool:
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    prefs_json = json.dumps(prefs, ensure_ascii=False)
    c.execute("UPDATE clients SET preferences=? WHERE id=?", (prefs_json, cid))
    ok = c.rowcount > 0; conn.commit(); conn.close(); return ok

def update_client_phone(cid: int, phone: Optional[str]) -> bool:
    """Передайте None или пустую строку, чтобы очистить телефон."""
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("UPDATE clients SET phone=? WHERE id=?", (phone, cid))
    ok = c.rowcount > 0; conn.commit(); conn.close(); return ok

def delete_client(cid: int) -> Tuple[bool, Optional[str]]:
    """
    Удаляет клиента по id.
    Возвращает (успех, photo_path), чтобы можно было удалить файл с диска.
    Также чистит активный snooze (если был).
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    row = c.execute("SELECT photo_path FROM clients WHERE id=?", (cid,)).fetchone()
    if not row:
        conn.close()
        return False, None
    photo_path = row[0]
    c.execute("DELETE FROM clients WHERE id=?", (cid,))
    c.execute("DELETE FROM client_snoozes WHERE client_id=?", (cid,))
    conn.commit()
    conn.close()
    return True, photo_path

def add_encoding_to_client(client_id: int, new_encoding: List[float]) -> None:
    """
    Добавляет новый эмбеддинг к клиенту.
    Если в БД лежал один вектор — преобразует в список векторов.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    row = c.execute("SELECT encoding FROM clients WHERE id=?", (client_id,)).fetchone()
    if not row:
        conn.close()
        return

    # Текущие энкодинги в БД
    try:
        enc = json.loads(row[0]) if row[0] else None
    except Exception:
        enc = None

    # Нормализуем к виду "список векторов"
    if isinstance(enc, list) and len(enc) == 128 and all(isinstance(x, (int, float)) for x in enc):
        enc_list: List[List[float]] = [enc]      # был один вектор -> превращаем в список
    elif isinstance(enc, list):
        enc_list = enc                           # уже список векторов
    else:
        enc_list = []                            # не было ничего

    enc_list.append(new_encoding)

    c.execute("UPDATE clients SET encoding=? WHERE id=?", (json.dumps(enc_list, ensure_ascii=False), client_id))
    conn.commit()
    conn.close()

# ──────────────────────────────────────────────────────────────────────────────
# PENDING-ЛИЦА (НОВЫЕ)
def pending_add(token: str, photo_path: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT OR REPLACE INTO pendings(token, photo_path, created_at) VALUES (?,?,?)",
        (token, photo_path, int(time.time()))
    )
    conn.commit(); conn.close()

def pending_get(token: str) -> Optional[Dict]:
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    row = c.execute("SELECT token, photo_path, created_at FROM pendings WHERE token=?", (token,)).fetchone()
    conn.close()
    if not row: return None
    return {"token": row[0], "photo_path": row[1], "created_at": row[2]}

def pending_pop(token: str) -> Optional[Dict]:
    p = pending_get(token)
    if not p: return None
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("DELETE FROM pendings WHERE token=?", (token,))
    conn.commit(); conn.close()
    return p

def pending_pop_group(prefix: str) -> int:
    """
    Видаляє всі pending-записи, чий токен починається з '<prefix>-'.
    Повертає кількість видалених записів.
    """
    like = f"{prefix}-%"
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM pendings WHERE token LIKE ?", (like,))
    cnt = int(c.fetchone()[0] or 0)
    c.execute("DELETE FROM pendings WHERE token LIKE ?", (like,))
    conn.commit()
    conn.close()
    return cnt

# ──────────────────────────────────────────────────────────────────────────────
# СОСТОЯНИЕ ДИАЛОГА АДМИНА
def admin_state_set(chat_id: str, obj: dict):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO admin_states(chat_id, state_json) VALUES (?,?)",
              (str(chat_id), json.dumps(obj, ensure_ascii=False)))
    conn.commit(); conn.close()

def admin_state_get(chat_id: str) -> Optional[dict]:
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    row = c.execute("SELECT state_json FROM admin_states WHERE chat_id=?", (str(chat_id),)).fetchone()
    conn.close()
    if not row: return None
    try: return json.loads(row[0])
    except Exception: return None

def admin_state_clear(chat_id: str):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("DELETE FROM admin_states WHERE chat_id=?", (str(chat_id),))
    conn.commit(); conn.close()

# ──────────────────────────────────────────────────────────────────────────────
# SNOOZE / ТАЙМЕРЫ УВЕДОМЛЕНИЙ (для известных клиентов)
def snooze_set_minutes(client_id: int, minutes: int) -> int:
    """Установить таймер (заглушку) на N минут с текущего момента. Возвращает until_ts."""
    until = int(time.time()) + int(minutes) * 60
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO client_snoozes(client_id, until_ts) VALUES (?,?)",
              (client_id, until))
    conn.commit(); conn.close()
    return until

def snooze_get_until(client_id: int) -> int:
    """
    Вернёт unix-время, до которого действует заглушка.
    Если просрочена — очищает запись и возвращает 0.
    """
    now = int(time.time())
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    row = c.execute("SELECT until_ts FROM client_snoozes WHERE client_id=?", (client_id,)).fetchone()
    if not row:
        conn.close(); return 0
    until = int(row[0])
    if until <= now:
        c.execute("DELETE FROM client_snoozes WHERE client_id=?", (client_id,))
        conn.commit(); conn.close()
        return 0
    conn.close()
    return until

def snooze_clear(client_id: int):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("DELETE FROM client_snoozes WHERE client_id=?", (client_id,))
    conn.commit(); conn.close()

# Совместимость с предыдущими импортами:
set_snooze_minutes = snooze_set_minutes
clear_snooze       = snooze_clear

# ──────────────────────────────────────────────────────────────────────────────
# UNKNOWN-таблицы: утилиты
def reset_unknown_cooldowns() -> None:
    """
    Полный сброс «часовых» заглушек и подвешенных батчей для unknown.
    Используется после ручного удаления клиента, чтобы то же лицо снова собирало 1–3 фото.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # на всякий случай — убедимся, что таблицы есть
    c.execute("""CREATE TABLE IF NOT EXISTS unknown_snoozes(
        sig TEXT PRIMARY KEY,
        until_ts INTEGER NOT NULL
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS unknown_pending(
        sig TEXT PRIMARY KEY,
        token TEXT NOT NULL,
        created_at INTEGER NOT NULL
    )""")
    # чистим обе
    c.execute("DELETE FROM unknown_snoozes")
    c.execute("DELETE FROM unknown_pending")
    conn.commit()
    conn.close()

def unknown_pending_cleanup(ttl_sec: int = 600) -> int:
    """
    Чистит протухшие pending-записи unknown (старше ttl_sec). Возвращает число удалённых.
    """
    now = int(time.time())
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS unknown_pending(
        sig TEXT PRIMARY KEY,
        token TEXT NOT NULL,
        created_at INTEGER NOT NULL
    )""")
    c.execute("SELECT COUNT(*) FROM unknown_pending WHERE created_at<?", (now - ttl_sec,))
    cnt = int(c.fetchone()[0] or 0)
    c.execute("DELETE FROM unknown_pending WHERE created_at<?", (now - ttl_sec,))
    conn.commit(); conn.close()
    return cnt
