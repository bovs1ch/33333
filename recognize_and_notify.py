# recognize_and_notify.py — multi-shot unknown (up to 3 photos within 60s, >=20s interval, send if >=2)
import os, sys, uuid, time, sqlite3, hashlib, atexit, tempfile
import cv2
import face_recognition
import numpy as np
from PIL import Image
from threading import Thread, Lock
from dotenv import load_dotenv

from db import get_all_clients, pending_add, init_all, DB_PATH
from telegram_notify import send_client_card, send_unknown_batch_alert

# ==== init ====
init_all()
load_dotenv()

def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name, str(int(default)))
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")

# ---------- Single-instance lock (Windows/Unix) ----------
def _singleton_or_exit(tag="recognize_and_notify"):
    lock_path = os.path.join(tempfile.gettempdir(), f"{tag}.lock")
    f = open(lock_path, "w")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        try: f.close()
        except: pass
        print(f"[{tag}] already running → exit")
        sys.exit(0)

    def _unlock():
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_UN)
        except: pass
        try: f.close()
        except: pass
    atexit.register(_unlock)

_singleton_or_exit()
print(f"[PID {os.getpid()}] recognize_and_notify started")

# ---------- DB helpers / persistent dedupe ----------
def _db_conn():
    # авто-commit руками через execute("BEGIN ...") / "COMMIT"
    return sqlite3.connect(DB_PATH, timeout=5, isolation_level=None)

def _ensure_known_dedupe_table(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS known_sends(
        client_id INTEGER PRIMARY KEY,
        last_ts   INTEGER NOT NULL
    )""")

def can_send_known(cid: int, now_ts: float, cooldown: int) -> tuple[bool,int]:
    """
    Возвращает (ok_to_send, seconds_left). Гарантирует дедупликацию между процессами.
    """
    conn = _db_conn(); c = conn.cursor()
    try:
        c.execute("BEGIN IMMEDIATE")
        _ensure_known_dedupe_table(c)
        row = c.execute("SELECT last_ts FROM known_sends WHERE client_id=?", (cid,)).fetchone()
        nowi = int(now_ts)
        if row:
            last = int(row[0])
            delta = nowi - last
            if delta < cooldown:
                left = cooldown - delta
                c.execute("COMMIT"); conn.close()
                return False, left
        c.execute("INSERT OR REPLACE INTO known_sends(client_id,last_ts) VALUES (?,?)", (cid, nowi))
        c.execute("COMMIT")
        return True, 0
    except Exception as e:
        try: c.execute("ROLLBACK")
        except: pass
        print("known dedupe error:", e)
        return True, 0  # лучше отправить, чем молча потерять
    finally:
        try: conn.close()
        except: pass

def _ensure_dedupe_locks(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS dedupe_locks(
        k TEXT PRIMARY KEY,
        until_ts INTEGER NOT NULL
    )""")

def try_lock_once(key: str, ttl_s: int = 300) -> bool:
    """
    Пытается поставить «замок» в БД (живёт ttl_s сек). Если замок уже есть и не просрочен — False.
    Используем для финализации UNKNOWN-батча, чтобы отправка была ровно одна.
    """
    conn = _db_conn(); c = conn.cursor()
    nowi = int(time.time())
    try:
        c.execute("BEGIN IMMEDIATE")
        _ensure_dedupe_locks(c)
        row = c.execute("SELECT until_ts FROM dedupe_locks WHERE k=?", (key,)).fetchone()
        if row and nowi < int(row[0]):
            c.execute("COMMIT"); conn.close()
            return False
        c.execute("INSERT OR REPLACE INTO dedupe_locks(k,until_ts) VALUES (?,?)", (key, nowi + int(ttl_s)))
        c.execute("COMMIT")
        return True
    except Exception as e:
        try: c.execute("ROLLBACK")
        except: pass
        print("try_lock_once error:", e)
        return False
    finally:
        try: conn.close()
        except: pass

# ===== ИСТОЧНИК ВИДЕО =====
CAM_SOURCE = os.getenv("CAM_SOURCE", "0").strip().strip('"').strip("'")

SHOW_PREVIEW = _env_flag("SHOW_PREVIEW", False)
if SHOW_PREVIEW and (os.name != "nt") and not os.environ.get("DISPLAY"):
    print("[INFO] DISPLAY не найден → отключаю превью (SHOW_PREVIEW=0)")
    SHOW_PREVIEW = False

_default_ffmpeg_opts = "rtsp_transport;tcp|stimeout;10000000|max_delay;500000|buffer_size;1048576"
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    os.getenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", _default_ffmpeg_opts)
)

# ===== Тюнинги =====
THRESHOLD = 0.62
ENC_JITTERS = 0
KNOWN_COOLDOWN_SEC = 30
UNKNOWN_COOLDOWN_SEC = 15
UNKNOWN_ARM_SEC = 0.7

BATCH_MAX_PHOTOS = 3
BATCH_WINDOW_SEC = 60
BATCH_MIN_GAP_SEC = 20
MIN_BATCH_PHOTOS_TO_SEND = 2
UNKNOWN_REIDENTIFY_COOLDOWN_SEC = 3600

NEAR_UNKNOWN_MERGE_DIST = 0.65

MIN_FACE_FOR_DIRECT_ENC = 90
UPSCALE_TO = 240

DETECT_HZ = 8

# USB-камера
CAM_W, CAM_H = 1280, 720
TARGET_FPS = 25
FOURCC = "MJPG"

# ===== DNN face detector =====
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
PROTO  = os.path.join(MODEL_DIR, "deploy.prototxt")
WEIGHTS = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
DNN_MIN_CONF = 0.6

USE_DNN = os.path.exists(PROTO) and os.path.exists(WEIGHTS)
NET = None
if USE_DNN:
    NET = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
    NET.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    NET.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# ===== камера в отдельном потоке =====
def _is_network_url(src: str) -> bool:
    s = src.lower()
    return s.startswith("rtsp://") or s.startswith("http://") or s.startswith("https://")

class CameraReader:
    def __init__(self, source=None):
        src_env = source if source is not None else CAM_SOURCE
        if isinstance(src_env, str) and src_env.isdigit():
            self.src = int(src_env)
        else:
            self.src = src_env

        self.is_net = isinstance(self.src, str) and _is_network_url(self.src)
        self.frame = None
        self.lock = Lock()
        self.stop = False
        self.cap = None
        self.fail_count = 0
        self._open()

        self.t = Thread(target=self._loop, daemon=True)
        self.t.start()

    def _open(self):
        if self.cap is not None:
            try: self.cap.release()
            except: pass
        self.cap = None
        self.fail_count = 0

        if self.is_net:
            print(f"[CAM] Открываю сетевой поток через FFmpeg: {self.src}")
            self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            try: self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception: pass
        else:
            print(f"[CAM] Открываю локальный источник: {self.src}")
            self.cap = cv2.VideoCapture(self.src, cv2.CAP_ANY)
            if isinstance(self.src, int):
                try:
                    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*FOURCC))
                except Exception:
                    pass
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
                self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        if not self.cap or not self.cap.isOpened():
            print("[CAM] Не удалось открыть источник. Повтор через 1с...")
            time.sleep(1)

    def _loop(self):
        idle = 0.02
        while not self.stop:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.5)
                self._open()
                continue

            ok, f = self.cap.read()
            if not ok or f is None:
                self.fail_count += 1
                if self.fail_count in (1, 10, 20):
                    print(f"[CAM] read() сбой x{self.fail_count}")
                if self.fail_count >= 20:
                    print("[CAM] слишком много ошибок чтения → переподключаюсь")
                    self._open()
                time.sleep(idle)
                continue

            self.fail_count = 0
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.stop = True
        try: self.t.join(timeout=1.0)
        except: pass
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

# ===== утилиты =====
def to_rgb_u8(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype != np.uint8: rgb = rgb.astype(np.uint8)
    if not rgb.flags["C_CONTIGUOUS"]: rgb = np.ascontiguousarray(rgb)
    return rgb

def crop_with_margin(rgb_img, box, margin=0.35):
    (top, right, bottom, left) = box
    h, w = rgb_img.shape[:2]
    fh, fw = bottom-top, right-left
    pad = int(margin * max(fh, fw))
    y1 = max(0, top-pad); y2 = min(h, bottom+pad)
    x1 = max(0, left-pad); x2 = min(w, right+pad)
    crop = np.ascontiguousarray(rgb_img[y1:y2, x1:x2])
    if crop.size:
        ms = min(crop.shape[:2])
        if ms < UPSCALE_TO:
            sf = UPSCALE_TO / max(1, ms)
            crop = cv2.resize(crop, (int(crop.shape[1]*sf), int(crop.shape[0]*sf)),
                              interpolation=cv2.INTER_CUBIC)
            crop = np.ascontiguousarray(crop)
    return crop

def _slot_id(box, img_w, img_h, q=40):
    (t, r, b, l) = box
    cx = (l + r) // 2
    cy = (t + b) // 2
    return f"{int(cx // q)}_{int(cy // q)}"

def load_known():
    encs, meta = [], []
    for c in get_all_clients():
        enc = c.get("encoding")
        if not enc: continue
        if isinstance(enc[0], (list, tuple, np.ndarray)):
            for v in enc:
                encs.append(np.asarray(v, dtype=np.float32)); meta.append(c)
        else:
            encs.append(np.asarray(enc, dtype=np.float32)); meta.append(c)
    print(f"[DEBUG] clients: {len({m['id'] for m in meta})}, embeddings: {len(meta)}")
    return encs, meta

# ===== snooze: клиентские =====
def _ensure_snooze_table():
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS client_snoozes(
        client_id INTEGER PRIMARY KEY,
        until_ts  INTEGER NOT NULL
    )""")
    conn.commit(); conn.close()

def load_snoozes():
    _ensure_snooze_table()
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    rows = c.execute("SELECT client_id, until_ts FROM client_snoozes").fetchall()
    conn.close()
    return {int(cid): int(until) for (cid, until) in rows}

# ===== unknown: персист-кулдауны + батчи =====
def _ensure_unknown_tables():
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS unknown_snoozes(
        sig TEXT PRIMARY KEY,
        until_ts INTEGER NOT NULL
    )""")
    conn.commit(); conn.close()

def load_unknown_snoozes():
    _ensure_unknown_tables()
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    rows = c.execute("SELECT sig, until_ts FROM unknown_snoozes").fetchall()
    conn.close()
    return {sig: int(until) for (sig, until) in rows}

def set_unknown_snooze(sig: str, seconds: int):
    _ensure_unknown_tables()
    until = int(time.time()) + int(seconds)
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO unknown_snoozes(sig, until_ts) VALUES (?,?)", (sig, until))
    conn.commit(); conn.close()
    return until

def unknown_signature(enc: np.ndarray) -> str:
    q = np.rint(enc.astype(np.float32) * 3).astype(np.int16).tobytes()
    return hashlib.sha1(q).hexdigest()[:20]

# ===== DNN/HOG face locs =====
def detect_faces(rgb):
    if USE_DNN and NET is not None:
        (h, w) = rgb.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(rgb, (300, 300)),
                                     1.0, (300, 300),
                                     (104.0, 177.0, 123.0), swapRB=True, crop=False)
        NET.setInput(blob)
        det = NET.forward()
        boxes = []
        for i in range(det.shape[2]):
            conf = float(det[0, 0, i, 2])
            if conf >= DNN_MIN_CONF:
                box = det[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype(int)
                t, r, b, l = max(0, y1), min(w-1, x2), min(h-1, y2), max(0, x1)
                if b > t and r > l:
                    boxes.append((t, r, b, l))
        return boxes
    else:
        small = cv2.resize(rgb, (0,0), fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
        locs = face_recognition.face_locations(small, number_of_times_to_upsample=1, model="hog")
        inv = 2
        return [(t*inv, r*inv, b*inv, l*inv) for (t,r,b,l) in locs]

# ===== Основной цикл =====
def recognize_loop():
    known_enc, meta = load_known()
    if not known_enc:
        print("⚠️ База порожня — працюю у режимі 'нові обличчя'.")

    last_db_mtime = os.path.getmtime(DB_PATH) if os.path.exists(DB_PATH) else 0
    next_db_check = 0.0
    snoozes = load_snoozes()
    unknown_snoozes = load_unknown_snoozes()

    cam = CameraReader(CAM_SOURCE)

    last_boxes, last_labels = [], []
    last_unknown_ts = 0.0
    last_known_sent = {}        # быстрый RAM-кеш
    unknown_tracks = {}         # slot_id -> {"first": ts, "last": ts}

    recent_unknown_cache = {}   # sig -> {"enc": np.ndarray, "until": ts}
    batches = {}                # sig -> {"start": ts, "last_shot": ts, "paths": [...], "sent": bool}

    next_detect_ts = 0.0
    print("Починаємо цикл розпізнавання...")
    try:
        while True:
            bgr = cam.read()
            if bgr is None:
                continue

            now = time.time()
            show = bgr.copy()

            # reload при изменении БД
            if now >= next_db_check:
                next_db_check = now + 2.0
                try: m = os.path.getmtime(DB_PATH)
                except FileNotFoundError: m = 0
                if m != last_db_mtime:
                    known_enc, meta = load_known()
                    snoozes = load_snoozes()
                    unknown_snoozes = load_unknown_snoozes()
                    recent_unknown_cache = {s:v for s,v in recent_unknown_cache.items() if v.get("until",0) > now}
                    last_db_mtime = m
                    print(f"[DEBUG] DB changed → reload enc/snoozes: known={len(known_enc)}, unk={len(unknown_snoozes)}")

            # быстрый превью-оверлей
            for (t, r, b, l), lab in zip(last_boxes, last_labels):
                color = (0,255,0) if not lab.startswith("unknown") else (0,200,255)
                cv2.rectangle(show, (l, t), (r, b), color, 2)
                cv2.putText(show, lab, (l, max(0, t-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if SHOW_PREVIEW:
                cv2.imshow("Preview (Q to quit)", show)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break

            # расписание детекта
            if now < next_detect_ts:
                _finalize_due_batches(batches, unknown_snoozes, recent_unknown_cache)
                continue
            next_detect_ts = now + 1.0 / DETECT_HZ

            rgb = to_rgb_u8(bgr)
            boxes = detect_faces(rgb)

            new_labels = []
            if not boxes:
                last_boxes, last_labels = [], []
                tnow = time.time()
                to_del = [sid for sid, tr in list(unknown_tracks.items()) if (tnow - tr["last"]) > 2.5]
                for sid in to_del: unknown_tracks.pop(sid, None)
                _finalize_due_batches(batches, unknown_snoozes, recent_unknown_cache)
                continue

            # распознавание
            sent_unknown_this_frame = False
            for (top, right, bottom, left) in boxes:
                face_h = bottom - top

                # извлекаем encoding
                if face_h < MIN_FACE_FOR_DIRECT_ENC:
                    crop = crop_with_margin(rgb, (top, right, bottom, left), margin=0.40)
                    if crop.size == 0:
                        encs = []
                    else:
                        encs = face_recognition.face_encodings(
                            crop, [(0, crop.shape[1], crop.shape[0], 0)], num_jitters=ENC_JITTERS
                        )
                else:
                    encs = face_recognition.face_encodings(
                        rgb, [(top, right, bottom, left)], num_jitters=ENC_JITTERS
                    )

                # нет encoding → просто трекаем по слоту
                if not encs:
                    new_labels.append("unknown(?)")
                    slot = _slot_id((top, right, bottom, left), rgb.shape[1], rgb.shape[0], q=40)
                    tr = unknown_tracks.get(slot)
                    if tr is None: unknown_tracks[slot] = {"first": now, "last": now}
                    else: tr["last"] = now
                    continue

                enc = encs[0].astype(np.float32)

                # сравниваем с базой
                if known_enc:
                    dists = face_recognition.face_distance(known_enc, enc)
                    best_idx = int(np.argmin(dists)) if len(dists) else -1
                    best_dist = float(dists[best_idx]) if len(dists) else 999.0
                else:
                    best_dist, best_idx = 999.0, -1

                if best_dist < THRESHOLD:
                    # ===== KNOWN =====
                    client = meta[best_idx]
                    cid = client["id"]

                    until = int(snoozes.get(cid, 0))
                    if until > now:
                        left_sec = int(until - now)
                        if left_sec > 60 * 60 * 24 * 365 * 5:
                            label = f"{client['name']} ⏸ ∞"
                        elif left_sec >= 3600:
                            label = f"{client['name']} ⏸ {left_sec//3600}h"
                        elif left_sec >= 60:
                            label = f"{client['name']} ⏸ {left_sec//60}m"
                        else:
                            label = f"{client['name']} ⏸ {left_sec}s"
                        new_labels.append(label)
                        continue

                    new_labels.append(f"{client['name']} ({best_dist:.2f})")
                    try:
                        slot_kn = _slot_id((top, right, bottom, left), rgb.shape[1], rgb.shape[0], q=40)
                        unknown_tracks.pop(slot_kn, None)
                    except Exception:
                        pass

                    # Persistent anti-duplication across processes
                    ok_to_send, left = can_send_known(cid, now, KNOWN_COOLDOWN_SEC)
                    if not ok_to_send:
                        new_labels.append(f"{client['name']} ⏸ {left}s")
                    else:
                        # (дополнительно оставим RAM-кеш — он дешевле БД при непрерывном кадре)
                        last_known_sent[cid] = now
                        face_img = np.ascontiguousarray(rgb[top:bottom, left:right])
                        os.makedirs("seen_photos", exist_ok=True)
                        path = os.path.join("seen_photos", f"seen_{cid}_{int(now)}.jpg")
                        Image.fromarray(face_img).save(path)
                        try:
                            send_client_card(client["name"], client.get("preferences") or {}, path, client_id=client["id"])
                        except Exception as e:
                            print("Помилка під час відправки Telegram:", e)
                else:
                    # ===== UNKNOWN (мульти-снимок) =====
                    last_unknown_ts_ref = [last_unknown_ts]
                    sent_unknown_this_frame = handle_unknown_multishot(
                        enc_vec=enc,
                        rgb=rgb,
                        box=(top, right, bottom, left),
                        now=now,
                        new_labels=new_labels,
                        recent_unknown_cache=recent_unknown_cache,
                        unknown_snoozes=unknown_snoozes,
                        batches=batches,
                        last_unknown_ts_ref=last_unknown_ts_ref,
                        sent_unknown_this_frame=sent_unknown_this_frame
                    )
                    last_unknown_ts = last_unknown_ts_ref[0]

            # обновим оверлеи
            last_boxes, last_labels = boxes, new_labels

            # чистка старых unknown-треков
            tnow = time.time()
            to_del = [sid for sid, tr in list(unknown_tracks.items()) if (tnow - tr["last"]) > 2.5]
            for sid in to_del:
                unknown_tracks.pop(sid, None)

            # финализируем просроченные батчи (по таймеру окна)
            _finalize_due_batches(batches, unknown_snoozes, recent_unknown_cache)

    finally:
        cam.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

# ===== helpers для unknown-мульти-снимка =====
def handle_unknown_multishot(enc_vec, rgb, box, now, new_labels,
                             recent_unknown_cache, unknown_snoozes, batches,
                             last_unknown_ts_ref, sent_unknown_this_frame):
    if sent_unknown_this_frame:
        new_labels.append("unknown (frame-limit)")
        return sent_unknown_this_frame

    # 1) ищем очень похожего в RAM-кэше
    best_sig, best_dist = None, 999.0
    for s, item in list(recent_unknown_cache.items()):
        if item.get("until", 0) <= now:
            recent_unknown_cache.pop(s, None); continue
        enc_cached = item.get("enc")
        if enc_cached is None:
            continue
        d = float(np.linalg.norm(enc_cached - enc_vec))
        if d < best_dist:
            best_dist, best_sig = d, s

    sig = best_sig if (best_sig is not None and best_dist < NEAR_UNKNOWN_MERGE_DIST) else unknown_signature(enc_vec)

    # 2) глобальная 1h-заглушка
    until = int(unknown_snoozes.get(sig, 0))
    if until > now:
        left_m = max(1, int((until - now) // 60))
        new_labels.append(f"unknown ⏸ {left_m}m")
        return sent_unknown_this_frame

    # 3) батч
    st = batches.get(sig)
    if st is None:
        st = {"start": now, "last_shot": 0.0, "paths": [], "sent": False}
        batches[sig] = st
        recent_unknown_cache[sig] = {"enc": enc_vec.copy(), "until": now + BATCH_WINDOW_SEC + 5}

    if len(st["paths"]) < BATCH_MAX_PHOTOS:
        add_now = False
        if len(st["paths"]) == 0:
            if now - st["start"] >= UNKNOWN_ARM_SEC:
                add_now = True
        else:
            if now - st["last_shot"] >= BATCH_MIN_GAP_SEC:
                add_now = True

        if add_now:
            crop_img = crop_with_margin(rgb, box, margin=0.4)
            if crop_img.size == 0:
                (t, r, b, l) = box
                crop_img = np.ascontiguousarray(rgb[t:b, l:r])
            os.makedirs("pending_photos", exist_ok=True)
            path = os.path.join("pending_photos", f"pending_{sig}_{int(now)}.jpg")
            Image.fromarray(crop_img).save(path)
            st["paths"].append(path)
            st["last_shot"] = now

    shown = min(len(st["paths"]), BATCH_MAX_PHOTOS)
    need = f"{shown}/{BATCH_MAX_PHOTOS}"
    if shown < MIN_BATCH_PHOTOS_TO_SEND:
        need += " (≥2 req)"
    new_labels.append(f"unknown batch {need}")

    # 4) достигли лимита — финализируем немедленно
    if len(st["paths"]) >= BATCH_MAX_PHOTOS:
        _finalize_batch(sig, st, unknown_snoozes, recent_unknown_cache, new_labels)
        batches.pop(sig, None)
        sent_unknown_this_frame = True
        last_unknown_ts_ref[0] = now
        return sent_unknown_this_frame

    # иначе ждём истечения окна
    if last_unknown_ts_ref[0] + UNKNOWN_COOLDOWN_SEC > now:
        return sent_unknown_this_frame
    last_unknown_ts_ref[0] = now
    return sent_unknown_this_frame

def _drop_batch(sig, st, batches, recent_unknown_cache):
    for p in st.get("paths", []):
        try: os.remove(p)
        except Exception: pass
    batches.pop(sig, None)
    if recent_unknown_cache is not None:
        recent_unknown_cache.pop(sig, None)

def _finalize_due_batches(batches, unknown_snoozes, recent_unknown_cache):
    now = time.time()
    to_finalize = []
    to_drop = []
    for sig, st in list(batches.items()):
        if st.get("sent"):
            continue
        if (now - st["start"] >= BATCH_WINDOW_SEC):
            if len(st["paths"]) >= MIN_BATCH_PHOTOS_TO_SEND:
                to_finalize.append((sig, st))
            else:
                to_drop.append((sig, st))
    for sig, st in to_finalize:
        _finalize_batch(sig, st, unknown_snoozes, recent_unknown_cache, None)
        batches.pop(sig, None)
    for sig, st in to_drop:
        _drop_batch(sig, st, batches, recent_unknown_cache)

def _finalize_batch(sig, st, unknown_snoozes, recent_unknown_cache, new_labels):
    if st.get("sent"):
        return
    paths = st["paths"][:]
    if len(paths) < MIN_BATCH_PHOTOS_TO_SEND:
        return

    # lock to avoid double-send across processes
    if not try_lock_once(f"unk_batch:{sig}", ttl_s=300):
        return

    group_prefix = (str(uuid.uuid4())[:6])

    tokens = []
    for i, p in enumerate(paths, 1):
        tok = f"{group_prefix}-{i}-{str(uuid.uuid4())[:4]}"
        pending_add(tok, p)
        tokens.append(tok)

    try:
        send_unknown_batch_alert(paths, tokens, group_prefix=group_prefix)
        st["sent"] = True

        until_new = set_unknown_snooze(sig, UNKNOWN_REIDENTIFY_COOLDOWN_SEC)
        unknown_snoozes[sig] = until_new

        if recent_unknown_cache is not None:
            enc_cached = recent_unknown_cache.get(sig, {}).get("enc")
            recent_unknown_cache[sig] = {"enc": enc_cached, "until": until_new}
        if new_labels is not None:
            new_labels.append("unknown (batch sent)")
    except Exception as e:
        print("Помилка відправки батчу unknown:", e)

if __name__ == "__main__":
    recognize_loop()
