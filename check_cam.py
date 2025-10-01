import os, time, cv2
from dotenv import load_dotenv

load_dotenv()  # берем CAM_SOURCE из .env, если есть

src = os.getenv("CAM_SOURCE", "0").strip()
if src.isdigit():
    src = int(src)

# для сетевых потоков используем FFmpeg-бэкенд
cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG if isinstance(src, str) else cv2.CAP_ANY)

if not cap.isOpened():
    print("❌ Не удалось открыть источник:", src)
    raise SystemExit(1)

ok, frame = cap.read()
print("first read ok:", ok)
if ok and frame is not None:
    print("frame shape:", frame.shape)
    cv2.imwrite("cam_snapshot.jpg", frame)
    print("✅ Сохранил кадр в cam_snapshot.jpg")

# хотим увидеть картинку живьём? Поставь SHOW_PREVIEW=1 в .env
show_preview = os.getenv("SHOW_PREVIEW", "0").lower() in ("1", "true", "yes", "y", "on")
if show_preview:
    print("Нажми Q для выхода")
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            print("⚠️ read() сбой")
            time.sleep(0.02)
            continue
        cv2.imshow("Preview", f)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
