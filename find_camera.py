import cv2, time

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]

def fourcc_to_str(v):
    return "".join([chr((int(v) >> 8*i) & 0xFF) for i in range(4)])

for name, backend in BACKENDS:
    print(f"\n=== Backend: {name} ===")
    for idx in range(0, 6):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            print(f"[{name}] idx {idx}: can't open")
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[{name}] idx {idx}: no frame")
            cap.release()
            continue
        fourcc = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        print(f"[{name}] idx {idx}: frame {frame.shape}, fourcc={fourcc}")
        cv2.imshow(f"{name}:{idx}", frame)
        cv2.waitKey(800)
        cv2.destroyAllWindows()
        cap.release()

print("\nВыберите тот индекс/бэкенд, где вы себя видите (не Iriun placeholder).")
