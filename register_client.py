import cv2
import face_recognition
import os
import uuid
from PIL import Image
from db import init_db, add_client

PHOTO_DIR = "client_photos"
os.makedirs(PHOTO_DIR, exist_ok=True)

def capture_from_camera(save_path: str):
    cam = cv2.VideoCapture(0)  # або RTSP/URL камери
    if not cam.isOpened():
        raise RuntimeError("Не вдалося відкрити камеру")
    print("Натисніть пробіл для зйомки, Esc для виходу")
    while True:
        ret, frame = cam.read()
        if not ret:
            continue
        cv2.imshow("Register - press SPACE to capture", frame)
        k = cv2.waitKey(1)
        if k%256 == 27:  # ESC
            break
        elif k%256 == 32:  # SPACE
            cv2.imwrite(save_path, frame)
            print(f"Saved {save_path}")
            break
    cam.release()
    cv2.destroyAllWindows()

def register(name: str, preferences: dict, image_path: str = None):
    init_db()
    if image_path is None:
        fname = f"{uuid.uuid4().hex}.jpg"
        image_path = os.path.join(PHOTO_DIR, fname)
        capture_from_camera(image_path)

    # load image and extract face encoding
    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    if len(face_locations) == 0:
        raise ValueError("Обличчя не знайдено на фото. Спробуйте інше фото.")
    # Якщо більше одного обличчя — беремо перше (можна додати UI вибору)
    encodings = face_recognition.face_encodings(image, known_face_locations=face_locations)
    encoding = encodings[0].tolist()

    # Optionally save a cropped face thumbnail
    top, right, bottom, left = face_locations[0]
    face_img = image[top:bottom, left:right]
    pil = Image.fromarray(face_img)
    thumb_path = os.path.join(PHOTO_DIR, f"thumb_{os.path.basename(image_path)}")
    pil.save(thumb_path)

    client_id = add_client(name=name, preferences=preferences, photo_path=thumb_path, encoding=encoding)
    print(f"Registered client id={client_id}, name={name}")
    return client_id

if __name__ == "__main__":
    # приклад використання: зареєструвати клієнта через камеру
    name = input("Ім'я клієнта: ").strip()
    prefs = {}
    haircut = input("Переваги по стрижці (короткий опис): ").strip()
    prefs['haircut'] = haircut
    try:
        cid = register(name, prefs, image_path=None)  # None -> через камеру
    except Exception as e:
        print("Помилка:", e)
