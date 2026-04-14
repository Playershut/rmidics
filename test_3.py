import cv2
import os
import time
from ultralytics import YOLO
from inference_sdk import InferenceHTTPClient

# ---------- 1. Настройка Roboflow ----------
API_KEY = "JUlVkTnBR7De2j6FZLMG"
PROJECT_NAME = "car-orientation-classification1-66tkb"
MODEL_VERSION = 1

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
)

# ---------- 2. Классификация через Roboflow (изображение в памяти) ----------
def classify_front_rear_from_array(image_np):
    """Отправляет numpy-изображение в Roboflow, возвращает True (front)/False (rear)/None."""
    _, img_encoded = cv2.imencode('.jpg', image_np)
    try:
        result = client.infer(img_encoded.tobytes(), model_id=f"{PROJECT_NAME}/{MODEL_VERSION}")
        predictions = result.get("predictions", [])
        if not predictions:
            return None
        best = max(predictions, key=lambda x: x.get("confidence", 0))
        class_name = best.get("class", "").lower()
        confidence = best.get("confidence", 0)
        if "front" in class_name:
            print(f"  Roboflow: {class_name} ({confidence:.2f}) → FRONT")
            return True
        elif "rear" in class_name or "back" in class_name:
            print(f"  Roboflow: {class_name} ({confidence:.2f}) → REAR")
            return False
        else:
            print(f"  Roboflow: {class_name} ({confidence:.2f}) → UNKNOWN")
            return None
    except Exception as e:
        print(f"  API error: {e}")
        return None

# ---------- 3. Простой трекер по положению (центр + размер) ----------
def get_car_id(box):
    """Уникальный ID на основе центра и размера bounding box."""
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    # Группируем близкие машины по позиции (допуск 30 пикселей)
    return (round(cx / 30), round(cy / 30), round(w / 20), round(h / 20))

# ---------- 4. Real‑Time обработка видео ----------
def realtime_classification(source=0,         # 0 – веб-камера, или путь к видео
                            min_size_draw=20,
                            cache_seconds=1.0):   # не вызывать API чаще 1 секунды на машину
    # Загружаем YOLO один раз
    yolo_model = YOLO('yolov8s.pt')

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("❌ Не удалось открыть источник видео")
        return

    # Кэш: {car_id: (timestamp, is_front)}
    cache = {}

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Видео закончилось или ошибка захвата")
            break

        frame_count += 1

        # Детекция автомобилей
        results = yolo_model(frame, verbose=False)
        car_boxes = []
        for result in results:
            for box in result.boxes:
                if int(box.cls) in [2, 5, 7]:   # car, bus, truck
                    car_boxes.append(box)

        # Обрабатываем каждый автомобиль
        for box in car_boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            if w < min_size_draw or h < min_size_draw:
                continue

            car_id = get_car_id(box)
            now = time.time()
            is_front = None

            # Проверяем кэш
            if car_id in cache:
                last_time, last_result = cache[car_id]
                if now - last_time < cache_seconds:
                    is_front = last_result
                else:
                    # Кэш устарел – удаляем, чтобы запросить заново
                    del cache[car_id]

            # Если нет в кэше или устарел – вызываем API
            if is_front is None:
                crop = frame[y1:y2, x1:x2]
                if crop.size != 0:
                    is_front = classify_front_rear_from_array(crop)
                    cache[car_id] = (now, is_front)

            # Выбираем цвет и метку
            if is_front is None:
                color = (255, 0, 0)   # синий – unknown
                label = "UNKNOWN"
            else:
                color = (0, 255, 0) if is_front else (0, 0, 255)
                label = "FRONT" if is_front else "REAR"

            # Рисуем рамку и текст
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Показываем FPS (необязательно)
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Real-Time Car Orientation", frame)
        if cv2.waitKey(33) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------- 5. Запуск ----------
if __name__ == "__main__":
    # Для веб-камеры: realtime_classification(0)
    # Для видеофайла: realtime_classification("video.mp4")
    realtime_classification(0, cache_seconds=0.8)  # можно увеличить для снижения нагрузки