import cv2
import numpy as np
import os
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ------------------------------------------------------------------
# 1. Глобальная инициализация моделей (загружаются один раз)
# ------------------------------------------------------------------
print("Загружаем модели...")
yolo_model = YOLO('yolov8s.pt')

classifier = None
def get_classifier():
    global classifier
    if classifier is None:
        classifier = load_model('front_rear_classifier.keras')
    return classifier

# ------------------------------------------------------------------
# 2. Классификация
# ------------------------------------------------------------------
def classify_front_rear(car_image):
    """True = front, False = rear"""
    model = get_classifier()
    img = cv2.resize(car_image, (224, 224))
    img = preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img, verbose=0)[0][0]
    # front = 0, rear = 1 → front если pred < 0.5
    return pred < 0.5

# ------------------------------------------------------------------
# 3. Вырезание патчей для сбора данных
# ------------------------------------------------------------------
def extract_car_patches(image_path, car_boxes, output_dir, min_size=50):
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        return 0
    base = os.path.splitext(os.path.basename(image_path))[0]
    valid = 0
    for i, box in enumerate(car_boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        if w < min_size or h < min_size:
            continue
        patch = img[y1:y2, x1:x2]
        out_path = os.path.join(output_dir, f"{base}_car_{i}_conf_{box.conf[0]:.2f}.jpg")
        cv2.imwrite(out_path, patch)
        valid += 1
    return valid

# ------------------------------------------------------------------
# 4. Основная функция (два порога: min_size_crop для вырезания, min_size_draw для отрисовки)
# ------------------------------------------------------------------
def detect_and_classify_cars(image_path, extract_patches=False, patches_dir="extracted_cars",
                             min_size_crop=50, min_size_draw=20):
    """
    min_size_crop: минимальный размер для сохранения патча (для сбора данных)
    min_size_draw:  минимальный размер для классификации и отрисовки на изображении
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Не удалось загрузить: {image_path}")
        return

    results = yolo_model(image)
    car_boxes = []
    for result in results:
        for box in result.boxes:
            if int(box.cls) in [2, 5, 7]:
                car_boxes.append(box)

    # Вырезание патчей (для сбора данных)
    if extract_patches and car_boxes:
        saved = extract_car_patches(image_path, car_boxes, patches_dir, min_size_crop)
        print(f"📁 Вырезано {saved} патчей (min_size={min_size_crop}) в {patches_dir}")

    # Классификация и отрисовка
    for box in car_boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        if w < min_size_draw or h < min_size_draw:
            continue   # слишком мелкие – пропускаем

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        is_front = classify_front_rear(crop)
        color = (0, 255, 0) if is_front else (0, 0, 255)
        label = "FRONT" if is_front else "REAR"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    out_path = f"{os.path.splitext(image_path)[0]}_result.jpg"
    cv2.imwrite(out_path, image)
    print(f"✅ Результат сохранён: {out_path}")

# ------------------------------------------------------------------
# 5. Сбор данных (без классификации)
# ------------------------------------------------------------------
def collect_training_data(images_folder, output_dir="collected_cars", min_size=50):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(images_folder):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(images_folder, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            results = yolo_model(img)
            car_boxes = []
            for result in results:
                for box in result.boxes:
                    if int(box.cls) in [2, 5, 7]:
                        car_boxes.append(box)
            if car_boxes:
                extract_car_patches(path, car_boxes, output_dir, min_size)

# ------------------------------------------------------------------
# 6. Пример запуска
# ------------------------------------------------------------------
if __name__ == "__main__":
    test_images = ["cars_in_row.jpg", "cars_traffic.jpeg", "cars_test_dasha1.jpg", "omoda_front.jpeg"]
    for img_path in test_images:
        if os.path.exists(img_path):
            # min_size_crop=30  — если хотите собирать даже мелкие патчи для обучения
            # min_size_draw=20  — отрисовывать даже очень маленькие машины
            detect_and_classify_cars(img_path, extract_patches=True, patches_dir="extracted_cars",
                                     min_size_crop=50, min_size_draw=50)