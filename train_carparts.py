#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from ultralytics import YOLO
import os

# ----------------------------------------------------------------------
# 1. Путь к корневой папке датасета (он уже скачан)
# ----------------------------------------------------------------------
dataset_root = "/home/playershut/projects/university/rmidics/datasets/carparts-seg"

# ----------------------------------------------------------------------
# 2. Создаём правильный YAML-файл для Ultralytics
# ----------------------------------------------------------------------
yaml_content = f"""
# Ultralytics carparts-seg dataset
path: {dataset_root}   # абсолютный путь к корню датасета
train: images/train    # относительный путь от path
val: images/val
test: images/test

# Список классов (23)
names:
  0: back_bumper
  1: back_door
  2: back_glass
  3: back_left_door
  4: back_left_light
  5: back_light
  6: back_right_door
  7: back_right_light
  8: front_bumper
  9: front_door
  10: front_glass
  11: front_left_door
  12: front_left_light
  13: front_light
  14: front_right_door
  15: front_right_light
  16: hood
  17: left_mirror
  18: object
  19: right_mirror
  20: tailgate
  21: trunk
  22: wheel
"""

# Сохраняем YAML рядом со скриптом или в папку датасета
yaml_path = os.path.join(dataset_root, "carparts-seg-correct.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)
print(f"✅ YAML файл создан: {yaml_path}")

# ----------------------------------------------------------------------
# 3. Проверка наличия папок (чтобы убедиться, что структура правильная)
# ----------------------------------------------------------------------
train_images = os.path.join(dataset_root, "images", "train")
valid_images = os.path.join(dataset_root, "images", "val")
if not os.path.exists(train_images):
    print(f"❌ Ошибка: папка {train_images} не найдена!")
    exit(1)
if not os.path.exists(valid_images):
    print(f"❌ Ошибка: папка {valid_images} не найдена!")
    exit(1)
print("✅ Структура датасета корректна.")

# ----------------------------------------------------------------------
# 4. Загрузка предобученной модели YOLOv8-seg (скачается автоматически)
# ----------------------------------------------------------------------
print("🚀 Загрузка предобученной модели...")
model = YOLO('yolov8n-seg.pt')   # легкая модель; можно заменить на 'yolov8m-seg.pt'

# ----------------------------------------------------------------------
# 5. Запуск обучения на CPU
# ----------------------------------------------------------------------
print("🏋️ Начинаем обучение (CPU, ~20 эпох, это может занять несколько часов)...")
results = model.train(
    data=yaml_path,          # путь к нашему YAML
    epochs=20,               # достаточно для базовой точности
    imgsz=320,               # уменьшаем для ускорения на CPU
    batch=4,                 # маленький батч для CPU
    device='cpu',            # явно указываем CPU
    workers=2,               # потоки для загрузки данных
    name='carparts_seg_final',  # имя папки с результатами
    exist_ok=True,           # перезаписывать, если есть
    verbose=True
)

print("✅ Обучение завершено!")
print(f"📁 Модель сохранена в: {results.save_dir}/weights/best.pt")