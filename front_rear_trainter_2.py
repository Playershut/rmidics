import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import numpy as np

# ------------------------------------------------------------------
# 1. Данные с сильной аугментацией (для малого датасета)
# ------------------------------------------------------------------
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_generator = datagen.flow_from_directory(
    'data/',
    target_size=(224, 224),
    batch_size=16,
    class_mode='binary',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    'data/',
    target_size=(224, 224),
    batch_size=16,
    class_mode='binary',
    subset='validation'
)

# ------------------------------------------------------------------
# 2. EfficientNetB0 как feature extractor (заморозка почти всех слоёв)
# ------------------------------------------------------------------
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Замораживаем все слои базовой модели
for layer in base_model.layers:
    layer.trainable = False

# Добавляем свой классификатор
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ------------------------------------------------------------------
# 3. Компиляция
# ------------------------------------------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ------------------------------------------------------------------
# 4. Обучение (30 эпох)
# ------------------------------------------------------------------
history = model.fit(
    train_generator,
    epochs=30,
    validation_data=val_generator,
    verbose=1
)

# ------------------------------------------------------------------
# 5. Дополнительное дообучение с размороженными верхними слоями
# ------------------------------------------------------------------
# Размораживаем верхние 20 слоёв EfficientNet
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Перекомпилируем с меньшим learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Ещё 20 эпох
history_fine = model.fit(
    train_generator,
    epochs=20,
    validation_data=val_generator,
    verbose=1
)

# ------------------------------------------------------------------
# 6. Сохранение модели
# ------------------------------------------------------------------
model.save('front_rear_classifier.keras')
print("✅ Модель обучена и сохранена как 'front_rear_classifier.keras'")