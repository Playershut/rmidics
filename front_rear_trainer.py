import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import numpy as np

# ------------------------------------------------------------------
# 1. Загрузка и подготовка данных
# ------------------------------------------------------------------
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # правильная нормализация для MobileNetV2
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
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
# 2. Построение модели на базе MobileNetV2
# ------------------------------------------------------------------
base_model = tf.keras.applications.MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Замораживаем только нижние слои (оставляем возможность дообучить верхние)
for layer in base_model.layers:
    layer.trainable = False

# Добавляем свои слои классификации
x = base_model.output
x = GlobalAveragePooling2D()(x)   # альтернатива pooling='avg' — работает стабильнее
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ------------------------------------------------------------------
# 3. Компиляция и обучение
# ------------------------------------------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Обучаем 30 эпох (можно уменьшить, если датасет большой)
history = model.fit(
    train_generator,
    epochs=30,
    validation_data=val_generator,
    verbose=1
)

# ------------------------------------------------------------------
# 4. Сохранение
# ------------------------------------------------------------------
model.save('front_rear_classifier.keras')
print("✅ Модель обучена и сохранена как 'front_rear_classifier.keras'")