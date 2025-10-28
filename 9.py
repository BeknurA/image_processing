# ==============================================================================
# 1. ПОДГОТОВКА СРЕДЫ И БИБЛИОТЕКИ (для PyCharm/Локально)
# ==============================================================================
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import urllib.request
import os  # Для проверки наличия файла

# В PyCharm/локально не нужно монтировать Google Drive.
# Указываем ЛОКАЛЬНЫЙ путь, куда вы должны СКАЧАТЬ обученную модель
SAVE_PATH = "my_ssd_cifar10_model_birds_planes.h5"
print(f"Путь для загрузки/сохранения модели: {SAVE_PATH} (Проверьте, что файл там!)")


# Определяем функцию создания модели, чтобы она была доступна при загрузке
def create_simplified_ssd_like_model(input_shape):
    """
    Создание глубокой CNN для Object Classification.
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model


# ==============================================================================
# 2. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==============================================================================
print("\n--- 2. Загрузка и подготовка данных ---")

# 2.1 Загрузка CIFAR-10
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Целевые классы: 0: самолет (airplane), 2: птица (bird)
TARGET_CLASSES = [0, 2]


# 2.2 Фильтрация и нормализация данных (оставлено без изменений)
def filter_cifar_data(x_data, y_data, target_classes):
    indices = np.where((y_data == target_classes[0]) | (y_data == target_classes[1]))[0]
    x_filtered = x_data[indices]
    y_filtered = y_data[indices]
    y_filtered = np.where(y_filtered == target_classes[1], 1, 0)
    return x_filtered, y_filtered


x_train_filtered, y_train_filtered = filter_cifar_data(x_train, y_train, TARGET_CLASSES)
x_test_filtered, y_test_filtered = filter_cifar_data(x_test, y_test, TARGET_CLASSES)

x_train_filtered = x_train_filtered.astype('float32') / 255.0
x_test_filtered = x_test_filtered.astype('float32') / 255.0

x_train_final, x_val_final, y_train_final, y_val_final = train_test_split(
    x_train_filtered, y_train_filtered, test_size=0.1, random_state=42
)

# ==============================================================================
# 3. СОЗДАНИЕ, ЗАГРУЗКА И ОБУЧЕНИЕ МОДЕЛИ (ОСНОВНОЕ ИЗМЕНЕНИЕ)
# ==============================================================================
print("\n--- 3. Создание, Загрузка и Обучение модели ---")
INPUT_SHAPE = (32, 32, 3)
BATCH_SIZE = 64
EPOCHS = 30
history = None  # Инициализируем history

# --- ЛОГИКА ПРОВЕРКИ И ЗАГРУЗКИ ---
if os.path.exists(SAVE_PATH):
    print(f"✅ Обнаружен сохраненный файл модели: {SAVE_PATH}")
    try:
        # Загружаем модель, если файл существует
        model = load_model(SAVE_PATH)
        print("Модель успешно загружена. Шаг обучения пропущен.")
    except Exception as e:
        # Если загрузка не удалась (например, несовместимость версий), обучаем снова
        print(f"❌ Ошибка при загрузке модели: {e}. Начинаем обучение с нуля.")
        model = create_simplified_ssd_like_model(INPUT_SHAPE)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        history = model.fit(x_train_final, y_train_final, batch_size=BATCH_SIZE,
                            epochs=EPOCHS, validation_data=(x_val_final, y_val_final), verbose=1)
        model.save(SAVE_PATH)  # Сохраняем новую модель

else:
    print(f"❌ Сохраненный файл модели не найден ({SAVE_PATH}). Запуск процесса обучения...")

    # 3.1 Создание и компиляция
    model = create_simplified_ssd_like_model(INPUT_SHAPE)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # 3.2 Обучение
    history = model.fit(x_train_final, y_train_final,
                        batch_size=BATCH_SIZE,
                        epochs=EPOCHS,
                        validation_data=(x_val_final, y_val_final),
                        verbose=1)

    # 3.3 Сохранение
    try:
        model.save(SAVE_PATH)
        print(f"✅ Модель успешно сохранена в: {SAVE_PATH}")
    except Exception as e:
        print(f"❌ Ошибка при сохранении модели: {e}")

# ==============================================================================
# 5. ОЦЕНКА И ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ==============================================================================
print("\n--- 5. Оценка и визуализация результатов ---")

# 5.1 Оценка точности
loss, accuracy = model.evaluate(x_test_filtered, y_test_filtered, verbose=0)
print(f"Тестовая точность (Accuracy): {accuracy * 100:.2f}%")
print(f"Тестовые потери (Loss): {loss:.4f}")

# 5.2 График обучения (Точность и Потери) - ИСПРАВЛЕННАЯ ЛОГИКА
if history is not None:
    plt.figure(figsize=(12, 4))

    # График точности
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Точность модели (Обучение)')
    plt.ylabel('Точность')
    plt.xlabel('Эпоха')
    plt.legend()

    # График потерь
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Потери модели (Обучение)')
    plt.ylabel('Потери')
    plt.xlabel('Эпоха')
    plt.legend()
    plt.show()
else:
    print("Графики обучения пропущены: Модель была загружена с Диска (локально).")
    print("Для построения графиков запустите обучение с нуля, удалив файл: " + SAVE_PATH)

# 5.3 Confusion Matrix
y_pred_probs = model.predict(x_test_filtered)
y_pred = (y_pred_probs > 0.5).astype(int)
cm = confusion_matrix(y_test_filtered, y_pred)
labels = ['Самолет (0)', 'Птица (1)']

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix')
plt.ylabel('Истинный класс')
plt.xlabel('Предсказанный класс')
plt.show()

# (Весь код до Раздела 6 остается прежним, включая функцию create_simplified_ssd_like_model
# и логику загрузки/обучения в Разделе 3)

# ==============================================================================
# 6. ТЕСТИРОВАНИЕ С ПОМОЩЬЮ ЛОКАЛЬНОГО ПУТИ К ФАЙЛУ
# ==============================================================================
print("\n--- 6. Тестирование с помощью ЛОКАЛЬНОГО ПУТИ К ФАЙЛУ ---")

# Используем модель, которая была загружена или обучена в Шаге 3
reloaded_model = model
CLASS_NAMES = ['Самолет (Airplane)', 'Птица (Bird)']

def test_image_from_path(file_path, model, class_names, input_shape=(32, 32)):
    """Загружает изображение по ЛОКАЛЬНОМУ ПУТИ, обрабатывает его и делает предсказание."""
    print(f"\nТестирование файла: {file_path}")
    try:
        # ЗАГРУЗКА ИЗОБРАЖЕНИЯ С ЛОКАЛЬНОГО ДИСКА
        img = cv2.imread(file_path, cv2.IMREAD_COLOR) # OpenCV читает BGR

        if img is None:
            raise ValueError("Не удалось декодировать изображение. Проверьте путь и формат файла.")

        # Предобработка: изменение размера (32x32) и нормализация
        img_resized = cv2.resize(img, input_shape)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB) # BGR -> RGB

        # Нормализация и изменение формы: (1, 32, 32, 3)
        img_normalized = img_rgb.astype('float32') / 255.0
        input_tensor = np.expand_dims(img_normalized, axis=0)

        # Предсказание
        prediction_prob = model.predict(input_tensor, verbose=0)[0][0]

        # Интерпретация результата: 0 или 1
        predicted_class_index = (prediction_prob > 0.5).astype(int)
        predicted_class = class_names[predicted_class_index]
        confidence = prediction_prob if predicted_class_index == 1 else 1 - prediction_prob

        # Визуализация (изображение после изменения размера 32x32)
        plt.imshow(img_rgb)
        plt.title(f"Предсказание: {predicted_class}\nУверенность: {confidence*100:.2f}%")
        plt.axis('off')
        plt.show()

        print(f"🎉 Результат: {predicted_class} с уверенностью {confidence*100:.2f}%")
        return predicted_class, confidence

    except Exception as e:
        print(f"❌ Ошибка при обработке файла: {e}")
        return None, None

# --- ПРИМЕРЫ ТЕСТИРОВАНИЯ С ЛОКАЛЬНЫМИ ПУТЯМИ ---
# !!! ВАЖНО: Замените эти пути на реальные пути к вашим скачанным файлам
#          (или просто на имена файлов, если они лежат в той же папке).
example_plane_path = "plane.jpg"
example_bird_path = "bird2.jpg"

print("\n--- Пробный запуск: ---")
# ПРИМЕР: Убедитесь, что файл 'самолет.jpg' существует в папке проекта
test_image_from_path(example_plane_path, reloaded_model, CLASS_NAMES)

# ПРИМЕР: Убедитесь, что файл 'птица.jpg' существует в папке проекта
test_image_from_path(example_bird_path, reloaded_model, CLASS_NAMES)