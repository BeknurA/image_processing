import numpy as np
import cv2
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier  # Искусственная нейронная сеть (ANN)
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.datasets import cifar10  # Используем загрузчик данных Keras
from io import BytesIO
from PIL import Image

# ===================================================================
# Шаг 1: Загрузка, фильтрация и подготовка данных
# ===================================================================

print("Загрузка и подготовка данных CIFAR-10...")

# Загружаем датасет
(train_images, train_labels), (test_images, test_labels) = cifar10.load_data()

# CIFAR-10: 1 = автомобиль (automobile), 9 = грузовик (truck)
CLASS_NAMES = ['Автомобиль', 'Грузовик']
TARGET_CLASSES = [1, 9]


# Фильтруем данные, оставляя только нужные классы
def filter_and_process_data(images, labels):
    mask = np.where((labels == TARGET_CLASSES[0]) | (labels == TARGET_CLASSES[1]))[0]
    images = images[mask]
    labels = labels[mask]

    # Нормализация: 0-255 -> 0-1
    images = images.astype('float32') / 255.0

    # ❗ КЛЮЧЕВОЙ ШАГ: РАСПРЯМЛЕНИЕ ДАННЫХ (Flatten)
    # MLPClassifier принимает 1D вектор: 32x32x3 = 3072 признака
    images_flat = images.reshape(images.shape[0], -1)

    # Перекодируем метки: 1 -> 0, 9 -> 1
    labels_encoded = np.where(labels == TARGET_CLASSES[0], 0, 1).flatten()
    return images_flat, labels_encoded


X_train_flat, y_train_encoded = filter_and_process_data(train_images, train_labels)
X_test_flat, y_test_encoded = filter_and_process_data(test_images, test_labels)

print(f"Данные готовы. Размерность обучающей выборки: {X_train_flat.shape}")
print("=" * 50)

# ===================================================================
# Шаг 2: Создание и обучение ANN (MLPClassifier)
# ===================================================================

print("Создание и обучение ANN (MLPClassifier)...")

# Создаем ANN с двумя скрытыми слоями: 50 нейронов и 25 нейронов
# max_iter увеличено для лучшей сходимости
mlp = MLPClassifier(hidden_layer_sizes=(50, 25),
                    max_iter=300,
                    alpha=1e-4,  # L2 регуляризация для предотвращения переобучения
                    solver='adam',
                    random_state=42,
                    verbose=True)

# Обучаем модель
mlp.fit(X_train_flat, y_train_encoded)

print("Обучение завершено.")
print("=" * 50)

# ===================================================================
# Шаг 3: Оценка результатов
# ===================================================================

y_pred = mlp.predict(X_test_flat)

# 1. Общая точность (Accuracy)
accuracy = accuracy_score(y_test_encoded, y_pred)
print(f"Accuracy: {accuracy:.4f}\n")

# 2. Матрица ошибок (Confusion Matrix)
conf_matrix = confusion_matrix(y_test_encoded, y_pred)
print("Матрица ошибок (Confusion Matrix):\n")
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Матрица ошибок ANN')
plt.ylabel('Истинный класс')
plt.xlabel('Предсказанный класс')
plt.show()

# 3. Отчет по классификации (Precision, Recall, F1-score)
print("\nОтчет по классификации:\n")
print(classification_report(y_test_encoded, y_pred, target_names=CLASS_NAMES))
print("=" * 50)


# ===================================================================
# Шаг 4: Тестирование на внешнем изображении
# ===================================================================

def preprocess_external_image(image_data):
    """ Преобразует внешнее изображение для подачи в MLPClassifier. """
    # 1. Изменение размера до 32x32
    img_resized = cv2.resize(image_data, (32, 32))
    # 2. Нормализация и распрямление
    img_normalized = img_resized.astype('float32') / 255.0
    img_flat = img_normalized.flatten()
    # 3. Добавляем измерение батча
    img_batch = np.expand_dims(img_flat, axis=0)
    return img_batch


def test_single_image_ann(image_path_or_url):
    """ Загружает, обрабатывает и классифицирует одно изображение. """
    try:
        # Загрузка изображения (поддерживает URL и локальный путь с кириллицей)
        if image_path_or_url.startswith('http'):
            response = requests.get(image_path_or_url)
            img = Image.open(BytesIO(response.content)).convert('RGB')
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        else:
            img_array = np.fromfile(image_path_or_url, dtype=np.uint8)
            img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img_cv is None:
            raise FileNotFoundError(f"Не удалось прочитать файл по пути: {image_path_or_url}")

        # Отображение изображения
        plt.imshow(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
        plt.title("Тестируемое изображение")
        plt.axis('off')
        plt.show()

        # Предварительная обработка
        X_test_single = preprocess_external_image(img_cv)

        # Предсказание вероятностей
        prediction_proba = mlp.predict_proba(X_test_single)[0]
        confidence = np.max(prediction_proba) * 100
        predicted_class_index = np.argmax(prediction_proba)
        predicted_class_name = CLASS_NAMES[predicted_class_index]

        print(f"\nРезультат ANN:")
        print(f"Я думаю, что это '{predicted_class_name}' с уверенностью {confidence:.2f}%.")

    except Exception as e:
        print(f"Ошибка при обработке изображения: {e}")


# --- ЗАПУСК ТЕСТИРОВАНИЯ ---
#image_car = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/2022_Hyundai_Tucson_SE_FWD_in_Calypso_Red.jpg/1280px-2022_Hyundai_Tucson_SE_FWD_in_Calypso_Red.jpg"
#image_truck = "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7d/2018_Ford_F-150_XLT_Crew_Cab%2C_front_9.2.18.jpg/1280px-2018_Ford_F-150_XLT_Crew_Cab%2C_front_9.2.18.jpg"

print("\n--- Тестируем автомобиль ---")
test_single_image_ann(r"C:\Users\user\PycharmProjects\WEB-SITE\Imageprocessing\data\car.jpeg")

print("\n--- Тестируем грузовик ---")
test_single_image_ann(r"C:\Users\user\PycharmProjects\WEB-SITE\Imageprocessing\data\truck.jpeg")