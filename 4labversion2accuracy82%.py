import numpy as np
import cv2
from tqdm import tqdm
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC  # ❗ Используем быстрый SVM
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from torchvision.datasets import CIFAR10

# Отключаем лишние сообщения TensorFlow
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# ===================================================================
# Шаг 1: Загрузка НЕБОЛЬШОГО набора данных
# ===================================================================

def load_and_prepare_data_small(num_samples_per_class=1000):
    """
    Загружает CIFAR-10 и создает сбалансированную выборку
    заданного размера.
    """
    print(f"Загрузка CIFAR-10 и создание выборки из {num_samples_per_class * 2} изображений...")
    root_dir = './cifar10_data'
    # download=True скачает датасет, если его нет
    train_dataset = CIFAR10(root=root_dir, train=True, download=True)
    test_dataset = CIFAR10(root=root_dir, train=False, download=True)

    X = np.vstack([train_dataset.data, test_dataset.data])
    y = np.array(train_dataset.targets + test_dataset.targets)

    # Находим индексы всех кошек (3) и собак (5)
    cat_indices = np.where(y == 3)[0]
    dog_indices = np.where(y == 5)[0]

    # Перемешиваем и берем нужное количество
    np.random.shuffle(cat_indices)
    np.random.shuffle(dog_indices)

    selected_cat_indices = cat_indices[:num_samples_per_class]
    selected_dog_indices = dog_indices[:num_samples_per_class]

    selected_indices = np.hstack([selected_cat_indices, selected_dog_indices])
    np.random.shuffle(selected_indices)  # Финально перемешиваем

    X_small = X[selected_indices]
    y_small = y[selected_indices]

    print(f"Датасет подготовлен. Всего изображений: {len(X_small)}")
    return X_small, y_small


# ===================================================================
# Шаг 2: Извлечение признаков с помощью TensorFlow (MobileNetV2)
# ===================================================================

# Создаем модель-экстрактор один раз, чтобы не пересоздавать в цикле
base_model = tf.keras.applications.MobileNetV2(input_shape=(64, 64, 3),
                                               include_top=False,
                                               weights='imagenet')
model_extractor = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D()
])


def create_dataset_cnn(images, labels):
    """
    Прогоняет изображения через нейросеть для получения признаков.
    """
    features_list = []
    for img in tqdm(images, desc="Извлечение признаков (TensorFlow)"):
        # Увеличиваем размер с 32x32 до 224x224
        img_resized = cv2.resize(img, (64, 64))

        # Подготовка изображения для модели (добавление batch dimension и нормализация)
        img_batch = np.expand_dims(img_resized, axis=0)
        img_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_batch)

        # Получаем вектор признаков
        features = model_extractor.predict(img_preprocessed, verbose=0)
        features_list.append(features.flatten())

    return np.array(features_list), np.array(labels)


# ===================================================================
# Основной скрипт
# ===================================================================

# Шаг 1: Загружаем небольшой, но качественный датасет
X_small, y_small = load_and_prepare_data_small(num_samples_per_class=1000)

# Шаг 2: Извлекаем мощные признаки с помощью нейросети
X_features, y_features = create_dataset_cnn(X_small, y_small)
print(f"Извлечено {X_features.shape[1]} признаков для каждого изображения.")

# Шаг 3: Разделение данных и обучение
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y_features, test_size=0.3, random_state=42, stratify=y_features
)

print("\nОбучение модели SVM (Linear)...")
classifier = LinearSVC(random_state=42, max_iter=2000, dual=True)
classifier.fit(X_train, y_train)
print("Модель обучена.")

# Шаг 4: Оценка
y_pred = classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=5)
recall = recall_score(y_test, y_pred, pos_label=5)
f1 = f1_score(y_test, y_pred, pos_label=5)

results = {"SVM (на признаках от TensorFlow)": [accuracy, precision, recall, f1]}
results_df = pd.DataFrame.from_dict(
    results, orient='index', columns=['Accuracy', 'Precision', 'Recall', 'F1-score']
)

print(f"\n\n--- 🏆 Финальный результат ---")
print(results_df)