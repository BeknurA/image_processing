import os
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier # ❗ ИЗМЕНЕНИЕ: Импортируем RandomForestClassifier
from sklearn.metrics import accuracy_score
import tensorflow as tf

# Отключаем информационные сообщения TensorFlow, чтобы не мешали
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ===================================================================
# Шаг 1: Создание модели-экстрактора на основе MobileNetV2
# (Этот блок остается без изменений)
# ===================================================================

base_model = tf.keras.applications.MobileNetV2(input_shape=(128, 128, 3),
                                               include_top=False,
                                               weights='imagenet')

model_extractor = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D()
])


def extract_features_cnn(image_path):
    """
    Извлекает признаки с помощью нейронной сети MobileNetV2.
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        image_resized = cv2.resize(image, (128, 128))
        image_array = tf.keras.preprocessing.image.img_to_array(image_resized)
        image_batch = np.expand_dims(image_array, axis=0)
        image_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(image_batch)
        features = model_extractor.predict(image_preprocessed, verbose=0)
        return features.flatten()
    except Exception as e:
        return None


def create_dataset_cnn(cat_dir, dog_dir, num_images=1000):
    """
    Создает датасет, используя нейросеть для извлечения признаков.
    """
    features_list = []
    labels_list = []

    cat_images = [os.path.join(cat_dir, f) for f in os.listdir(cat_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))][:num_images]
    for img_path in tqdm(cat_images, desc="Обработка кошек (CNN)"):
        features = extract_features_cnn(img_path)
        if features is not None:
            features_list.append(features)
            labels_list.append(0)

    dog_images = [os.path.join(dog_dir, f) for f in os.listdir(dog_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))][:num_images]
    for img_path in tqdm(dog_images, desc="Обработка собак (CNN)"):
        features = extract_features_cnn(img_path)
        if features is not None:
            features_list.append(features)
            labels_list.append(1)

    return np.array(features_list), np.array(labels_list)


# ===================================================================
# Шаг 2: ОСНОВНОЙ КОД
# ===================================================================

# ❗ Укажите здесь правильные пути к вашим папкам
cat_folder = "data/cat"
dog_folder = "data/dog"

print("Начинаем создание датасета с помощью нейросети MobileNetV2...")
X, y = create_dataset_cnn(cat_folder, dog_folder, num_images=1000)

if len(X) == 0:
    print("\nОшибка: Не удалось загрузить изображения.")
else:
    print(f"\nДатасет успешно создан. Всего обработано изображений: {len(X)}")
    print(f"Количество признаков для каждого изображения: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"Размер обучающей выборки: {X_train.shape[0]}")
    print(f"Размер тестовой выборки: {X_test.shape[0]}")

    # ❗ ИЗМЕНЕНИЕ: Используем Random Forest с 50 деревьями
    print("\nОбучение модели Random Forest (50 деревьев)...")
    # n_jobs=-1 использует все доступные ядра процессора для ускорения
    classifier = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    classifier.fit(X_train, y_train)
    print("Модель обучена.")

    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n🏆 Финальная точность модели: {accuracy * 100:.2f}%")