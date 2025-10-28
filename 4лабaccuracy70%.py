import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
from skimage.util import random_noise
from skimage.feature import hog
from torchvision.datasets import CIFAR10
import os

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC # ❗ ИЗМЕНЕНИЕ: Используем более быстрый LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# Функции load_and_prepare_data и augment_and_process_images остаются без изменений
def load_and_prepare_data():
    """
    Загружает CIFAR-10 с помощью torchvision, фильтрует классы кошек и собак.
    """
    print("Загрузка датасета CIFAR-10 с помощью torchvision...")
    root_dir = './cifar10_data'
    train_dataset = CIFAR10(root=root_dir, train=True, download=True)
    test_dataset = CIFAR10(root=root_dir, train=False, download=True)
    X = np.vstack([train_dataset.data, test_dataset.data])
    y = np.array(train_dataset.targets + test_dataset.targets)
    cat_dog_mask = np.where((y == 3) | (y == 5))[0]
    X = X[cat_dog_mask]
    y = y[cat_dog_mask]
    print(f"Датасет подготовлен. Всего изображений кошек и собак: {len(X)}")
    return X, y

def augment_and_process_images(images, labels, target_size=(64, 64)):
    """
    Изменяет размер, нормализует и аугментирует изображения.
    """
    processed_images = []
    processed_labels = []
    for img, label in tqdm(zip(images, labels), total=len(images), desc="Аугментация и обработка"):
        img_resized = cv2.resize(img, target_size)
        img_normalized = img_resized / 255.0
        processed_images.append(img_normalized)
        processed_labels.append(label)
        img_flipped = np.fliplr(img_normalized)
        processed_images.append(img_flipped)
        processed_labels.append(label)
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((target_size[0] // 2, target_size[1] // 2), angle, 1)
        img_rotated = cv2.warpAffine(img_normalized, M, target_size)
        processed_images.append(img_rotated)
        processed_labels.append(label)
        img_noisy = random_noise(img_normalized, mode='gaussian', var=0.01)
        processed_images.append(img_noisy)
        processed_labels.append(label)
    print(f"Аугментация завершена. Новый размер датасета: {len(processed_images)}")
    return np.array(processed_images), np.array(processed_labels)

# ===================================================================
# ❗ ИЗМЕНЕНИЕ: Оптимизированная функция извлечения признаков
# ===================================================================
def extract_features_optimized(images):
    """
    Извлекает HOG и цветовые гистограммы.
    """
    feature_list = []
    for img in tqdm(images, desc="Извлечение признаков (HOG + Color)"):
        # HOG требует одноканальное изображение
        gray_img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        hog_features = hog(gray_img, pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), feature_vector=True)

        # Цветовая гистограмма для каждого канала
        hist_features = []
        for i in range(img.shape[2]): # Проходим по каналам R, G, B
            hist = cv2.calcHist([ (img[:,:,i] * 255).astype(np.uint8) ], [0], None, [32], [0,256])
            cv2.normalize(hist, hist) # Нормализуем
            hist_features.extend(hist.flatten())

        # Объединяем все признаки
        features = np.hstack([hog_features, hist_features])
        feature_list.append(features)

    return np.array(feature_list)


# ===================================================================
# Основной скрипт
# ===================================================================

X_initial, y_initial = load_and_prepare_data()
X_augmented, y_augmented = augment_and_process_images(X_initial, y_initial)

# ❗ ИЗМЕНЕНИЕ: Вызываем новую функцию
X_features = extract_features_optimized(X_augmented)

print(f"\nРазмер нового вектора признаков: {X_features.shape[1]}") # Увидите, насколько он меньше

# ❗ ДОПОЛНЕНИЕ: Масштабирование признаков - очень важно для SVM и KNN
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

print("\nРазделение данных на обучающую (70%) и тестовую (30%) выборки...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_augmented, test_size=0.3, random_state=42, stratify=y_augmented
)
print("Данные разделены.")

classifiers = {
    "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1), # Можно увеличить кол-во соседей
    "Decision Tree": DecisionTreeClassifier(max_depth=15, random_state=42), # Ограничим глубину
    # ❗ ИЗМЕНЕНИЕ: LinearSVC намного быстрее для линейного случая
    "SVM (Linear)": LinearSVC(random_state=42, C=0.1, max_iter=1000)
}

results = {}
for name, clf in classifiers.items():
    print(f"\n--- Обучение модели: {name} ---")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=5)
    recall = recall_score(y_test, y_pred, pos_label=5)
    f1 = f1_score(y_test, y_pred, pos_label=5)

    results[name] = [accuracy, precision, recall, f1]
    print(f"Модель {name} обучена. Accuracy: {accuracy:.4f}")

results_df = pd.DataFrame.from_dict(
    results, orient='index', columns=['Accuracy', 'Precision', 'Recall', 'F1-score']
)
print("\n\n--- Сводная таблица результатов ---")
print(results_df)