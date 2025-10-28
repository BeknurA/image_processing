import cv2
import numpy as np
import pandas as pd
import os
import random
import time
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns


# Функции extract_features и create_dataset_from_kaggle остаются без изменений
def extract_features(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None: return None
        img_resized = cv2.resize(img, (128, 128))
        mean_bgr = np.mean(img_resized, axis=(0, 1))
        gray_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        glcm = graycomatrix(gray_img, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
        contrast = graycoprops(glcm, 'contrast')[0, 0];
        energy = graycoprops(glcm, 'energy')[0, 0];
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
        hog_features = hog(gray_img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                           transform_sqrt=True, block_norm="L2-Hys")
        return np.hstack([mean_bgr, contrast, energy, homogeneity, hog_features])
    except Exception:
        return None


# 💡 1. ИЗМЕНЕНИЕ: Увеличиваем количество изображений до 1200 на класс
def create_dataset_from_kaggle(data_dir, max_images_per_class=1200):
    features, labels = [], []
    all_files = os.listdir(data_dir);
    random.shuffle(all_files)
    cat_count, dog_count = 0, 0
    total_to_process = max_images_per_class * 2
    processed_count = 0
    for i, filename in enumerate(all_files):
        if filename.startswith('cat') and cat_count < max_images_per_class:
            label, cat_count = 0, cat_count + 1
        elif filename.startswith('dog') and dog_count < max_images_per_class:
            label, dog_count = 1, dog_count + 1
        else:
            continue

        processed_count += 1
        print(f"\rОбработка изображения {processed_count}/{total_to_process}...", end="")

        feature_vector = extract_features(os.path.join(data_dir, filename))
        if feature_vector is not None:
            features.append(feature_vector);
            labels.append(label)
        if cat_count >= max_images_per_class and dog_count >= max_images_per_class: break
    print("\nОбработка завершена.");
    return np.array(features), np.array(labels)


# --- Основной скрипт ---
DATA_DIRECTORY = r"C:\Users\user\Downloads\archive (1)\train_transformed"

if not os.path.isdir(DATA_DIRECTORY):
    print(f"❌ ОШИБКА: Папка не найдена по пути '{DATA_DIRECTORY}'")
else:
    features, labels = create_dataset_from_kaggle(DATA_DIRECTORY, max_images_per_class=1200)

    if features.shape[0] > 0:
        print(f"\nСоздан датасет из {features.shape[0]} изображений.")
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.25, random_state=42,
                                                            stratify=labels)

        print("\nМасштабирование признаков...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("Масштабирование завершено.")

        print("\n--- Подбор лучших параметров для SVM (версия 'Золотая середина') ---")

        # 💡 2. ИЗМЕНЕНИЕ: Немного расширяем сетку параметров
        param_grid = {
            'C': [0.1, 1, 10],  # Проверяем 3 значения
            'gamma': [0.1, 0.01],  # Проверяем 2 значения
            'kernel': ['rbf']
        }

        # Оставляем безопасное количество ядер
        grid_search_svm = GridSearchCV(SVC(random_state=42), param_grid, refit=True, verbose=1, n_jobs=4)

        start_time = time.time()
        grid_search_svm.fit(X_train_scaled, y_train)
        end_time = time.time()

        print(f"Подбор параметров для SVM занял: {end_time - start_time:.2f} сек.")
        print("Лучшие найденные параметры:", grid_search_svm.best_params_)

        # Блок оценки моделей, который мы исправили в прошлый раз
        results = {}
        print("\n--- Оценка модели: Optimized SVM ---")
        best_svm = grid_search_svm.best_estimator_
        y_pred_svm = best_svm.predict(X_test_scaled)
        accuracy_svm = accuracy_score(y_test, y_pred_svm)
        results["Optimized SVM"] = accuracy_svm
        print(f"Точность: {accuracy_svm:.4f}")

        models_to_train = {
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42)
        }
        for model_name, model in models_to_train.items():
            print(f"\n--- Обучение и оценка модели: {model_name} ---")
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            results[model_name] = accuracy
            print(f"Точность: {accuracy:.4f}")

        # Визуализация результатов
        results_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
        print("\n--- Сводная таблица результатов ---");
        print(results_df)
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Accuracy', y='Model', data=results_df.sort_values('Accuracy', ascending=False))
        plt.title('Сравнение точности моделей ("Золотая середина")');
        plt.xlabel('Точность');
        plt.ylabel('Модель');
        plt.xlim(0.5, 1.0)
        plt.show()