import os
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf

# -----------------------------
# 1. Пути к папкам
# -----------------------------
CAT_DIR = r"C:\Users\user\Desktop\cat"   # <-- замените на свои
DOG_DIR = r"C:\Users\user\Desktop\dog"

IMG_SIZE = 224   # EfficientNetB0 требует 224×224
BATCH = 32

# -----------------------------
# 2. Модель-экстрактор EfficientNetB0
# -----------------------------
base_model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    pooling="avg",      # усредняем по пространству => вектор ~1280
)

def extract_features(image_path):
    """Возвращает вектор признаков EfficientNetB0 для одного изображения."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    arr = tf.keras.preprocessing.image.img_to_array(img)
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    feat = base_model.predict(arr, verbose=0)
    return feat.flatten()

def build_dataset(cat_dir, dog_dir, max_imgs=None):
    X, y = [], []
    cats = [os.path.join(cat_dir, f) for f in os.listdir(cat_dir)
            if f.lower().endswith(('jpg','jpeg','png'))]
    dogs = [os.path.join(dog_dir, f) for f in os.listdir(dog_dir)
            if f.lower().endswith(('jpg','jpeg','png'))]

    if max_imgs:
        cats, dogs = cats[:max_imgs], dogs[:max_imgs]

    print("Извлечение признаков (кошки)...")
    for p in tqdm(cats):
        v = extract_features(p)
        if v is not None:
            X.append(v)
            y.append(0)

    print("Извлечение признаков (собаки)...")
    for p in tqdm(dogs):
        v = extract_features(p)
        if v is not None:
            X.append(v)
            y.append(1)

    return np.array(X), np.array(y)

# -----------------------------
# 3. Создание датасета
# -----------------------------
print("Создание датасета...")
X, y = build_dataset(CAT_DIR, DOG_DIR, max_imgs=None)  # None = все

if len(X) == 0:
    raise RuntimeError("Датасет пуст — проверьте пути/формат файлов")

print(f"Готово: {X.shape[0]} изображений, размер признака: {X.shape[1]}")

# -----------------------------
# 4. Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# 5. Random Forest с подбором гиперпараметров
# -----------------------------
param_grid = {
    "n_estimators": [200, 300, 400],
    "max_depth": [None, 20, 30],
    "min_samples_split": [2, 4],
    "min_samples_leaf": [1, 2]
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
grid = GridSearchCV(rf, param_grid, cv=3, scoring="accuracy", n_jobs=-1, verbose=2)
grid.fit(X_train, y_train)

print("\nЛучшие параметры:", grid.best_params_)
best_model = grid.best_estimator_

# -----------------------------
# 6. Оценка
# -----------------------------
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Финальная точность: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Cat","Dog"]))
# 66% accuracy