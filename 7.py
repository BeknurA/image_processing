import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import cv2
import requests
from PIL import Image
from io import BytesIO

## ===================================================================
## Шаг 1: Загрузка и подготовка данных CIFAR-10 (без изменений)
## ===================================================================

print("Загрузка и подготовка датасета CIFAR-10...")
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_mask = np.where((train_labels == 1) | (train_labels == 9))[0]
test_mask = np.where((test_labels == 1) | (test_labels == 9))[0]
x_train, y_train = train_images[train_mask], train_labels[train_mask]
x_test, y_test = test_images[test_mask], test_labels[test_mask]
x_train, x_test = x_train / 255.0, x_test / 255.0
y_train = np.where(y_train == 1, 0, 1)
y_test = np.where(y_test == 1, 0, 1)
class_names = ['Автомобиль', 'Грузовик']
print(f"Данные готовы. Обучающих изображений: {len(x_train)}, Тестовых: {len(x_test)}")
print("="*50)

## ===================================================================
## Шаг 2: УЛУЧШЕННАЯ архитектура CNN (с Dropout)
## ===================================================================

print("Создание УЛУЧШЕННОЙ архитектуры CNN...")
model = models.Sequential([
    # Слой 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.BatchNormalization(), # Стабилизирует обучение
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25), # ❗ ДОБАВЛЕНО: "Отключаем" 25% нейронов для борьбы с переобучением

    # Слой 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25), # ❗ ДОБАВЛЕНО

    # Преобразование и классификация
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5), # ❗ ДОБАВЛЕНО: Более агрессивный Dropout для полносвязного слоя
    layers.Dense(2, activation='softmax') # Выходной слой (автомобиль или грузовик)
])
model.summary()
print("="*50)

## ===================================================================
## Шаг 3: Аугментация данных и обучение
## ===================================================================
print("Создание генератора аугментации данных...")
# Создаем генератор, который будет "на лету" изменять изображения
datagen = ImageDataGenerator(
    rotation_range=15,      # Случайный поворот до 15 градусов
    width_shift_range=0.1,  # Случайный сдвиг по горизонтали
    height_shift_range=0.1, # Случайный сдвиг по вертикали
    horizontal_flip=True    # Случайное отражение по горизонтали
)

datagen.fit(x_train)

print("Компиляция и обучение улучшенной модели...")
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Обучаем модель, используя генератор. Увеличим количество эпох.
history = model.fit(datagen.flow(x_train, y_train, batch_size=64),
                    epochs=20, # ❗ УВЕЛИЧЕНО: Даем модели больше времени на обучение с аугментацией
                    validation_data=(x_test, y_test))

print("Обучение завершено.")
print("="*50)

## ===================================================================
## Шаг 4: Оценка и Тестирование (без изменений)
## ===================================================================
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nТочность на тестовых данных: {test_acc*100:.2f}%")
print("="*50)

def test_single_image(image_path_or_url):
    try:
        if image_path_or_url.startswith('http'):
            response = requests.get(image_path_or_url)
            img = Image.open(BytesIO(response.content)).convert('RGB')
            img = np.array(img)
        else:
            img_array = np.fromfile(image_path_or_url, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.imshow(img)
        plt.title("Тестируемое изображение")
        plt.axis('off')
        plt.show()

        img_resized = cv2.resize(img, (32, 32))
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        prediction = model.predict(img_batch)
        confidence = np.max(prediction) * 100
        predicted_class_index = np.argmax(prediction)
        predicted_class_name = class_names[predicted_class_index]

        print(f"\nРезультат:")
        print(f"Я думаю, что это '{predicted_class_name}' с уверенностью {confidence:.2f}%.")
    except Exception as e:
        print(f"Ошибка при обработке изображения: {e}")

# --- ЗАПУСК ТЕСТИРОВАНИЯ ---
# Попробуйте теперь протестировать оба изображения: и грузовик, и машину
#image_to_test_car = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/2022_Hyundai_Tucson_SE_FWD_in_Calypso_Red.jpg/1280px-2022_Hyundai_Tucson_SE_FWD_in_Calypso_Red.jpg"
#image_to_test_truck = "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7d/2018_Ford_F-150_XLT_Crew_Cab%2C_front_9.2.18.jpg/1280px-2018_Ford_F-150_XLT_Crew_Cab%2C_front_9.2.18.jpg"

print("\n--- Тестируем изображение автомобиля ---")
test_single_image(r"C:\Users\user\PycharmProjects\WEB-SITE\Imageprocessing\data\car.jpeg")

print("\n--- Тестируем изображение грузовика ---")
test_single_image(r"C:\Users\user\PycharmProjects\WEB-SITE\Imageprocessing\data\truck.jpeg")