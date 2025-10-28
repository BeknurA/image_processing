import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np
import time
import os  # Добавлен для работы с путями

print(f"TensorFlow Version: {tf.__version__}")

# ---
# Шаг 0: Конфигурация и Оптимизация
# ---

# Глобальные константы для легкого управления
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
BUFFER_SIZE = 1000
LEARNING_RATE = 1e-3
FT_LEARNING_RATE = 1e-5
EPOCHS_FE = 10
EPOCHS_FT = 10
DATASET_NAME = 'oxford_flowers102'

# Оптимизация: Включение Mixed Precision
try:
    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    tf.keras.mixed_precision.set_global_policy(policy)
    print("Mixed Precision (mixed_float16) enabled. Training will be faster.")
except Exception as e:
    print(f"Could not enable Mixed Precision: {e}. Proceeding with float32.")


# ---
# Шаг 1: Оптимизированный Конвейер Данных (tf.data)
# ---

def load_and_prep_data(dataset_name):
    """
    Загружает, разделяет и получает информацию о датасете.
    """
    (ds_train, ds_val, ds_test), ds_info = tfds.load(
        dataset_name,
        split=['train', 'validation', 'test'],
        shuffle_files=True,
        as_supervised=True,
        with_info=True
    )

    num_classes = ds_info.features['label'].num_classes
    num_train_examples = ds_info.splits['train'].num_examples

    # --- (ИЗМЕНЕНИЕ) ---
    # Получаем имена классов. Это понадобится в Шаге 7.
    class_names = ds_info.features['label'].names
    # --------------------

    print(f"Dataset: {dataset_name}")
    print(f"Number of classes: {num_classes}")
    print(f"Training examples: {num_train_examples}")
    print(f"Validation examples: {ds_info.splits['validation'].num_examples}")
    print(f"Test examples: {ds_info.splits['test'].num_examples}")

    # --- (ИЗМЕНЕНИЕ) ---
    return ds_train, ds_val, ds_test, num_classes, class_names


def preprocess_image(image, label, augment=False):
    """
    Предобрабатывает изображение: изменяет размер и нормализует.
    (Аугментацию лучше вынести в отдельный Keras Sequential layer)
    """
    image = tf.image.resize(image, IMG_SIZE)

    # ❌ УБРАТЬ:
    # if augment:
    #     image = tf.image.random_flip_left_right(image)
    #     image = tf.image.random_rotation(image, 0.1) # <-- ОШИБКА ЗДЕСЬ
    #     image = tf.image.random_zoom(image, 0.1)

    # ✅ Оставить только нормализацию/препроцессинг для ResNet
    image = tf.keras.applications.resnet50.preprocess_input(image)

    return image, label

def create_dataset_pipeline(ds, augment=False, shuffle=False):
    """
    Создает высокопроизводительный конвейер tf.data.
    """
    ds = ds.map(lambda img, lbl: preprocess_image(img, lbl, augment=augment),
                num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(BUFFER_SIZE)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.cache()
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return ds


# --- (ИЗМЕНЕНИЕ) ---
# Загрузка и подготовка (теперь получаем 5 переменных)
ds_train, ds_val, ds_test, NUM_CLASSES, CLASS_NAMES = load_and_prep_data(DATASET_NAME)
# --------------------

train_ds = create_dataset_pipeline(ds_train, augment=False, shuffle=True)
val_ds = create_dataset_pipeline(ds_val)
test_ds = create_dataset_pipeline(ds_test)

print("Data pipelines created successfully.")
# Убедимся, что имена классов загрузились
print(f"First 5 class names: {CLASS_NAMES[:5]}")


# ---
# Шаг 2: Создание Модели (Этап 1: Feature Extraction)
# ---

def build_model(num_classes):
    """
    Собирает модель на основе ResNet50 для Feature Extraction.
    """
    # 1. Определение слоев аугментации
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    base_model = tf.keras.applications.ResNet50(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights='imagenet'
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))

    # 2. Вставляем аугментацию только для обучающего набора (когда training=True)
    x = data_augmentation(inputs)  # <--- НОВЫЙ ШАГ

    # 3. Применяем базовую модель
    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(1024, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = tf.keras.Model(inputs, outputs)

    return model, base_model


model, base_model = build_model(NUM_CLASSES)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
print(f"TRAINABLE parameters (Stage 1): {sum([w.shape.num_elements() for w in model.trainable_weights])}")

# ---
# Шаг 3: Обучение (Этап 1: Feature Extraction)
# ---

print("\n--- Starting Stage 1: Feature Extraction ---")

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

start_time = time.time()

history_fe = model.fit(
    train_ds,
    epochs=EPOCHS_FE,
    validation_data=val_ds,
    callbacks=[early_stop]
)

print(f"Stage 1 finished in {time.time() - start_time:.2f} seconds.")

# ---
# Шаг 4: Fine-Tuning (Этап 2: "Тонкая Настройка")
# ---

print("\n--- Starting Stage 2: Fine-Tuning ---")

base_model.trainable = True

unfreeze_at_layer = 140
for layer in base_model.layers[:unfreeze_at_layer]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FT_LEARNING_RATE),  # <= Низкий LR
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
print(f"NEW TRAINABLE parameters (Stage 2): {sum([w.shape.num_elements() for w in model.trainable_weights])}")

# ---
# Шаг 5: Обучение (Этап 2: Fine-Tuning)
# ---

initial_epoch = history_fe.epoch[-1] + 1
total_epochs = initial_epoch + EPOCHS_FT

early_stop_ft = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

start_time = time.time()

history_ft = model.fit(
    train_ds,
    epochs=total_epochs,
    initial_epoch=initial_epoch,
    validation_data=val_ds,
    callbacks=[early_stop_ft]
)

print(f"Stage 2 finished in {time.time() - start_time:.2f} seconds.")

# ---
# Шаг 6: Оценка и Анализ Результатов
# ---

print("\n--- Final Evaluation on Test Set ---")
loss, accuracy = model.evaluate(test_ds)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")


def plot_history(history_fe, history_ft):
    """
    Строит графики обучения, объединяя два этапа.
    """
    acc = history_fe.history['accuracy'] + history_ft.history['accuracy']
    val_acc = history_fe.history['val_accuracy'] + history_ft.history['val_accuracy']
    loss = history_fe.history['loss'] + history_ft.history['loss']
    val_loss = history_fe.history['val_loss'] + history_ft.history['val_loss']

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.axvline(len(history_fe.history['accuracy']) - 1, color='gray', linestyle='--',
                label='Start Fine-Tuning')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.axvline(len(history_fe.history['loss']) - 1, color='gray', linestyle='--',
                label='Start Fine-Tuning')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# Вызываем функцию для отрисовки
plot_history(history_fe, history_ft)

# -----------------------------------------------------------------
# --- (НОВЫЙ) Шаг 7: Тестирование на вашем изображении ---
# -----------------------------------------------------------------

print("\n--- Шаг 7: Тестирование на вашем изображении ---")


def predict_single_image(image_path, model_to_use, class_names_list):
    """
    Загружает, обрабатывает и предсказывает класс для одного изображения.
    """
    try:
        # 1. Загрузка изображения из файла
        # tf.keras.utils.load_img - это удобная утилита, которая
        # сразу приводит изображение к нужному размеру (IMG_SIZE)
        img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)

        # 2. Отображение изображения (опционально, но полезно)
        plt.figure()
        plt.imshow(img)
        plt.axis('off')

        # 3. Преобразование в массив numpy
        img_array = tf.keras.utils.img_to_array(img)

        # 4. Предобработка (КРАЙНЕ ВАЖНО)
        # Мы должны использовать *в точности ту же* функцию предобработки,
        # что и при обучении.
        img_preprocessed = tf.keras.applications.resnet50.preprocess_input(img_array)

        # 5. Создание "батча"
        # Модель ожидает на вход (batch_size, height, width, channels)
        # У нас (height, width, channels), поэтому добавим ось батча
        img_batch = tf.expand_dims(img_preprocessed, 0)  # (1, 224, 224, 3)

        # 6. Предсказание
        # model.predict() возвращает массив вероятностей (т.к. у нас softmax)
        predictions = model_to_use.predict(img_batch)

        # 7. Обработка результатов
        probabilities = predictions[0]  # Берем предсказания для нашего 1-го
        # и единственного изображения в батче

        # Находим индекс класса с максимальной вероятностью
        predicted_index = np.argmax(probabilities)

        # Получаем имя класса по этому индексу
        # .title() делает 'rose' -> 'Rose' для красоты
        predicted_class = class_names_list[predicted_index].title()

        # Получаем саму вероятность (уверенность)
        confidence = 100 * np.max(probabilities)

        # Выводим результат на график и в консоль
        plt.title(f"Предсказание: {predicted_class}\nУверенность: {confidence:.2f}%")
        plt.show()

        print(f"\nПуть к файлу: {image_path}")
        print(f"✅ Предсказанный класс: {predicted_class} (индекс: {predicted_index})")
        print(f"📊 Уверенность: {confidence:.2f}%")

    except FileNotFoundError:
        print(f"❌ ОШИБКА: Файл не найден по пути: {image_path}")
    except Exception as e:
        print(f"❌ ОШИБКА: Произошла ошибка при обработке файла: {e}")
        print("💡 Убедитесь, что у вас установлена библиотека 'Pillow' (`pip install Pillow`)")


# Бесконечный цикл для тестирования нескольких изображений
while True:
    try:
        # 1. Запрос пути у пользователя
        image_path_input = input("\nВведите ПОЛНЫЙ путь к вашему изображению цветка (или 'q' для выхода): ")

        # 2. Проверка на выход
        if image_path_input.lower() == 'q':
            print("Выход из программы тестирования...")
            break

        # 3. Очистка пути (пользователи Windows часто копируют путь с кавычками)
        image_path_input = image_path_input.strip().strip("'\"")

        if not os.path.exists(image_path_input):
            print(f"❌ ОШИБКА: Файл или директория не найдены по пути: {image_path_input}")
            continue

        # 4. Вызов функции предсказания
        predict_single_image(image_path_input, model, CLASS_NAMES)

    except KeyboardInterrupt:
        print("\nПрервано пользователем. Выход.")
        break
    except Exception as e:
        print(f"❌ Произошла непредвиденная ошибка в цикле: {e}")

print("\nПрактическая работа завершена.")