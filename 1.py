import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys
import os


def show_images(images, titles, main_title="", cmap_list=None):
    """
    Универсальная функция для отображения нескольких изображений в одном окне.

    Args:
        images (list): Список изображений для отображения.
        titles (list): Список заголовков для каждого изображения.
        main_title (str): Общий заголовок окна.
        cmap_list (list, optional): Список цветовых карт для каждого изображения.
                                    Если None, для всех используется стандартная.
    """
    num_images = len(images)
    if cmap_list is None:
        cmap_list = [None] * num_images

    plt.figure(figsize=(5 * num_images, 5))
    plt.suptitle(main_title, fontsize=16)

    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.title(titles[i])
        # Для изображений в градациях серого cmap будет применен, для цветных - проигнорирован.
        plt.imshow(images[i], cmap=cmap_list[i])
        plt.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def show_rgb_and_grayscale(image_bgr):
    """Задача 1: Отображение RGB и Grayscale версий изображения."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    show_images([image_rgb, gray], ["RGB", "Grayscale"], "1. RGB и Grayscale", cmap_list=[None, "gray"])


def show_color_channels(image_rgb):
    """Задача 2: Отображение R, G, B каналов."""
    r, g, b = cv2.split(image_rgb)
    show_images(
        [r, g, b],
        ["Red Channel", "Green Channel", "Blue Channel"],
        "2. Цветовые каналы (R, G, B)",
        cmap_list=["Reds", "Greens", "Blues"]
    )


def compare_histograms_after_adjustment(image_bgr, alpha=1.5, beta=50):
    """Задача 3: Изменение яркости/контраста и сравнение гистограмм."""
    gray_original = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    adjusted_bgr = cv2.convertScaleAbs(image_bgr, alpha=alpha, beta=beta)
    gray_adjusted = cv2.cvtColor(adjusted_bgr, cv2.COLOR_BGR2GRAY)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    adjusted_rgb = cv2.cvtColor(adjusted_bgr, cv2.COLOR_BGR2RGB)

    # Показ изображений
    show_images([image_rgb, adjusted_rgb], ["Original", f"Adjusted (a={alpha}, b={beta})"], "3.1. Яркость и контраст")

    # Показ гистограмм
    plt.figure(figsize=(12, 5))
    plt.suptitle("3.2. Сравнение гистограмм", fontsize=16)

    # Гистограмма оригинала
    plt.subplot(1, 2, 1)
    plt.title("Original Histogram")
    plt.hist(gray_original.ravel(), bins=256, range=[0, 256], color='gray')  # ✅ ИСПРАВЛЕНО
    plt.xlabel("Intensity")
    plt.ylabel("Pixel Count")

    # Гистограмма измененного изображения
    plt.subplot(1, 2, 2)
    plt.title("Adjusted Histogram")
    plt.hist(gray_adjusted.ravel(), bins=256, range=[0, 256], color='blue')  # ✅ ИСПРАВЛЕНО
    plt.xlabel("Intensity")
    plt.ylabel("Pixel Count")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def apply_and_show_filters(image_bgr):
    """Задача 4: Применение фильтров для уменьшения шума."""
    gaussian_blur = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    median_blur = cv2.medianBlur(image_bgr, 5)

    # Конвертация в RGB для отображения
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gaussian_rgb = cv2.cvtColor(gaussian_blur, cv2.COLOR_BGR2RGB)
    median_rgb = cv2.cvtColor(median_blur, cv2.COLOR_BGR2RGB)

    show_images(
        [image_rgb, gaussian_rgb, median_rgb],
        ["Original", "Gaussian Blur", "Median Blur"],
        "4. Фильтрация шума"
    )


def find_edges(gray_image, threshold1=100, threshold2=200):
    """Задача 5: Поиск краев с помощью детектора Canny."""
    edges = cv2.Canny(gray_image, threshold1, threshold2)
    show_images([edges], [f"Canny Edges (t1={threshold1}, t2={threshold2})"], "5. Поиск краев", cmap_list=['gray'])


def main(image_path):
    """
    Главная функция, которая загружает изображение и выполняет все задачи.
    """
    # Проверяем, существует ли файл
    if not os.path.exists(image_path):
        print(f"Ошибка: Файл не найден по пути: {image_path}")
        return

    # 1. Чтение изображения
    image_bgr = cv2.imread(image_path)

    # Проверяем, удалось ли загрузить изображение
    if image_bgr is None:
        print(f"Ошибка: Не удалось прочитать изображение. Убедитесь, что это корректный файл.")
        return

    # Конвертируем в нужные форматы один раз
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # --- Выполнение задач ---
    show_rgb_and_grayscale(image_bgr)
    show_color_channels(image_rgb)
    compare_histograms_after_adjustment(image_bgr)
    apply_and_show_filters(image_bgr)
    find_edges(gray)


if __name__ == "__main__":
    # Проверяем, был ли передан путь к файлу в командной строке
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        # Если путь не передан, используем путь по умолчанию
        # ВАЖНО: Замените на путь к вашему файлу или передавайте его через консоль
        file_path = r"C:\Users\user\Downloads\Monalisa.jpg"
        print(f"Путь к файлу не был указан. Используется путь по умолчанию: {file_path}")

    main(file_path)