import argparse
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt


# 🔹 Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def загрузить_изображение(image_path: Path) -> np.ndarray:
    """
    Загружает изображение в градациях серого.

    Args:
        image_path: путь к изображению.

    Returns:
        image_gray: изображение в оттенках серого.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Файл не найден: {image_path}")

    image_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image_gray is None:
        raise ValueError(f"Не удалось загрузить изображение: {image_path}")

    logger.info(f"Изображение загружено: {image_path}")
    return image_gray


def применить_медианный_фильтр(image_gray: np.ndarray, ksize: int = 5,
                               save_path: Optional[str] = "median.png") -> np.ndarray:
    """
    Убирает шум с помощью медианного фильтра.

    Args:
        image_gray: входное изображение (оттенки серого).
        ksize: размер фильтра.
        save_path: путь для сохранения результата.

    Returns:
        filtered: изображение после фильтрации.
    """
    filtered = cv2.medianBlur(image_gray, ksize)

    if save_path:
        cv2.imwrite(save_path, filtered)
        logger.info(f"Медианный фильтр применён. Результат сохранён в {save_path}")

    return filtered


def повысить_контрастность(image_gray: np.ndarray,
                           save_path: Optional[str] = "clahe.png") -> np.ndarray:
    """
    Повышает контрастность с помощью CLAHE.

    Args:
        image_gray: изображение в оттенках серого.
        save_path: путь для сохранения результата.

    Returns:
        enhanced: изображение после CLAHE.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image_gray)

    if save_path:
        cv2.imwrite(save_path, enhanced)
        logger.info(f"Контрастность повышена (CLAHE). Результат сохранён в {save_path}")

    return enhanced


def выделить_структуру_костей(image_gray: np.ndarray,
                              save_path: Optional[str] = "bone_mask.png") -> np.ndarray:
    """
    Выделяет структуру костей через бинаризацию и морфологию.

    Args:
        image_gray: входное изображение (оттенки серого).
        save_path: путь для сохранения результата.

    Returns:
        mask: бинарная маска костей.
    """
    # Адаптивная бинаризация
    _, mask = cv2.threshold(image_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Морфологическая обработка (убираем шумы)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    if save_path:
        cv2.imwrite(save_path, mask)
        logger.info(f"Структура костей выделена. Результат сохранён в {save_path}")

    return mask


def визуализировать_результаты(original: np.ndarray, median: np.ndarray,
                               clahe: np.ndarray, bone_mask: np.ndarray) -> None:
    """
    Визуализирует результаты обработки.

    Args:
        original: исходное изображение.
        median: после медианного фильтра.
        clahe: после повышения контрастности.
        bone_mask: выделенные кости.
    """
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 4, 1)
    plt.title("Исходное")
    plt.imshow(original, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Медианный фильтр")
    plt.imshow(median, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Контрастность (CLAHE)")
    plt.imshow(clahe, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Выделение костей")
    plt.imshow(bone_mask, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Определение структуры кости с помощью медианного фильтра на рентгеновском снимке."
    )
    parser.add_argument(
        "image_path",
        type=str,
        nargs="?",
        default=r"C:\Users\user\Downloads\rentgen.jpg",  # путь по умолчанию
        help="Путь к рентгеновскому изображению."
    )
    args = parser.parse_args()

    try:
        image_path = Path(args.image_path).resolve()

        # 1. Загрузка изображения
        original = загрузить_изображение(image_path)

        # 2. Медианный фильтр
        median = применить_медианный_фильтр(original)

        # 3. Повышение контрастности
        clahe = повысить_контрастность(median)

        # 4. Выделение костей
        bone_mask = выделить_структуру_костей(clahe)

        # 5. Визуализация
        визуализировать_результаты(original, median, clahe, bone_mask)

    except Exception as e:
        logger.error(f"Ошибка при обработке изображения: {e}")
        raise


if __name__ == "__main__":
    main()
