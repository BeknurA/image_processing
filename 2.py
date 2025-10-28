import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops, hog

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def вычислить_цветовые_признаки(image_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    """
    Вычисление цветовых признаков: средние значения и цветовая гистограмма.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Средние значения каналов
    mean_colors = image_rgb.mean(axis=(0, 1))  # [R, G, B]

    histogram_path = None
    try:
        plt.figure(figsize=(8, 4))
        colors = ('r', 'g', 'b')
        for i, col in enumerate(colors):
            hist = cv2.calcHist([image_rgb], [i], None, [256], [0, 256])
            plt.plot(hist, color=col)
            plt.xlim([0, 256])
        plt.title("Цветовая гистограмма")
        plt.xlabel("Яркость (интенсивность)")
        plt.ylabel("Количество пикселей")

        histogram_path = 'color_histogram.png'
        plt.savefig(histogram_path)
        plt.show()  # показать окно
        plt.close()
        logger.info(f"Цветовая гистограмма сохранена в {histogram_path}")
    except Exception as e:
        logger.error(f"Не удалось построить или сохранить гистограмму: {e}")

    return mean_colors, histogram_path


def вычислить_текстурные_признаки(image_gray: np.ndarray) -> Tuple[float, float, float]:
    """
    Вычисление текстурных признаков с помощью GLCM.
    """
    if image_gray.dtype != np.uint8:
        image_gray = (image_gray * 255).astype(np.uint8)

    glcm = graycomatrix(image_gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    return contrast, energy, homogeneity


def вычислить_формовые_признаки(image_gray: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    """
    Вычисление формовых признаков с помощью HOG.
    """
    hog_features, hog_image = hog(
        image_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=True
    )

    hog_image_path = None
    try:
        plt.figure(figsize=(6, 6))
        plt.title("HOG признаки (визуализация)")
        plt.imshow(hog_image, cmap='gray')
        plt.axis("off")

        hog_image_path = 'hog_visualization.png'
        plt.savefig(hog_image_path)
        plt.show()  # показать окно
        plt.close()
        logger.info(f"Визуализация HOG сохранена в {hog_image_path}")
    except Exception as e:
        logger.error(f"Не удалось построить или сохранить визуализацию HOG: {e}")

    return hog_features, hog_image_path


def извлечь_признаки(image_path: Path) -> Dict[str, any]:
    """
    Извлечение всех признаков изображения: цветовые, текстурные и формовые.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Файл не найден: {image_path}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Не удалось загрузить изображение: {image_path}")

    # Показ исходного изображения
    cv2.imshow("Исходное изображение", image_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    image_gray = rgb2gray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

    # Цветовые признаки
    mean_colors, _ = вычислить_цветовые_признаки(image_bgr)

    # Текстурные признаки
    contrast, energy, homogeneity = вычислить_текстурные_признаки((image_gray * 255).astype(np.uint8))

    # Формовые признаки (HOG)
    hog_features, _ = вычислить_формовые_признаки(image_gray)

    feature_dict = {
        "Средний_R": mean_colors[0],
        "Средний_G": mean_colors[1],
        "Средний_B": mean_colors[2],
        "Контраст": contrast,
        "Энергия": energy,
        "Однородность": homogeneity,
        "HOG_Длина": len(hog_features),
        "HOG_Среднее": np.mean(hog_features),
        "HOG_Ст.откл": np.std(hog_features),
    }

    return feature_dict


def main():
    parser = argparse.ArgumentParser(
        description="Извлечение цветовых, текстурных и формовых признаков из изображения."
    )
    parser.add_argument(
        "image_path",
        type=str,
        nargs="?",
        default=r"C:\Users\user\Downloads\nature.jpg",
        help="Путь к входному изображению."
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="features.csv",
        help="Файл для сохранения признаков в формате CSV (по умолчанию: features.csv)."
    )

    args = parser.parse_args()

    try:
        image_path = Path(args.image_path).resolve()
        feature_dict = извлечь_признаки(image_path)

        df = pd.DataFrame([feature_dict])
        logger.info("\n📊 Итоговый вектор признаков:")
        print(df.to_string(index=False))

        df.to_csv(args.output_csv, index=False)
        logger.info(f"Признаки сохранены в {args.output_csv}")

    except Exception as e:
        logger.error(f"Ошибка при извлечении признаков: {e}")
        raise


if __name__ == "__main__":
    main()
