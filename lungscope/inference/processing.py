import cv2
import numpy as np
from PIL import Image, ImageOps


def read_image(path):
    """Проверить формат и вернуть RGB-копию снимка с учётом ориентации."""
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG", "BMP"}:
            raise ValueError("Разрешены только файлы PNG, JPEG и BMP.")
        if image.width * image.height > 25_000_000:
            raise ValueError("Изображение слишком большое. Максимум — 25 млн пикселей.")
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def classifier_array(image):
    """Преобразовать снимок в нормированную матрицу 240 × 240."""
    gray = np.asarray(image.convert("L"))
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    resized = Image.fromarray(equalized).resize((240, 240), Image.Resampling.BILINEAR)
    tensor = np.asarray(resized, dtype=np.float32) / 255.0
    nonzero = ~np.isclose(tensor, 0.0, atol=1e-6, rtol=0)
    return ((tensor - 0.4226432144641876) / 0.8053731322288513) * nonzero


def segmentation_array(image):
    """Вернуть яркости в диапазоне от 0 до 1 для обеих сетей."""
    gray = image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32) / 255.0


def area_percentage(lungs, lesions):
    """Доля пересечения двух масок в процентах. Для пустых лёгких — None."""
    lungs = np.asarray(lungs, dtype=bool)
    lesions = np.asarray(lesions, dtype=bool)
    if lungs.shape != lesions.shape:
        raise ValueError("Размеры масок не совпадают.")
    total = int(lungs.sum())
    if total == 0:
        return None
    return round(100.0 * int((lungs & lesions).sum()) / total, 2)


def overlay(image, lungs, lesions, class_index):
    """Нанести контуры на копию снимка согласно коду группы."""
    canvas = np.asarray(image.resize((256, 256), Image.Resampling.BILINEAR)).copy()
    color = (45, 212, 164) if class_index != 1 else (255, 188, 74)
    contours, _ = cv2.findContours(lungs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, color, 1, cv2.LINE_AA)
    if class_index == 2:
        inside = lesions & lungs
        canvas[inside] = (canvas[inside] * 0.65 + np.array([255, 85, 105]) * 0.35).astype(np.uint8)
        contours, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 85, 105), 1, cv2.LINE_AA)
    return Image.fromarray(canvas)
