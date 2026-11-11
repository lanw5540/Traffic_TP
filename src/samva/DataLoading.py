from pathlib import Path
import cv2
import numpy as np


IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43


def preprocess_image(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_normalized = img_resized.astype(np.float32) / 255.0
    return img_normalized


def load_data(dataset_path: Path) -> tuple[list[np.ndarray], list[int]]:
    dataset_path = Path(dataset_path)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for category in range(NUM_CATEGORIES):
        category_dir = dataset_path / str(category)
        if not category_dir.is_dir():
            continue
        for file_path in category_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() == ".ppm":
                images.append(preprocess_image(file_path))
                labels.append(category)
    return images, labels