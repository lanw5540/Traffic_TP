import argparse
import sys
from pathlib import Path
import numpy as np
import sklearn.model_selection
import tensorflow as tf
from samva.DataLoading import load_data, IMG_WIDTH, IMG_HEIGHT, NUM_CATEGORIES
from samva.Model import get_model, TrafficSignModel

EPOCHS = 10
TEST_SIZE = 0.4

__all__ = [
    "load_data",
    "get_model",
    "TrafficSignModel",
    "IMG_WIDTH",
    "IMG_HEIGHT",
    "NUM_CATEGORIES",
    "main",
]


def main() -> None:
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    default_dataset = BASE_DIR / "Data" / "gtsrb"
    default_model_path = BASE_DIR / "model.keras"

    parser = argparse.ArgumentParser(
        description="Entraîne et sauvegarde le réseau de neurones SAMVA (GTSRB)."
    )
    parser.add_argument(
        "data_directory",
        nargs="?",
        type=Path,
        default=default_dataset,
        help="Chemin vers le dossier du dataset GTSRB (défaut: Data/gtsrb)",
    )
    parser.add_argument(
        "model_filepath",
        nargs="?",
        type=Path,
        default=default_model_path,
        help="Chemin de sauvegarde du modèle (.keras ou .h5)",
    )
    args = parser.parse_args()

    dataset_path: Path = args.data_directory
    model_save_filepath: Path = args.model_filepath



    images, labels = load_data(dataset_path)
    if not images:
        print("Erreur", file=sys.stderr)
        sys.exit(1)
    print(f"{len(images)} images chargées.")


    labels_categorical = tf.keras.utils.to_categorical(labels, num_classes=NUM_CATEGORIES)


    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        np.array(images), np.array(labels_categorical), test_size=TEST_SIZE, random_state=42
    )


    model = get_model()
    model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
    )


    model.evaluate(x_test, y_test, verbose=2)


    model.save(model_save_filepath)
    print(f"Modèle sauvegardé dans : {model_save_filepath}")


if __name__ == "__main__":
    main()