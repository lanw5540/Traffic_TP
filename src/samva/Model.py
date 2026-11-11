import tensorflow as tf
from samva.DataLoading import IMG_WIDTH, IMG_HEIGHT, NUM_CATEGORIES


class TrafficSignModel:
    def __init__(self) -> None:
        self.input_shape = (IMG_WIDTH, IMG_HEIGHT, 3)
        self.num_categories = NUM_CATEGORIES

    def build(self) -> tf.keras.Model:
        model = tf.keras.models.Sequential([
            tf.keras.layers.Input(shape=self.input_shape),


            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),


            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),


            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),


            tf.keras.layers.Dense(self.num_categories, activation="softmax"),
        ])

        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model


def get_model() -> tf.keras.Model:
    return TrafficSignModel().build()