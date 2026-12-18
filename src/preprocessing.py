
from pathlib import Path
import pandas as pd
import tensorflow as tf

# Dataset paths
DATASET_DIR = Path(
    r"D:\Project\SkinDiseaseData\Preprocessed_Dataset"
)

IMAGE_DIR = DATASET_DIR / "images"
SPLIT_DIR = Path("dataset")

IMG_SIZE = 224
BATCH_SIZE = 16

# Disease label mapping
CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
]

CLASS_TO_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


def load_split(csv_file):

    df = pd.read_csv(SPLIT_DIR / csv_file)

    image_paths = [
        str(IMAGE_DIR / f"{image_id}.jpg")
        for image_id in df["image_id"]
    ]

    labels = [
        CLASS_TO_INDEX[label]
        for label in df["dx"]
    ]

    return image_paths, labels


def load_image(image_path, label):

    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    return image, label


def create_dataset(csv_file, training=False):

    image_paths, labels = load_split(csv_file)

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=42
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


if __name__ == "__main__":

    train_ds = create_dataset("train.csv", training=True)
    val_ds = create_dataset("validation.csv")
    test_ds = create_dataset("test.csv")

    print("========== DATASET LOADING SUCCESS ==========")
    print("Training batches:", tf.data.experimental.cardinality(train_ds).numpy())
    print("Validation batches:", tf.data.experimental.cardinality(val_ds).numpy())
    print("Testing batches:", tf.data.experimental.cardinality(test_ds).numpy())

    images, labels = next(iter(train_ds))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Class names:", CLASS_NAMES)
