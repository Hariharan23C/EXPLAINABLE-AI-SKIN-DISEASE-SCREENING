
from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf

from model import build_model
from preprocessing import create_dataset, CLASS_NAMES

# Configuration
EPOCHS = 10
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "mobilenetv2_skin_disease.keras"

# Load datasets
train_ds = create_dataset("train.csv", training=True)
val_ds = create_dataset("validation.csv")

# Calculate class weights for imbalanced data
train_df = pd.read_csv("dataset/train.csv")

class_counts = train_df["dx"].value_counts()
total_samples = len(train_df)

class_weights = {
    CLASS_NAMES.index(name):
        total_samples / (len(CLASS_NAMES) * count)
    for name, count in class_counts.items()
}

print("Class weights:", class_weights)

# Build and compile model
model = build_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Training callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1
    )
]

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

print("\n========== TRAINING COMPLETED ==========")
print("Best model saved at:", MODEL_PATH.resolve())
