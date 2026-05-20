import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(input_shape=(150, 150, 3), num_classes=3):
    model = Sequential([
        Conv2D(64, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(512, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return model


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    def find_dataset_path(base_dir):
        # common candidate names and locations
        candidates = [
            os.path.join(base_dir, 'rockpaperscissors'),
            os.path.join(base_dir, 'rps-cv-images'),
            os.path.join(base_dir, 'rps_cv_images'),
            os.path.join(base_dir, 'rock_paper_scissors'),
            os.path.join(base_dir, 'rps'),
            os.path.join(base_dir, 'archive', 'rps-cv-images'),
        ]

        # If any directory contains the expected class subfolders, prefer it
        try:
            for entry in os.listdir(base_dir):
                candidate = os.path.join(base_dir, entry)
                if os.path.isdir(candidate):
                    if all(os.path.isdir(os.path.join(candidate, c)) for c in ('rock', 'paper', 'scissors')):
                        return candidate
        except Exception:
            pass

        for c in candidates:
            if os.path.isdir(c):
                return c

        return None

    dataset_path = find_dataset_path(script_dir)

    if dataset_path is None:
        available = []
        try:
            available = [d for d in os.listdir(script_dir) if os.path.isdir(os.path.join(script_dir, d))]
        except Exception:
            available = []
        raise FileNotFoundError(
            f"Dataset folder not found. Searched common names.\n"
            f"Current directory: {script_dir}\n"
            f"Found directories: {available}\n"
            "Pastikan folder dataset (mengandung subfolder 'rock','paper','scissors') berada di direktori yang sama dengan main.py,\n"
            "atau pindahkan dataset ke 'archive/rps-cv-images' atau ganti nama folder sesuai salah satu kandidat."
        )

    train_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)

    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    print('Class indices:', train_generator.class_indices)

    model = build_model(input_shape=(150, 150, 3), num_classes=len(train_generator.class_indices))
    model.summary()

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=10
    )

    val_loss, val_acc = model.evaluate(validation_generator)
    print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")

    predictions = model.predict(validation_generator)
    print('Prediksi shape:', predictions.shape)


if __name__ == '__main__':
    main()
