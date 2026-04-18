import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATASET_DIR = Path("data/lung_colon_image_set")
IMG_SIZE    = (150, 150)
BATCH_SIZE  = 32
EPOCHS      = 15
NUM_CLASSES = 5

CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]

CLASS_LABELS = {
    "colon_aca": "Adenocarcinoma de Colon",
    "colon_n":   "Tejido de Colon Benigno",
    "lung_aca":  "Adenocarcinoma de Pulmón",
    "lung_n":    "Tejido de Pulmón Benigno",
    "lung_scc":  "Carcinoma Escamoso de Pulmón",
}


def download_dataset():
    if DATASET_DIR.exists():
        print("[INFO] Dataset ya descargado.")
        return

    kaggle_json = Path("/root/.kaggle/kaggle.json")
    if not kaggle_json.exists():
        raise FileNotFoundError(
            "\n[ERROR] No se encontró ~/.kaggle/kaggle.json\n"
            "  1. kaggle.com → Settings → API → Create New Token\n"
            "  2. cp ~/Downloads/kaggle.json ~/.kaggle/kaggle.json\n"
            "  3. chmod 600 ~/.kaggle/kaggle.json\n"
        )

    ret = os.system(
        "kaggle datasets download -d andrewmvd/lung-and-colon-cancer-histopathological-images "
        "-p data/ --unzip"
    )
    if ret != 0:
        raise RuntimeError("[ERROR] Descarga fallida. Verifica el formato de kaggle.json.")
    print("[INFO] Dataset descargado correctamente.")


def prepare_flat_data_dir() -> Path:
    """
    El dataset original separa las clases en colon_image_sets/ y lung_image_sets/.
    ImageDataGenerator requiere un único directorio padre con todas las clases.
    Se crean symlinks en data/all_classes/ apuntando a cada subdirectorio de clase.
    """
    flat_dir = Path("data/all_classes")
    if flat_dir.exists() and len(list(flat_dir.iterdir())) == NUM_CLASSES:
        print(f"[INFO] Directorio plano ya existe: {flat_dir}")
        return flat_dir

    flat_dir.mkdir(parents=True, exist_ok=True)
    root = Path("data/lung_colon_image_set")
    found = {cls: matches[0] for cls in CLASS_NAMES if (matches := list(root.rglob(cls)))}

    if len(found) < NUM_CLASSES:
        raise FileNotFoundError(f"Clases no encontradas: {set(CLASS_NAMES) - set(found)}")

    for class_name, src_path in found.items():
        dest = flat_dir / class_name
        if not dest.exists():
            dest.symlink_to(src_path.resolve())

    print(f"[INFO] {NUM_CLASSES} clases enlazadas en {flat_dir}")
    return flat_dir


def build_data_generators(data_path: Path):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

    common = dict(target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", seed=42)
    train_gen = train_datagen.flow_from_directory(data_path, subset="training",   **common)
    val_gen   = val_datagen.flow_from_directory(data_path,   subset="validation", **common)
    return train_gen, val_gen


def build_cnn_model() -> tf.keras.Model:
    model = models.Sequential([
        layers.Conv2D(32,  (3, 3), activation="relu", input_shape=(*IMG_SIZE, 3)),
        layers.BatchNormalization(), layers.MaxPooling2D(2, 2),

        layers.Conv2D(64,  (3, 3), activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(2, 2),

        layers.Conv2D(256, (3, 3), activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


def train_model(model: tf.keras.Model, train_gen, val_gen):
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("modelo_cancer.h5", save_best_only=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    return model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=callbacks)


def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"],     label="Entrenamiento")
    ax1.plot(history.history["val_accuracy"], label="Validación")
    ax1.set_title("Precisión"); ax1.set_xlabel("Época"); ax1.legend()

    ax2.plot(history.history["loss"],     label="Entrenamiento")
    ax2.plot(history.history["val_loss"], label="Validación")
    ax2.set_title("Pérdida"); ax2.set_xlabel("Época"); ax2.legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)


def evaluate_model(model, val_gen):
    val_gen.reset()
    preds  = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real"); ax.set_title("Matriz de Confusión")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    download_dataset()
    data_path = prepare_flat_data_dir()

    for cls_dir in sorted(data_path.iterdir()):
        n = len(list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
        print(f"   {cls_dir.name}: {n} imágenes")

    train_gen, val_gen = build_data_generators(data_path)
    model   = build_cnn_model()
    history = train_model(model, train_gen, val_gen)
    plot_training_history(history)
    evaluate_model(model, val_gen)
    print("\n[INFO] Modelo guardado en modelo_cancer.h5")
