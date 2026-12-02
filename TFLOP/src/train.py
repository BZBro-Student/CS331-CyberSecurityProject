from pathlib import Path
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint
from .data import load_data
from .model import build_sender_model, build_text_model, build_url_model

SAVE_DIR = Path(__file__).resolve().parent / "saved_models"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def extract_feature(ds: tf.data.Dataset, feature_name: str) -> tf.data.Dataset:
    """Extracts a single feature from the input dict so Keras doesn't warn about unused keys."""
    return ds.map(lambda x, y: (x[feature_name], y), num_parallel_calls=tf.data.AUTOTUNE)


def train_and_save(
    model: tf.keras.Model,
    feature_name: str,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    epochs: int = 10,
) -> tf.keras.Model:

    f_train = extract_feature(train_ds, feature_name)
    f_val = extract_feature(val_ds, feature_name)
    f_test = extract_feature(test_ds, feature_name)

    save_path = SAVE_DIR / f"{model.name}.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(save_path),
            monitor="val_pr_auc",
            mode="max",
            save_best_only=True,
        ),
    ]

    model.fit(
        f_train,
        validation_data=f_val,
        epochs=epochs,
        callbacks=callbacks,
    )

    results = model.evaluate(f_test, return_dict=True)
    print(f"{model.name} test results: {results}")
    print(f"Saved best model to: {save_path}")
    return model


def main():
    train_ds, val_ds, test_ds = load_data(batch_size=32)

    sender_model = build_sender_model(train_ds)
    train_and_save(sender_model, "sender", train_ds, val_ds, test_ds, epochs=10)

    subject_model = build_text_model(train_ds, part_name="subject", max_tokens=10_000, seq_len=30)
    train_and_save(subject_model, "subject", train_ds, val_ds, test_ds, epochs=10)

    body_model = build_text_model(train_ds, part_name="body", max_tokens=25_000, seq_len=300)
    train_and_save(body_model, "body", train_ds, val_ds, test_ds, epochs=10)

    urls_model = build_url_model(train_ds)
    train_and_save(urls_model, "urls", train_ds, val_ds, test_ds, epochs=10)


if __name__ == "__main__":
    main()