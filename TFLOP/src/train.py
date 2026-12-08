# train.py
import numpy as np
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint
from . import config
from .data import load_data
from .model import (
    build_multi_output_ensemble,
    build_sender_model,
    build_singulartest_model,
    build_text_model,
    build_url_model,
)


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
    if feature_name == "singular":
        f_train, f_val, f_test = train_ds, val_ds, test_ds
    else:
        f_train = extract_feature(train_ds, feature_name)
        f_val = extract_feature(val_ds, feature_name)
        f_test = extract_feature(test_ds, feature_name)

    save_path = config.MODEL_PATHS[feature_name]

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

def evaluate_weighted_ensemble(
    ensemble: tf.keras.Model,
    test_ds: tf.data.Dataset,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Evaluates the weighted ensemble probability on test_ds."""
    if weights is None:
        weights = {
            "sender": 0.20,
            "subject": 0.25,
            "body": 0.55,
            "urls": 0.00,
        }

    # Normalize weights so they sum to 1.0
    total_w = sum(weights.values())
    w = {k: v / total_w for k, v in weights.items()}

    y_true_list = []
    y_pred_list = []

    for x_batch, y_batch in test_ds:
        preds = ensemble.predict(x_batch, verbose=0)
        combined_prob = (
            w["sender"] * preds["sender"]
            + w["subject"] * preds["subject"]
            + w["body"] * preds["body"]
            + w["urls"] * preds["urls"]
        )
        y_true_list.append(y_batch.numpy().reshape(-1))
        y_pred_list.append(combined_prob.reshape(-1))

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)

    auc = tf.keras.metrics.AUC()
    pr_auc = tf.keras.metrics.AUC(curve="PR")
    bce = tf.keras.losses.BinaryCrossentropy()

    auc.update_state(y_true, y_pred)
    pr_auc.update_state(y_true, y_pred)

    return {
        "auc": float(auc.result().numpy()),
        "pr_auc": float(pr_auc.result().numpy()),
        "loss": float(bce(y_true, y_pred).numpy()),
    }

def main():
    train_ds, val_ds, test_ds = load_data(batch_size=32)

    sender_model = train_and_save(
        build_sender_model(train_ds), "sender", train_ds, val_ds, test_ds, epochs=10
    )
    subject_model = train_and_save(
        build_text_model(train_ds, part_name="subject", max_tokens=10_000, seq_len=30),
        "subject",
        train_ds,
        val_ds,
        test_ds,
        epochs=10,
    )
    body_model = train_and_save(
        build_text_model(train_ds, part_name="body", max_tokens=25_000, seq_len=300),
        "body",
        train_ds,
        val_ds,
        test_ds,
        epochs=10,
    )
    urls_model = train_and_save(
        build_url_model(train_ds), "urls", train_ds, val_ds, test_ds, epochs=10
    )

    ensemble = build_multi_output_ensemble(
        sender_model, subject_model, body_model, urls_model
    )
    ensemble_path = config.MODEL_PATHS["ensemble"]
    ensemble.save(ensemble_path)
    print(f"Saved combined multi-output ensemble to: {ensemble_path}")

    equal_results = evaluate_weighted_ensemble(ensemble, test_ds)
    print(f"phishing_ensemble (optimized weights) test results: {equal_results}")

    train_and_save(
        build_singulartest_model(train_ds, max_tokens=25_000, seq_len=350),
        "singular",
        train_ds,
        val_ds,
        test_ds,
        epochs=10,
    )


if __name__ == "__main__":
    main()