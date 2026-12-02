#data.py

from pathlib import Path
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from . import config


def load_data(batch_size: int = 32):
    dataset_dir = Path(kagglehub.dataset_download(config.DATA))
    csv_path = dataset_dir / "CEAS_08.csv"
    df = pd.read_csv(csv_path)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    def make_dataset(sub_df: pd.DataFrame, is_training: bool = False) -> tf.data.Dataset:
        features = {
            "sender": sub_df["sender"].fillna("").astype(str).values.reshape(-1, 1),
            "subject": sub_df["subject"].fillna("").astype(str).values.reshape(-1, 1),
            "body": sub_df["body"].fillna("").astype(str).values.reshape(-1, 1),
            "urls": pd.to_numeric(sub_df["urls"], errors="coerce")
            .fillna(0)
            .astype("float32")
            .values.reshape(-1, 1),
        }
        labels = sub_df["label"].astype("float32").values

        ds = tf.data.Dataset.from_tensor_slices((features, labels))
        if is_training:
            ds = ds.shuffle(buffer_size=len(sub_df), seed=42)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_df, is_training=True)
    val_ds = make_dataset(val_df, is_training=False)
    test_ds = make_dataset(test_df, is_training=False)

    return train_ds, val_ds, test_ds