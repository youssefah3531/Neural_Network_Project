import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ==================== 1. LOAD DATASET ====================
def load_data():
    mnist = tf.keras.datasets.mnist
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    return X_train, y_train, X_test, y_test

# ==================== 2. DATA CLEANING ====================
def clean_data(X, y):
    if not np.isfinite(X).all():
        raise ValueError("Images contain invalid values")
    if not np.isfinite(y).all():
        raise ValueError("Labels contain invalid values")
    if X.min() < 0 or X.max() > 255:
        raise ValueError("Invalid pixel values")
    if y.min() < 0 or y.max() > 9:
        raise ValueError("Invalid labels")
    return X, y

# ==================== 3. DATA PREPROCESSING ====================
def preprocess_data(X):
    X = X.astype(np.float32) / 255.0
    return X

# ==================== 4. LABEL PREPARATION ====================
def prepare_labels(y):
    y = tf.keras.utils.to_categorical(y, num_classes=10)
    return y

# ==================== 5. PREPARE DATASET ====================
def prepare_dataset():
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train = clean_data(X_train, y_train)
    X_test, y_test = clean_data(X_test, y_test)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train
    )
    X_train = preprocess_data(X_train)
    X_val = preprocess_data(X_val)
    X_test = preprocess_data(X_test)
    y_train = prepare_labels(y_train)
    y_val = prepare_labels(y_val)
    y_test = prepare_labels(y_test)
    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Testing:", X_test.shape, y_test.shape)
    return X_train, y_train, X_val, y_val, X_test, y_test

# ==================== 6. MAIN ====================
if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_dataset()