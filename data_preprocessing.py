import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


# 1. LOAD DATASET
def load_data():
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    return X_train, y_train, X_test, y_test


# 2. DATA CLEANING
def clean_data(X, y):
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains invalid values.")
    if X.min() < 0 or X.max() > 255:
        raise ValueError("Invalid pixel values.")
    if y.min() < 0 or y.max() > 9:
        raise ValueError("Invalid labels.")
    return X, y


# 3. DATA PREPROCESSING
def preprocess_data(X):
    return X.astype(np.float32) / 255.0


# 4. LABEL PREPARATION
def prepare_labels(y):
    # This version keeps all 10 MNIST classes (digits 0 through 9).
    return tf.keras.utils.to_categorical(y, num_classes=10)


# 5. PREPARE DATASET
def prepare_dataset():
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train = clean_data(X_train, y_train)
    X_test, y_test = clean_data(X_test, y_test)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15,
        random_state=42, stratify=y_train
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



def extract_features(images, cell_size=4, bins=9):
    """
    Extract HOG features using NumPy only.
    Input: (N, 28, 28) or one image (28, 28), normalized to [0, 1].
    Output: (N, 1296) or (1296,) for one image.
    """
    images = np.asarray(images, dtype=np.float32)
    single_image = images.ndim == 2

    if single_image:
        images = images[np.newaxis, ...]

    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("Expected shape (N, 28, 28) or (28, 28).")
    if not np.isfinite(images).all():
        raise ValueError("Images contain NaN or infinite values.")
    if images.min() < 0 or images.max() > 1:
        raise ValueError("Expected normalized pixel values in [0, 1].")

    all_features = []
    for image in images:
        gy, gx = np.gradient(image)
        magnitude = np.sqrt(gx * gx + gy * gy)
        angle = (np.degrees(np.arctan2(gy, gx))) % 180.0

        cells_y = 28 // cell_size
        cells_x = 28 // cell_size
        hist = np.zeros((cells_y, cells_x, bins), dtype=np.float32)

        bin_width = 180.0 / bins
        bin_position = angle / bin_width
        lower_bin = np.floor(bin_position).astype(np.int32) % bins
        upper_bin = (lower_bin + 1) % bins
        upper_weight = bin_position - np.floor(bin_position)
        lower_weight = 1.0 - upper_weight

        for cy in range(cells_y):
            for cx in range(cells_x):
                ys = slice(cy * cell_size, (cy + 1) * cell_size)
                xs = slice(cx * cell_size, (cx + 1) * cell_size)

                mag = magnitude[ys, xs].ravel()
                low = lower_bin[ys, xs].ravel()
                high = upper_bin[ys, xs].ravel()
                low_w = lower_weight[ys, xs].ravel()
                high_w = upper_weight[ys, xs].ravel()

                np.add.at(hist[cy, cx], low, mag * low_w)
                np.add.at(hist[cy, cx], high, mag * high_w)

        
        image_features = []
        eps = 1e-6
        for by in range(cells_y - 1):
            for bx in range(cells_x - 1):
                block = hist[by:by + 2, bx:bx + 2, :].ravel()
                block = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
                block = np.minimum(block, 0.2)
                block = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
                image_features.extend(block)

        all_features.append(np.asarray(image_features, dtype=np.float32))

    result = np.stack(all_features)
    return result[0] if single_image else result


def extract_features_for_data(data):
    """Extract features for train, validation and test; keep labels unchanged."""
    X_train, y_train, X_val, y_val, X_test, y_test = data

    print("Extracting training features...")
    X_train_features = extract_features(X_train)

    print("Extracting validation features...")
    X_val_features = extract_features(X_val)

    print("Extracting testing features...")
    X_test_features = extract_features(X_test)

    print("Feature shapes:")
    print("Training:", X_train_features.shape)
    print("Validation:", X_val_features.shape)
    print("Testing:", X_test_features.shape)

    return (X_train_features, y_train,
            X_val_features, y_val,
            X_test_features, y_test)


ؤر 
if __name__ == "__main__":
    data = prepare_dataset()
    feature_data = extract_features_for_data(data)

    X_train_features, y_train, X_val_features, y_val, X_test_features, y_test = feature_data
    print("One image feature shape:", X_train_features[0].shape)
    print("Number of classes:", y_train.shape[1])
