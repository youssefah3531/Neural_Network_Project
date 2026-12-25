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

# ACTIVATION FUNCTIONS

def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


def relu(z):

    return np.maximum(0, z)


def softmax(z):

    exp_z = np.exp(
        z - np.max(z, axis=1, keepdims=True)
    )

    return exp_z / np.sum(
        exp_z, axis=1, keepdims=True
    )


def my_dense(a_in, W, b, activation):

    z = np.dot(a_in, W) + b

    if activation == "sigmoid":

        a_out = sigmoid(z)

    elif activation == "relu":

        a_out = relu(z)

    elif activation == "softmax":

        a_out = softmax(z)

    else:

        raise ValueError("Unknown activation function.")

    return a_out, z


def user_selection(input_size=1296):

    hidden_layer_no = int(
        input("Enter the number of hidden layers: ")
    )

    if hidden_layer_no < 1:
        raise ValueError("At least one hidden layer is required.")

    units = []

    activations = []

    for i in range(hidden_layer_no):

        n = int(
            input(f"Enter number of neurons in layer {i+1}: ")
        )

        if n <= 0:
            raise ValueError("Number of neurons must be positive.")

        activation_choice = int(
            input(
                f"Choose activation for layer {i+1}:\n"
                "1- sigmoid\n"
                "2- relu\n"
            )
        )

        if activation_choice == 1:

            activation = "sigmoid"

        elif activation_choice == 2:

            activation = "relu"

        else:

            print("Wrong selection")

            return None

        units.append(n)

        activations.append(activation)

    weights = []

    biases = []

    n_prev = input_size

    for i in range(hidden_layer_no):

        n_current = units[i]

        if activations[i] == "relu":

            W = np.random.randn(
                n_prev, n_current
            ) * np.sqrt(2 / n_prev)

        else:

            W = np.random.randn(
                n_prev, n_current
            ) * np.sqrt(1 / n_prev)

        b = np.zeros(n_current)

        weights.append(W)

        biases.append(b)

        n_prev = n_current

    # Output layer: 10 neurons

    W_out = np.random.randn(
        n_prev, 10
    ) * np.sqrt(1 / n_prev)

    b_out = np.zeros(10)

    weights.append(W_out)

    biases.append(b_out)

    return weights, biases, activations


def forward_propagation(X, weights, biases, activations):

    A = X

    all_A = [X]

    all_Z = []

    for i in range(len(weights) - 1):

        A, Z = my_dense(
            A,
            weights[i],
            biases[i],
            activations[i]
        )

        all_A.append(A)

        all_Z.append(Z)

    output, Z_out = my_dense(
        A,
        weights[-1],
        biases[-1],
        "softmax"
    )

    all_A.append(output)

    all_Z.append(Z_out)

    return output, all_A, all_Z

def categorical_cross_entropy(y_true, y_pred):

    epsilon = 1e-7

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        np.sum(
            y_true * np.log(y_pred),
            axis=1
        )
    )

    return loss


def sigmoid_derivative(z):

    s = sigmoid(z)

    return s * (1 - s)


def relu_derivative(z):

    return (z > 0).astype(float)


def backpropagation(y, weights, all_A, all_Z, activations):

    y = np.asarray(y)

    m = y.shape[0]

    L = len(weights)

    dW = [None] * L

    db = [None] * L

    # Softmax + Cross Entropy derivative

    dZ = all_A[-1] - y

    for l in range(L - 1, -1, -1):

        dW[l] = np.dot(
            all_A[l].T,
            dZ
        ) / m

        db[l] = np.sum(
            dZ,
            axis=0
        ) / m

        if l > 0:

            dA_prev = np.dot(
                dZ,
                weights[l].T
            )

            activation = activations[l - 1]

            if activation == "sigmoid":

                dZ = dA_prev * sigmoid_derivative(
                    all_Z[l - 1]
                )

            elif activation == "relu":

                dZ = dA_prev * relu_derivative(
                    all_Z[l - 1]
                )

    return dW, db

def gradient_descent(weights, biases, dW, db, learning_rate):

    for l in range(len(weights)):

        weights[l] = weights[l] - learning_rate * dW[l]

        biases[l] = biases[l] - learning_rate * db[l]

    return weights, biases

# ============================================================
#  TRAINING MODEL
# ============================================================

def train_model(
    X_train, y_train,
    X_val, y_val,
    weights, biases, activations,
    epochs=15,
    learning_rate=0.01,
    batch_size=400
):

    if batch_size <= 0 or epochs <= 0:
        raise ValueError("Epochs and batch size must be positive.")

    m = X_train.shape[0]

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        indices = np.random.permutation(m)

        X_shuffled = X_train[indices]

        y_shuffled = y_train[indices]

        # Mini-batch training

        for start in range(0, m, batch_size):

            end = min(start + batch_size, m)

            X_batch = X_shuffled[start:end]

            y_batch = y_shuffled[start:end]

            # Forward propagation

            output, all_A, all_Z = forward_propagation(
                X_batch,
                weights,
                biases,
                activations
            )

            # Backpropagation

            dW, db = backpropagation(
                y_batch,
                weights,
                all_A,
                all_Z,
                activations
            )

            # Gradient descent

            weights, biases = gradient_descent(
                weights,
                biases,
                dW,
                db,
                learning_rate
            )

        # Training results

        train_output, _, _ = forward_propagation(
            X_train,
            weights,
            biases,
            activations
        )

        train_loss = categorical_cross_entropy(
            y_train,
            train_output
        )

        train_predictions = np.argmax(
            train_output,
            axis=1
        )

        train_labels = np.argmax(
            y_train,
            axis=1
        )

        train_accuracy = np.mean(
            train_predictions == train_labels
        ) * 100

        # Validation results

        val_output, _, _ = forward_propagation(
            X_val,
            weights,
            biases,
            activations
        )

        val_loss = categorical_cross_entropy(
            y_val,
            val_output
        )

        val_predictions = np.argmax(
            val_output,
            axis=1
        )

        val_labels = np.argmax(
            y_val,
            axis=1
        )

        val_accuracy = np.mean(
            val_predictions == val_labels
        ) * 100

        history["train_loss"].append(train_loss)

        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)

        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2f}% | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    return weights, biases, history
###########################Youssef Part###########################
def build_model(units, activations, input_size=1296):
    model = tf.keras.Sequential()
    model.add(
        tf.keras.layers.Input(shape=(input_size,))
    )
    for i in range(len(units)):
        model.add(
            tf.keras.layers.Dense(
                units[i],
                activation=activations[i]
            )
        )
    model.add(
        tf.keras.layers.Dense(
            10,
            activation="softmax"
        )
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
                loss="categorical_crossentropy",
                metrics=["accuracy"]
                )
    return model

def train_model_Tensorflow(model,X_train, y_train,X_val, y_val,epochs=15,batch_size=400):
    history = model.fit(X_train,y_train,validation_data=(X_val, y_val),epochs=epochs,batch_size=batch_size,verbose=1)
    return history

def test_model_tensorflow(model, X_test, y_test):
    results = model.evaluate(X_test,y_test,verbose=1,return_dict=True)
    print("\nTest Results:")
    print(f"Test Loss: {results['loss']:.4f}")
    print(f"Test Accuracy: {results['accuracy'] * 100:.2f}%")
    return results
######################## Arwa ########################
def predict(test_sample, weights, biases, activations):
    features = extract_features(test_sample)
    features = features.reshape(1, -1)
    output, _, _ = forward_propagation(
        features,
        weights,
        biases,
        activations
    )
    predicted_class = np.argmax(output, axis=1)[0]
    print("Predicted Class:", predicted_class)
    return predicted_class


def test_scratch_model(
    X_test_features,
    y_test,
    weights,
    biases,
    activations
):
    output, _, _ = forward_propagation(
        X_test_features,
        weights,
        biases,
        activations
    )
    y_pred = np.argmax(output, axis=1)
    y_true = np.argmax(y_test, axis=1)
    accuracy = np.mean(y_pred == y_true) * 100
    print("\n########## Scratch Model Testing ##########")
    print("Test Accuracy:", accuracy, "%")
    return y_true, y_pred, accuracy


def save_scratch_test_results(y_true, y_pred, accuracy):
    np.savez(
        "scratch_test_results.npz",
        y_true=y_true,
        y_pred=y_pred,
        accuracy=accuracy
    )
    print("\nScratch test results saved successfully!")


if __name__ == "__main__":
    data = prepare_dataset()
    feature_data = extract_features_for_data(data)

    X_train_features, y_train, X_val_features, y_val, X_test_features, y_test = feature_data

    print("One image feature shape:", X_train_features[0].shape)
    print("Number of classes:", y_train.shape[1])

    weights, biases, activations = user_selection(input_size=1296)
    units = [W.shape[1] for W in weights[:-1]]

    weights, biases, history = train_model(
        X_train_features, y_train,
        X_val_features, y_val,
        weights, biases, activations
    )
    scratch_y_true, scratch_y_pred, scratch_accuracy = test_scratch_model(
        X_test_features,
        y_test,
        weights,
        biases,
        activations
    )

    print("\n########## Single Sample Prediction ##########")
    predict(
        data[4][0],
        weights,
        biases,
        activations
    )

    save_scratch_test_results(
        scratch_y_true,
        scratch_y_pred,
        scratch_accuracy
    )
    np.savez(
        "scratch_results.npz",
        train_loss=history["train_loss"],
        val_loss=history["val_loss"],
        train_accuracy=history["train_accuracy"],
        val_accuracy=history["val_accuracy"]
    )

    print("Scratch results saved successfully!\n")
###########################Youssef Part###########################
    print("##########TensorFlow##########")
    model = build_model(units,activations,input_size=1296)
    model.summary()
    history_tf = train_model_Tensorflow(model,X_train_features, y_train,X_val_features, y_val)
    test_results = test_model_tensorflow(model,X_test_features,y_test)
    print("\nTensorFlow Training Results:")
    print("Training Loss:", history_tf.history["loss"][-1])
    print("Training Accuracy:", history_tf.history["accuracy"][-1] * 100)
    print("\nTensorFlow Validation Results:")
    print("Validation Loss:", history_tf.history["val_loss"][-1])
    print("Validation Accuracy:", history_tf.history["val_accuracy"][-1] * 100)
    model.save("tensorflow_model.keras")
    print("TensorFlow model saved successfully!")