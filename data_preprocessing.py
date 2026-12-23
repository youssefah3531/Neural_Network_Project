import hashlib
import numpy as np
from PIL import Image
SOURCE = "mnist" 
IMG_SIZE = (32, 32)    
CHANNELS = 3            
VAL_RATIO = 0.15        
TEST_RATIO = 0.20       
SEED = 42               
MAX_PER_CLASS_TRAIN = None   
MAX_PER_CLASS_TEST = None    
N_TRAIN_OFFICIAL = 60000     
CLASS_NAMES = [str(i) for i in range(10)]
#loading the raw data from sklearn datasets
def load_raw():
    if SOURCE == "mnist":
        from sklearn.datasets import fetch_openml
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = np.asarray(mnist.data, dtype=np.float64)       # (70000, 784) flat rows
        y = np.asarray(mnist.target).astype(np.int64)      # labels come as text '0'..'9'
        X = X.reshape(-1, 28, 28)                          # row of 784 numbers -> 28x28 picture
        official_split = True
    elif SOURCE == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X = np.asarray(d.images, dtype=np.float64) * (255.0 / 16.0)   # values 0..16 -> 0..255
        y = np.asarray(d.target).astype(np.int64)
        official_split = False
    else:
        raise ValueError('SOURCE must be "mnist" or "digits"')

    # ---- validation of the raw data (cleaning step 1) ----
    if np.isnan(X).any():
        raise ValueError("Raw data contains NaN values.")
    if X.min() < 0 or X.max() > 255:
        raise ValueError("Pixel values are outside 0..255.")
    if y.min() < 0 or y.max() > 9:
        raise ValueError("Labels are outside 0..9.")

    X = np.rint(X).astype(np.uint8)      
    return X, y, official_split


# 3) CLEANING


def _hash(img):
    """Fingerprint of one image. Identical images give identical fingerprints."""
    return hashlib.md5(img.tobytes()).hexdigest()


def clean_train_pool(X, y, test_hashes):
    """
    Cleaning for the training pool:
      - remove completely black (empty) images
      - remove exact duplicates inside the pool (keep the first copy)
      - remove images that also exist in the test set (data leakage)
    """
    keep, seen = [], set()
    blank = dup = 0
    for i in range(len(X)):
        if X[i].max() == 0:
            blank += 1
            continue
        h = _hash(X[i])
        if h in seen or h in test_hashes:
            dup += 1
            continue
        seen.add(h)
        keep.append(i)
    keep = np.array(keep)
    return X[keep], y[keep], blank, dup


def limit_per_class(X, y, max_per_class, seed):
    """Optional: keep at most `max_per_class` random images of each class (stratified subset)."""
    if max_per_class is None:
        return X, y
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        keep.extend(idx[:max_per_class])
    keep = rng.permutation(np.array(keep))
    return X[keep], y[keep]

# 4) SPLITTING


def stratified_split_indices(labels, held_ratio, seed=SEED):
    """
    Split indices into (rest, held) so that every class keeps the same proportion
    in both parts. `held_ratio` is the fraction that goes to `held`.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    rest_idx, held_idx = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])  
        n_held = int(round(len(idx) * held_ratio))
        held_idx.extend(idx[:n_held])
        rest_idx.extend(idx[n_held:])
    rest_idx = rng.permutation(np.array(rest_idx))         
    held_idx = rng.permutation(np.array(held_idx))
    return rest_idx, held_idx

# 5) PREPROCESSING (28x28 gray  ->  (H, W, C) uint8)
def _preprocess_gray_pil(pil_gray):
    """
    Preprocessing for ONE gray PIL image:
      1) resize to IMG_SIZE
      2) copy the gray channel to 3 channels if CHANNELS == 3
      3) convert to uint8 numpy array (H, W, C)
    """
    if pil_gray.size != tuple(IMG_SIZE):
        pil_gray = pil_gray.resize(IMG_SIZE, Image.BILINEAR)
    if CHANNELS == 3:
        return np.asarray(pil_gray.convert("RGB"), dtype=np.uint8)
    return np.asarray(pil_gray, dtype=np.uint8)[..., None]


def preprocess_single_image(source, invert=False):
    """
    Use this inside predict() so a test sample gets EXACTLY the same preprocessing
    as the training images.

    `source` can be: a file path, a PIL image, or a numpy array (28x28, or flat 784).
    `invert=True` : use it for photos / drawings of BLACK digits on a WHITE background.
                    MNIST digits are WHITE on BLACK, so those images must be flipped.
    Returns (H, W, C) uint8.
    """
    if isinstance(source, str):
        with Image.open(source) as im:
            pil = im.convert("L")
    elif isinstance(source, Image.Image):
        pil = source.convert("L")
    else:
        arr = np.asarray(source)
        if arr.ndim == 1:
            arr = arr.reshape(28, 28)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        pil = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8))

    if invert:
        pil = Image.fromarray(255 - np.asarray(pil, dtype=np.uint8))
    return _preprocess_gray_pil(pil)


def preprocess_batch(X_gray):
    """Apply the preprocessing to many raw (N, 28, 28) images -> (N, H, W, C) uint8."""
    h, w = IMG_SIZE[1], IMG_SIZE[0]
    out = np.empty((len(X_gray), h, w, CHANNELS), dtype=np.uint8)   # pre-allocate = no extra copies
    for i in range(len(X_gray)):
        out[i] = _preprocess_gray_pil(Image.fromarray(X_gray[i]))
    return out

# 6) LABELS
def build_label_maps():
    class_names = list(CLASS_NAMES)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    return class_names, class_to_idx, idx_to_class


def one_hot(y, num_classes):
    """Integer labels -> one-hot rows. Example (3 classes): 1 -> [0, 1, 0]."""
    return np.eye(num_classes, dtype=np.float32)[y]    # row i of the identity matrix = one-hot of i



# 7) OPTIONAL PIXEL SCALING HELPERS
def to_float01(X):
    """uint8 0..255  ->  float32 0..1"""
    return X.astype(np.float32) / 255.0


def compute_channel_stats(X, batch=2000):
    """Mean and std of each channel. Compute on X_train ONLY (never on val/test)."""
    c = X.shape[-1]
    s = np.zeros(c, dtype=np.float64)
    sq = np.zeros(c, dtype=np.float64)
    n = 0
    for i in range(0, len(X), batch):
        b = X[i:i + batch].astype(np.float64) / 255.0
        s += b.sum(axis=(0, 1, 2))
        sq += (b ** 2).sum(axis=(0, 1, 2))
        n += b.shape[0] * b.shape[1] * b.shape[2]
    mean = s / n
    std = np.sqrt(sq / n - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X, mean, std):
    """(X/255 - mean) / std  ->  float32"""
    return (to_float01(X) - mean) / std


# 8) MAIN FUNCTION 
def prepare_data():
    X_raw, y_raw, official = load_raw()
    print(f"[load] source={SOURCE} | raw images: {len(X_raw)} of size {X_raw.shape[1]}x{X_raw.shape[2]}")

    # --- build the train pool and the test set ---
    if official:
        X_pool, y_pool = X_raw[:N_TRAIN_OFFICIAL], y_raw[:N_TRAIN_OFFICIAL]
        X_test, y_test = X_raw[N_TRAIN_OFFICIAL:], y_raw[N_TRAIN_OFFICIAL:]
    else:
        pool_idx, test_idx = stratified_split_indices(y_raw, TEST_RATIO)
        X_pool, y_pool = X_raw[pool_idx], y_raw[pool_idx]
        X_test, y_test = X_raw[test_idx], y_raw[test_idx]

    #cleaning 
    keep_test = X_test.reshape(len(X_test), -1).max(axis=1) > 0      # drop blank test images
    X_test, y_test = X_test[keep_test], y_test[keep_test]
    test_hashes = {_hash(img) for img in X_test}
    X_pool, y_pool, n_blank, n_dup = clean_train_pool(X_pool, y_pool, test_hashes)
    print(f"[clean] blank images removed: {n_blank} | duplicate / leaking images removed: {n_dup}")

    #  optional subsets (for fast runs or large IMG_SIZE)
    X_pool, y_pool = limit_per_class(X_pool, y_pool, MAX_PER_CLASS_TRAIN, SEED)
    X_test, y_test = limit_per_class(X_test, y_test, MAX_PER_CLASS_TEST, SEED)

    #  stratified train / validation split 
    tr_idx, va_idx = stratified_split_indices(y_pool, VAL_RATIO)
    X_train, y_train = X_pool[tr_idx], y_pool[tr_idx]
    X_val, y_val = X_pool[va_idx], y_pool[va_idx]

    # shuffle the test set 
    perm = np.random.default_rng(SEED).permutation(len(X_test))
    X_test, y_test = X_test[perm], y_test[perm]

    #preprocessing: resize + channels
    X_train = preprocess_batch(X_train)
    X_val = preprocess_batch(X_val)
    X_test = preprocess_batch(X_test)

    #labels
    class_names, class_to_idx, idx_to_class = build_label_maps()
    n_cls = len(class_names)

    data = {
        "X_train": X_train, "y_train": y_train, "y_train_oh": one_hot(y_train, n_cls),
        "X_val": X_val, "y_val": y_val, "y_val_oh": one_hot(y_val, n_cls),
        "X_test": X_test, "y_test": y_test, "y_test_oh": one_hot(y_test, n_cls),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }
    print_summary(data)
    return data



# 9) CHECKING
def print_summary(data):
    print("\n========== DATA SUMMARY ==========")
    for split in ("train", "val", "test"):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        counts = np.bincount(y, minlength=len(data["class_names"]))
        per_class = " ".join(f"{n}:{c}" for n, c in zip(data["class_names"], counts))
        print(f"{split:5s} X{X.shape} dtype={X.dtype} range=[{X.min()},{X.max()}] | {per_class}")
    print(f"label map: {data['class_to_idx']}")
    print("==================================\n")


def show_samples(X, y, idx_to_class, n=10, seed=SEED):
    """Plot n random images with their labels. Always do this to confirm labels match pictures."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(X), size=min(n, len(X)), replace=False)
    cols = 5
    rows = int(np.ceil(len(picks) / cols))
    plt.figure(figsize=(2.5 * cols, 2.8 * rows))
    for k, i in enumerate(picks):
        plt.subplot(rows, cols, k + 1)
        img = X[i][..., 0] if X[i].shape[-1] == 1 else X[i]
        plt.imshow(img, cmap="gray" if X[i].shape[-1] == 1 else None)
        plt.title(f"label: {idx_to_class[int(y[i])]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data = prepare_data()
    show_samples(data["X_train"], data["y_train"], data["idx_to_class"])