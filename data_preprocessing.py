import os
import hashlib
import numpy as np
from PIL import Image

DATASET_DIR = None
IMG_SIZE = (150, 150)           
VAL_RATIO = 0.15         
SEED = 42                
MAX_PER_CLASS = None     
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp")
EXPECTED_CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

def get_dataset_path():
    """Return the folder that holds seg_train and seg_test."""
    if DATASET_DIR is not None and os.path.isdir(DATASET_DIR):
        return DATASET_DIR

    try:
        import kagglehub
        path = kagglehub.dataset_download("puneet6060/intel-image-classification")
        print(f"[download] dataset downloaded to: {path}")
        return path
    except Exception as e:
        raise FileNotFoundError(
            "Dataset not found.\n"
            "1) Download it from https://www.kaggle.com/datasets/puneet6060/intel-image-classification\n"
            "2) Unzip it\n"
            "3) Set DATASET_DIR at the top of this file to the unzipped folder.\n"
            f"(automatic download failed: {e})"
        )


def _find_folder(base, name):
    """Search inside `base` for a sub-folder called `name`."""
    for dirpath, dirnames, _ in os.walk(base):
        if name in dirnames:
            return os.path.join(dirpath, name)
    return None


def _find_class_root(start):
    """
    The Kaggle zip is nested (seg_train/seg_train/buildings/...).
    This walks down until it finds the folder that directly contains the class folders.
    """
    for dirpath, dirnames, _ in os.walk(start):
        if all(c in dirnames for c in EXPECTED_CLASSES):
            return dirpath
    return None


def locate_split_dirs(base):
    """Return (train_class_root, test_class_root)."""
    seg_train = _find_folder(base, "seg_train")
    seg_test = _find_folder(base, "seg_test")
    if seg_train is None or seg_test is None:
        raise FileNotFoundError(f"Could not find seg_train / seg_test inside: {base}")

    train_root = _find_class_root(seg_train)
    test_root = _find_class_root(seg_test)
    if train_root is None or test_root is None:
        raise FileNotFoundError("Could not find the 6 class folders inside seg_train / seg_test.")
    return train_root, test_root

def list_image_files(class_root, max_per_class=None):
    """
    Walk the class folders and collect (file path, label text).
    Non-image files (like .txt or .DS_Store) are skipped.
    """
    paths, labels, skipped = [], [], 0
    for class_name in EXPECTED_CLASSES:
        class_dir = os.path.join(class_root, class_name)
        files = sorted(os.listdir(class_dir))          # sorted -> reproducible order
        kept = 0
        for fname in files:
            if not fname.lower().endswith(VALID_EXT):  # cleaning: not an image file
                skipped += 1
                continue
            if max_per_class is not None and kept >= max_per_class:
                break
            paths.append(os.path.join(class_dir, fname))
            labels.append(class_name)
            kept += 1
    return paths, labels, skipped


def _file_md5(path, chunk=1 << 20):
    """Fingerprint of a file's bytes. Two identical files give the same fingerprint."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def remove_duplicates(train_paths, train_labels, test_paths):
    """
    Cleaning step: remove exact duplicate images.
      - duplicates inside the training pool are dropped (keep the first copy)
      - training images that are also in the test set are dropped
        (otherwise the model would be 'tested' on pictures it trained on = data leakage)
    """
    test_hashes = {_file_md5(p) for p in test_paths}

    seen = set()
    kept_paths, kept_labels, removed = [], [], 0
    for p, l in zip(train_paths, train_labels):
        h = _file_md5(p)
        if h in seen or h in test_hashes:
            removed += 1
            continue
        seen.add(h)
        kept_paths.append(p)
        kept_labels.append(l)
    return kept_paths, kept_labels, removed


def stratified_split_indices(labels, val_ratio=VAL_RATIO, seed=SEED):
    """
    Split indices into train/val so that every class keeps the same proportion
    in both parts. Done on the file list, BEFORE loading images (saves memory).
    """
    labels = np.array(labels)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]       # positions of all samples of class c
        idx = rng.permutation(idx)           # shuffle them
        n_val = int(round(len(idx) * val_ratio))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx = rng.permutation(np.array(train_idx))   # mix classes together
    val_idx = rng.permutation(np.array(val_idx))
    return train_idx, val_idx


def preprocess_pil(img):
    """
    Preprocessing for ONE PIL image:
      1) force 3 channels (RGB) -> grayscale / RGBA images become RGB
      2) resize to IMG_SIZE     -> every sample has the same shape
      3) convert to uint8 numpy array (H, W, 3), values 0..255
    """
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def preprocess_single_image(source):
    """
    Use this inside predict() so a test image gets EXACTLY the same
    preprocessing as the training images.  `source` = file path or PIL image.
    Returns (H, W, 3) uint8.
    """
    if isinstance(source, str):
        with Image.open(source) as img:
            return preprocess_pil(img)
    return preprocess_pil(source)


def load_images(paths, labels):
    """
    Read every file, preprocess it, and return (X, labels, skipped).
    Corrupted files are skipped (cleaning step), so labels stay aligned with X.
    """
    h, w = IMG_SIZE[1], IMG_SIZE[0]
    X = np.empty((len(paths), h, w, 3), dtype=np.uint8)   # no extra copies
    kept_labels, count, skipped = [], 0, 0

    for p, l in zip(paths, labels):
        try:
            with Image.open(p) as img:
                X[count] = preprocess_pil(img)
            kept_labels.append(l)
            count += 1
        except Exception:        #unreadable image
            skipped += 1

    return X[:count], kept_labels, skipped

def build_label_maps():
    class_names = list(EXPECTED_CLASSES)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    return class_names, class_to_idx, idx_to_class


def encode_labels(labels, class_to_idx):
    """Text -> integer (e.g. 'forest' -> 1) and integer -> one-hot (1 -> [0,1,0,0,0,0])."""
    y = np.array([class_to_idx[l] for l in labels], dtype=np.int64)
    y_onehot = np.eye(len(class_to_idx), dtype=np.float32)[y]   # row i of identity = one-hot of i
    return y, y_onehot


def to_float01(X):
    """uint8 0..255  ->  float32 0..1"""
    return X.astype(np.float32) / 255.0

def compute_channel_stats(X, batch=256):
    """Mean and std of each RGB channel. Compute on X_train ONLY (never on val/test)."""
    s = np.zeros(3, dtype=np.float64)
    sq = np.zeros(3, dtype=np.float64)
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


def prepare_data():
    base = get_dataset_path()
    train_root, test_root = locate_split_dirs(base)

    # --- list files ---
    tr_paths, tr_labels, skip1 = list_image_files(train_root, MAX_PER_CLASS)
    te_paths, te_labels, skip2 = list_image_files(test_root, MAX_PER_CLASS)
    print(f"[files] seg_train: {len(tr_paths)} images | seg_test: {len(te_paths)} images "
          f"| non-image files skipped: {skip1 + skip2}")

    # --- cleaning: duplicates ---
    tr_paths, tr_labels, n_dup = remove_duplicates(tr_paths, tr_labels, te_paths)
    print(f"[clean] duplicate / leaking images removed from training pool: {n_dup}")

    # --- stratified train/val split on the file list ---
    tr_idx, va_idx = stratified_split_indices(tr_labels)
    train_paths = [tr_paths[i] for i in tr_idx]
    train_labels = [tr_labels[i] for i in tr_idx]
    val_paths = [tr_paths[i] for i in va_idx]
    val_labels = [tr_labels[i] for i in va_idx]

    # --- load + preprocess each set ---
    X_train, train_labels, b1 = load_images(train_paths, train_labels)
    X_val, val_labels, b2 = load_images(val_paths, val_labels)
    X_test, test_labels, b3 = load_images(te_paths, te_labels)
    print(f"[clean] corrupted images skipped while loading: {b1 + b2 + b3}")

    # --- shuffle the test set too (it is stored class by class) ---
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X_test))
    X_test = X_test[perm]
    test_labels = [test_labels[i] for i in perm]

    # --- labels ---
    class_names, class_to_idx, idx_to_class = build_label_maps()
    y_train, y_train_oh = encode_labels(train_labels, class_to_idx)
    y_val, y_val_oh = encode_labels(val_labels, class_to_idx)
    y_test, y_test_oh = encode_labels(test_labels, class_to_idx)

    data = {
        "X_train": X_train, "y_train": y_train, "y_train_oh": y_train_oh,
        "X_val": X_val, "y_val": y_val, "y_val_oh": y_val_oh,
        "X_test": X_test, "y_test": y_test, "y_test_oh": y_test_oh,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }
    print_summary(data)
    return data

def print_summary(data):
    print("\n========== DATA SUMMARY ==========")
    for split in ("train", "val", "test"):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        counts = np.bincount(y, minlength=len(data["class_names"]))
        per_class = ", ".join(f"{n}:{c}" for n, c in zip(data["class_names"], counts))
        print(f"{split:5s} X{X.shape} dtype={X.dtype} range=[{X.min()},{X.max()}] | {per_class}")
    print(f"label map: {data['class_to_idx']}")
    print("==================================\n")


"""def show_samples(X, y, idx_to_class, n=10, seed=SEED):
   
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(X), size=min(n, len(X)), replace=False)
    cols = 5
    rows = int(np.ceil(len(picks) / cols))
    plt.figure(figsize=(3 * cols, 3 * rows))
    for k, i in enumerate(picks):
        plt.subplot(rows, cols, k + 1)
        plt.imshow(X[i])
        plt.title(idx_to_class[int(y[i])])
        plt.axis("off")
    plt.tight_layout()
    plt.show() """


# =====================================================================
# 10) RUN THIS FILE ALONE TO TEST YOUR PART
# =====================================================================

#if __name__ == "__main__":
 #   data = prepare_data()
  #  show_samples(data["X_train"], data["y_train"], data["idx_to_class"])
