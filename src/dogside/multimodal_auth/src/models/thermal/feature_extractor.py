import cv2
import numpy as np

TARGET_W, TARGET_H = 128, 64
GRID_COLS, GRID_ROWS = 8, 4
N_UNIFORM_BINS = 59

# Sub-feature dimensions
LBP_DIM = GRID_ROWS * GRID_COLS * N_UNIFORM_BINS  # 1888
TEMP_DIM = GRID_ROWS * GRID_COLS * 3  # 96 (warm_dev, cool_dev, rel_std per cell)

# HOG setup — compute descriptor size once
_hog_desc = cv2.HOGDescriptor(
    _winSize=(TARGET_W, TARGET_H),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)
HOG_DIM = len(_hog_desc.compute(np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)))

FEATURE_DIMS = [LBP_DIM, TEMP_DIM, HOG_DIM]
FEATURE_WEIGHTS = [0.3, 0.4, 0.3]  # LBP, TEMP, HOG


def normalize_roi(roi: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(roi)
    return cv2.resize(enhanced, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)


def _uniform_lbp_map() -> np.ndarray:
    table = np.zeros(256, dtype=np.uint8)
    idx = 1
    for i in range(256):
        transitions = 0
        bits = [(i >> j) & 1 for j in range(8)]
        for j in range(8):
            if bits[j] != bits[(j + 1) % 8]:
                transitions += 1
        if transitions <= 2:
            table[i] = idx
            idx += 1
        else:
            table[i] = 0
    return table


_LBP_MAP = _uniform_lbp_map()


def compute_lbp(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    padded = np.pad(gray, 1, mode='edge')
    neighbors = [
        padded[0:h, 2:w+2],      # right-up
        padded[1:h+1, 2:w+2],    # right
        padded[2:h+2, 2:w+2],    # right-down
        padded[2:h+2, 1:w+1],    # down
        padded[2:h+2, 0:w],      # left-down
        padded[1:h+1, 0:w],      # left
        padded[0:h, 0:w],        # left-up
        padded[0:h, 1:w+1],      # up
    ]
    center = gray.astype(np.int32)
    raw = np.zeros_like(gray, dtype=np.uint8)
    for i, nb in enumerate(neighbors):
        raw += ((nb > center).astype(np.uint8) << i)
    return _LBP_MAP[raw]


def spatial_lbp_histogram(gray: np.ndarray) -> np.ndarray:
    lbp = compute_lbp(gray)
    cell_h = TARGET_H // GRID_ROWS
    cell_w = TARGET_W // GRID_COLS
    histograms = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell = lbp[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            hist = np.bincount(cell.ravel(), minlength=N_UNIFORM_BINS)[:N_UNIFORM_BINS].astype(np.float32)
            s = hist.sum()
            if s > 0:
                hist /= s
            histograms.append(hist)
    vec = np.concatenate(histograms)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def compute_thermal_stats(gray: np.ndarray) -> np.ndarray:
    """Per-grid-cell temperature stats relative to the person's own mean/std.

    Removes the 'everyone is ~37°C' common mode, capturing individual
    heat-distribution shape instead of absolute temperature.
    """
    cell_h = TARGET_H // GRID_ROWS
    cell_w = TARGET_W // GRID_COLS
    person_mean = gray.mean()
    person_std = max(gray.std(), 1.0)
    features = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell = gray[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            dev = (cell.mean() - person_mean) / person_std
            features.append(max(dev, 0.0))          # warmer than average
            features.append(max(-dev, 0.0))          # cooler than average
            features.append(cell.std() / person_std)  # relative texture intensity
    return np.array(features, dtype=np.float32)


def compute_hog(gray: np.ndarray) -> np.ndarray:
    """HOG descriptor, L2 normalized."""
    desc = _hog_desc.compute(gray)
    if desc is None:
        return np.zeros(HOG_DIM, dtype=np.float32)
    vec = desc.flatten().astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def extract_feature(roi: np.ndarray) -> np.ndarray:
    normed = normalize_roi(roi)
    lbp = spatial_lbp_histogram(normed)
    temp = compute_thermal_stats(normed)
    hog = compute_hog(normed)
    return np.concatenate([lbp, temp, hog])