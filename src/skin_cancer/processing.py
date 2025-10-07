"""
Refactor processing.py into a safe, importable module. Remove top-level code that references undefined globals, add robust preprocessing utilities, and expose `prepare_datasets(df, image_root, test_size, random_state)` that returns train/test arrays for images, tabular, and labels.
"""

import os
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

IMAGE_SIZE = (128, 128)

def _load_image_by_isic_id(image_root: Optional[str], isic_id: str, size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load and preprocess an image by ISIC ID. Returns a normalized RGB array.
    Falls back to a black image if the file is not found.
    """
    if image_root and os.path.isdir(image_root):
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG", ".JPEG"):
            path = os.path.join(image_root, f"{isic_id}{ext}")
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is not None:
                    img = cv2.resize(img, size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    return img.astype(np.float32) / 255.0
    # Fallback: black image to keep pipeline runnable
    return np.zeros((size[0], size[1], 3), dtype=np.float32)

def _build_images(df: pd.DataFrame, image_root: Optional[str]) -> np.ndarray:
    """Create image tensor from 'isic_id' column or 'image' arrays if present."""
    n = len(df)
    if n == 0:
        return np.zeros((0, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)

    if 'isic_id' in df.columns:
        ids = df['isic_id'].astype(str).values
        imgs = [ _load_image_by_isic_id(image_root, isic_id) for isic_id in ids ]
        return np.stack(imgs, axis=0)

    if 'image' in df.columns:
        arrs = []
        for a in df['image'].tolist():
            if isinstance(a, np.ndarray) and a.shape == (IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
                arrs.append(a.astype(np.float32))
            else:
                arrs.append(np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32))
        return np.stack(arrs, axis=0)

    # Default fallback
    return np.zeros((n, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)

def _build_tabular(df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Encode tabular features using one-hot for categoricals and StandardScaler for numerics.
    Returns (X_tabular, y or None).
    """
    df = df.copy()
    y = df['target'].values if 'target' in df.columns else None

    drop_cols = [c for c in ['isic_id', 'image', 'target'] if c in df.columns]
    X_df = df.drop(columns=drop_cols, errors='ignore')

    num_cols = X_df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = X_df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

    # Numeric
    if num_cols:
        X_df[num_cols] = X_df[num_cols].fillna(X_df[num_cols].median())
        scaler = StandardScaler()
        X_num = scaler.fit_transform(X_df[num_cols])
    else:
        X_num = np.empty((len(X_df), 0), dtype=np.float32)

    # Categorical
    if cat_cols:
        X_cat = pd.get_dummies(X_df[cat_cols].astype('category'), dummy_na=True)
        X_cat = X_cat.fillna(0)
        X_cat_arr = X_cat.values.astype(np.float32)
    else:
        X_cat_arr = np.empty((len(X_df), 0), dtype=np.float32)

    if X_num.size and X_cat_arr.size:
        X_tabular = np.hstack([X_num.astype(np.float32), X_cat_arr])
    elif X_num.size:
        X_tabular = X_num.astype(np.float32)
    else:
        X_tabular = X_cat_arr

    return X_tabular, (y.astype(np.int32) if y is not None else None)

def prepare_datasets(
    df: pd.DataFrame,
    image_root: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare train/test arrays for images, tabular features, and labels.
    Returns: X_train_images, X_train_tabular, y_train, X_test_images, X_test_tabular, y_test
    """
    X_images = _build_images(df, image_root)
    X_tabular, y = _build_tabular(df)
    if y is None:
        raise ValueError("Column 'target' not found in DataFrame; cannot proceed with training.")

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=y)

    return (
        X_images[train_idx],
        X_tabular[train_idx],
        y[train_idx],
        X_images[test_idx],
        X_tabular[test_idx],
        y[test_idx],
    )