import os
import sys

# Ensure 'src' is on sys.path for package imports
CURRENT_DIR = os.path.dirname(__file__)
SRC_PATH = os.path.join(CURRENT_DIR, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from skin_cancer.data_ingestion import read_data
from skin_cancer.processing import prepare_datasets
from skin_cancer.model import model_Building, model_train
from skin_cancer.evaluation import evaluate
from skin_cancer.imbalance import imbalenced

def main():
    # Paths
    metadata_csv = os.path.join("Dataset", "isic-2024-challenge", "train-metadata.csv")
    # Optionally override image directory via env var ISIC_IMAGE_DIR
    image_root = os.getenv(
        "ISIC_IMAGE_DIR",
        os.path.join(CURRENT_DIR, "Dataset", "isic-2024-challenge", "images"),
    )

    # Ingest
    df = read_data(metadata_csv)
    print("Data Ingestion Completed", f"(rows={len(df)})")

    # Handle class imbalance (under-sampling negatives) BEFORE split
    if 'target' in df.columns:
        pos = int((df['target'] == 1).sum())
        neg = int((df['target'] == 0).sum())
        if pos > 0 and neg > 0:
            neg_frac = min(1.0, pos / max(neg, 1))  # keep all positives, reduce negatives
            pos_frac = 1.0
            df = imbalenced(df, neg_sample=neg_frac, pos_sample=pos_frac)
            # Shuffle after sampling
            df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
            print(f"Applied imbalance handling: neg_frac={neg_frac:.3f}, pos_frac={pos_frac:.3f} -> rows={len(df)}")

    # Preprocess and split
    X_train_images, X_train_tabular, y_train, X_test_images, X_test_tabular, y_test = prepare_datasets(
        df, image_root=image_root, test_size=0.2, random_state=42
    )
    print(
        "Prepared datasets:",
        f"train_images={X_train_images.shape}, train_tabular={X_train_tabular.shape}, train_y={y_train.shape}",
        f"test_images={X_test_images.shape}, test_tabular={X_test_tabular.shape}, test_y={y_test.shape}",
    )

    # Build and train model
    model = model_Building(X_train_tabular)
    _ = model_train(
        model,
        X_train_images,
        X_train_tabular,
        y_train,
        X_test_images,
        X_test_tabular,
        y_test,
    )

    # Evaluate
    evaluate(model, X_test_images, X_test_tabular, y_test)

if __name__ == "__main__":
    main()