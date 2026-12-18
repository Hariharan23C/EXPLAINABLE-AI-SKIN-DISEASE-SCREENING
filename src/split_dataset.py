
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Dataset paths
DATASET_DIR = Path(
    r"D:\Project\SkinDiseaseData\Preprocessed_Dataset"
)

METADATA_FILE = DATASET_DIR / "metadata.csv"
OUTPUT_DIR = Path("dataset")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def split_dataset():

    df = pd.read_csv(METADATA_FILE)

    # Each lesion should have only one disease label
    label_counts = df.groupby("lesion_id")["dx"].nunique()

    if (label_counts > 1).any():
        raise ValueError("Some lesion IDs have multiple disease labels.")

    # Create one row per lesion for stratified splitting
    lesions = df[["lesion_id", "dx"]].drop_duplicates()

    train_lesions, temp_lesions = train_test_split(
        lesions,
        test_size=0.30,
        random_state=42,
        stratify=lesions["dx"]
    )

    val_lesions, test_lesions = train_test_split(
        temp_lesions,
        test_size=0.50,
        random_state=42,
        stratify=temp_lesions["dx"]
    )

    # Assign all images belonging to each lesion
    train_df = df[df["lesion_id"].isin(train_lesions["lesion_id"])].copy()
    val_df = df[df["lesion_id"].isin(val_lesions["lesion_id"])].copy()
    test_df = df[df["lesion_id"].isin(test_lesions["lesion_id"])].copy()

    # Save split metadata
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    # Verify no lesion leakage
    train_ids = set(train_df["lesion_id"])
    val_ids = set(val_df["lesion_id"])
    test_ids = set(test_df["lesion_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Verify every image is assigned exactly once
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    print("\n========== DATASET SPLIT RESULTS ==========")
    print(f"Total images: {len(df)}")

    for name, data in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]:
        print(f"\n{name}: {len(data)} images")
        print(data["dx"].value_counts().sort_index())

    print("\nSUCCESS: No lesion overlap between datasets.")
    print("SUCCESS: All images assigned exactly once.")
    print(f"\nSplit files saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    split_dataset()
