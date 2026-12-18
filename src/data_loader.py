
from pathlib import Path
from collections import Counter
import pandas as pd

DATASET_DIR = Path(
    r"D:\Project\SkinDiseaseData\Preprocessed_Dataset"
)

IMAGE_DIR = DATASET_DIR / "images"
METADATA_FILE = DATASET_DIR / "metadata.csv"


def inspect_dataset():
    df = pd.read_csv(METADATA_FILE)

    image_files = [
        file for file in IMAGE_DIR.iterdir()
        if file.is_file()
    ]

    # Check image extensions
    extensions = Counter(
        file.suffix.lower() for file in image_files
    )

    # Match metadata image IDs with actual filenames
    image_stems = {file.stem for file in image_files}
    metadata_ids = set(df["image_id"].astype(str))

    matched = metadata_ids & image_stems
    missing_images = metadata_ids - image_stems
    unmatched_files = image_stems - metadata_ids

    print("\n========== IMAGE-METADATA VALIDATION ==========")
    print(f"Metadata records: {len(df)}")
    print(f"Image files: {len(image_files)}")
    print(f"Matched records: {len(matched)}")
    print(f"Missing image files: {len(missing_images)}")
    print(f"Unmatched image files: {len(unmatched_files)}")
    print(f"Image formats: {dict(extensions)}")

    print("\nValidation result:")
    if len(matched) == len(df) and not missing_images:
        print("SUCCESS: All metadata IDs have matching image files.")
    else:
        print("WARNING: Some metadata IDs do not match image files.")


if __name__ == "__main__":
    inspect_dataset()
