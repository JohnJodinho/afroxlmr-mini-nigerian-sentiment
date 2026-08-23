from pickle import FALSE
import os
from pathlib import Path
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent


TARGET_FOLDER = DATA_DIR

SPECIFIC_FILE = None


RECURSIVE_SEARCH = False

# CSV export options
CSV_ENCODING = "utf-8"
INCLUDE_INDEX = False
# ==========================================


def convert_file(parquet_path: Path) -> Path:
    """Converts a single parquet file to CSV in the same folder."""
    csv_path = parquet_path.with_suffix(".csv")
    print(f"[CONVERTING] {parquet_path.name} -> {csv_path.name}...")

    df = pd.read_parquet(parquet_path)
    df.to_csv(csv_path, index=INCLUDE_INDEX, encoding=CSV_ENCODING)

    print(
        f"[SAVED] {csv_path.name} ({len(df):,} rows, {csv_path.stat().st_size:,} bytes)"
    )
    return csv_path


def main():
    print("=" * 60)
    print("PARQUET TO CSV CONVERTER")
    print("=" * 60)

    if SPECIFIC_FILE:
        file_path = Path(SPECIFIC_FILE)
        if not file_path.is_absolute():
            file_path = TARGET_FOLDER / file_path

        if not file_path.exists():
            print(f"[ERROR] Specified file not found: {file_path}")
            return

        if file_path.suffix.lower() != ".parquet":
            print(f"[WARNING] File does not have .parquet extension: {file_path}")

        convert_file(file_path)
        print("\n[SUCCESS] Conversion completed.")
        return

    if not TARGET_FOLDER.exists():
        print(f"[ERROR] Target folder not found: {TARGET_FOLDER}")
        return

    pattern = "**/*.parquet" if RECURSIVE_SEARCH else "*.parquet"
    parquet_files = list(TARGET_FOLDER.glob(pattern))

    if not parquet_files:
        print(
            f"[INFO] No .parquet files found in {TARGET_FOLDER} (Recursive={RECURSIVE_SEARCH})"
        )
        return

    print(f"[INFO] Found {len(parquet_files)} parquet file(s) in {TARGET_FOLDER}:\n")
    for idx, p_file in enumerate(parquet_files, start=1):
        print(f"  {idx}. {p_file.relative_to(DATA_DIR)}")
    print("-" * 60)

    converted_count = 0
    for p_file in parquet_files:
        try:
            convert_file(p_file)
            converted_count += 1
        except Exception as e:
            print(f"[ERROR] Failed to convert {p_file.name}: {e}")

    print("=" * 60)
    print(f"[SUCCESS] Converted {converted_count}/{len(parquet_files)} file(s) to CSV.")


if __name__ == "__main__":
    main()
