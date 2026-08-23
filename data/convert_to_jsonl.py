import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_FILE = r"data\preprocessing\pidgin\train.tsv"

DESTINATION_FOLDER = "data/postprocessing/others"


OUTPUT_FILENAME = "pidgin_train.jsonl"


LABEL_MAPPING = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}


def detect_separator(file_path: Path) -> str:
    """Detects delimiter based on file extension or content."""
    suffix = file_path.suffix.lower()
    if suffix == ".tsv":
        return "\t"
    elif suffix == ".csv":
        return ","

    # Fallback inspection of the first line
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
        if "\t" in first_line:
            return "\t"
        return ","


def standardize_label(val):
    """Converts text labels ('positive', 'negative', 'neutral') to (2, 0, 1), else keeps value."""
    if pd.isna(val):
        return val

    if isinstance(val, str):
        val_clean = val.strip().lower()
        if val_clean in LABEL_MAPPING:
            return LABEL_MAPPING[val_clean]
        try:
            return int(val_clean)
        except ValueError:
            return val

    if isinstance(val, (int, float)):
        try:
            return int(val)
        except (ValueError, OverflowError):
            return val

    return val


def convert_file(source_file: str, dest_folder: str, output_filename: str):

    src_path = Path(source_file)
    if not src_path.is_absolute():
        src_path = BASE_DIR / src_path

    if not src_path.exists():
        print(f"[ERROR] Source file not found: {src_path}")
        return

    dest_dir = Path(dest_folder)
    if not dest_dir.is_absolute():
        dest_dir = BASE_DIR / dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(output_filename)
    if not out_path.is_absolute():
        out_path = dest_dir / out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)

    sep = detect_separator(src_path)
    print(f"[INFO] Reading '{src_path.name}' (Detected separator: {repr(sep)})...")
    df = pd.read_csv(src_path, sep=sep, encoding="utf-8")

    # Strip any surrounding whitespace from headers
    df.columns = [col.strip() for col in df.columns]

    # Replace 'tweet' with 'text' if present
    if "tweet" in df.columns and "text" not in df.columns:
        print("[INFO] Found 'tweet' header; renaming to 'text'.")
        df.rename(columns={"tweet": "text"}, inplace=True)

    if "text" not in df.columns or "label" not in df.columns:
        print(
            f"[ERROR] Required columns ('text', 'label') not found. Columns found: {list(df.columns)}"
        )
        return

    # Standardize labels
    print("[INFO] Formatting labels...")
    df["label"] = df["label"].apply(standardize_label)

    # Export to JSONL
    print(f"[INFO] Writing to '{out_path}'...")
    total_rows = len(df)
    with open(out_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = {
                "text": str(row["text"]) if pd.notna(row["text"]) else "",
                "label": row["label"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("=" * 60)
    print(f"[SUCCESS] Converted {total_rows:,} rows -> {out_path}")
    print("=" * 60)


def main():
    convert_file(
        source_file=SOURCE_FILE,
        dest_folder=DESTINATION_FOLDER,
        output_filename=OUTPUT_FILENAME,
    )


if __name__ == "__main__":
    main()
