import json
import os
import re
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TARGET_FOLDER = BASE_DIR / "data" / "postprocessing" / "others"


FILE_PATTERN = "*.jsonl"


def clean_text(text: str) -> str:
    """
    Anonymize URLs and @mentions in a text.

    - URLs        -> [URL]
    - @mentions   -> [USER]
    - Consecutive [USER] tokens -> a single [USER]
    - Excess whitespace is collapsed.
    - Emojis, punctuation, hashtags, slang, etc. are preserved.
    """

    text = re.sub(
        r"(?:https?://|www\.)[^\s]+",
        "[URL]",
        text,
        flags=re.IGNORECASE,
    )

    # Replace @mentions
    text = re.sub(
        r"(?<!\w)@\w+",
        "[USER]",
        text,
    )

    # Collapse consecutive [USER] tokens
    text = re.sub(
        r"(?:\[USER\]\s*)+",
        "[USER] ",
        text,
    )

    # Collapse multiple whitespace characters and trim
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_jsonl_file(file_path: Path):
    """Cleans the 'text' field of each record in a JSONL file in place."""
    print(f"[PROCESSING] {file_path.name}...")

    total_lines = 0
    modified_lines = 0
    temp_dir = file_path.parent

    with (
        open(file_path, "r", encoding="utf-8") as infile,
        tempfile.NamedTemporaryFile(
            "w", dir=temp_dir, delete=False, encoding="utf-8"
        ) as outfile,
    ):
        temp_file_path = Path(outfile.name)

        for line in infile:
            line_str = line.strip()
            if not line_str:
                continue

            total_lines += 1
            try:
                data = json.loads(line_str)
            except json.JSONDecodeError:
                outfile.write(line_str + "\n")
                continue

            if "text" in data and isinstance(data["text"], str):
                original_text = data["text"]
                cleaned = clean_text(original_text)
                if cleaned != original_text:
                    modified_lines += 1
                data["text"] = cleaned

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")

    # Replace original file with cleaned temporary file
    temp_file_path.replace(file_path)
    print(
        f"[COMPLETED] {file_path.name} -> {total_lines:,} lines processed ({modified_lines:,} modified in place).\n"
    )


def main():
    print("=" * 60)
    print("ANONYMIZE & CLEAN JSONL TEXT IN PLACE")
    print(f"Target folder: {TARGET_FOLDER}")
    print("=" * 60)

    if not TARGET_FOLDER.exists():
        print(f"[ERROR] Target folder does not exist: {TARGET_FOLDER}")
        return

    jsonl_files = sorted(list(TARGET_FOLDER.glob(FILE_PATTERN)))

    if not jsonl_files:
        print(f"[INFO] No files matching '{FILE_PATTERN}' found in {TARGET_FOLDER}")
        return

    print(f"[INFO] Found {len(jsonl_files)} JSONL file(s) to process.\n")

    for p_file in jsonl_files:
        clean_jsonl_file(p_file)

    print("=" * 60)
    print(f"[ALL DONE] Successfully cleaned all {len(jsonl_files)} file(s) in place.")
    print("=" * 60)


if __name__ == "__main__":
    main()
