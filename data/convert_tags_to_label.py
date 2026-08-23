import json
import os
import tempfile
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

JSONL_FILES = [
    "data/postprocessing/whatsapp/mixed.jsonl",
    "data/postprocessing/whatsapp/english.jsonl",
    "data/postprocessing/whatsapp/pidgin.jsonl",
]


LABEL_MAPPING = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
# ==============================================================================


def convert_tags_to_label(tags: dict) -> int:
    """Converts tags dict {'positive': 1, 'negative': 0, 'neutral': 0} to numeric label."""
    for tag_name, is_active in tags.items():
        if is_active == 1:
            return LABEL_MAPPING.get(tag_name.lower())

    max_tag = max(tags, key=tags.get)
    return LABEL_MAPPING.get(max_tag.lower())


def process_jsonl_file(file_rel_path: str):
    """Processes a single JSONL file and updates it in place."""
    file_path = Path(file_rel_path)
    if not file_path.is_absolute():
        file_path = BASE_DIR / file_path

    if not file_path.exists():
        print(f"[ERROR] File not found: {file_path}")
        return

    print(
        f"[PROCESSING] {file_path.relative_to(BASE_DIR) if BASE_DIR in file_path.parents else file_path}..."
    )

    # Use a temp file for safe in-place modification
    temp_dir = file_path.parent
    converted_count = 0
    total_lines = 0

    with (
        open(file_path, "r", encoding="utf-8") as infile,
        tempfile.NamedTemporaryFile(
            "w", dir=temp_dir, delete=False, encoding="utf-8"
        ) as outfile,
    ):
        temp_file_path = Path(outfile.name)

        for line_num, line in enumerate(infile, start=1):
            line = line.strip()
            if not line:
                continue

            total_lines += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [WARN] Line {line_num} is not valid JSON. Keeping original.")
                outfile.write(line + "\n")
                continue

            if "tags" in data and isinstance(data["tags"], dict):
                label_val = convert_tags_to_label(data["tags"])
                formatted_item = {"text": data.get("text", ""), "label": label_val}

                for k, v in data.items():
                    if k not in ("tags", "text", "label"):
                        formatted_item[k] = v

                outfile.write(json.dumps(formatted_item, ensure_ascii=False) + "\n")
                converted_count += 1
            else:
                outfile.write(json.dumps(data, ensure_ascii=False) + "\n")

    temp_file_path.replace(file_path)
    print(f"[COMPLETED] {converted_count}/{total_lines} lines updated in place.\n")


def main():
    print("=" * 60)
    print("JSONL TAGS TO NUMERIC LABEL CONVERTER")
    print("0: negative | 1: neutral | 2: positive")
    print("=" * 60)

    if not JSONL_FILES:
        print("[INFO] No files specified in JSONL_FILES list.")
        return

    for file_path in JSONL_FILES:
        process_jsonl_file(file_path)

    print("=" * 60)
    print("[ALL DONE] Finished processing files.")


if __name__ == "__main__":
    main()
