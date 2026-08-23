import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DIRECTORIES = [
    BASE_DIR / "data" / "postprocessing" / "others",
    BASE_DIR / "data" / "postprocessing" / "whatsapp",
]

LANG_PREFIX_MAP = {
    "mixed": "en-pcm",
    "english": "en",
    "eng": "en",
    "hausa": "ha",
    "hau": "ha",
    "ibo": "ig",
    "igbo": "ig",
    "yoruba": "yo",
    "yor": "yo",
    "pidgin": "pcm",
    "pcm": "pcm",
}


def detect_language(filename: str) -> str:
    name_lower = filename.lower()
    for prefix, lang_code in LANG_PREFIX_MAP.items():
        if name_lower.startswith(prefix) or f"_{prefix}" in name_lower or f"{prefix}_" in name_lower:
            return lang_code
    raise ValueError(f"Unable to determine language for filename: {filename}")


def process_jsonl_file(file_path: Path):
    lang_code = detect_language(file_path.name)
    temp_path = file_path.with_suffix(".tmp_jsonl")
    total = 0

    with open(file_path, "r", encoding="utf-8") as infile, open(temp_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            line_str = line.strip()
            if not line_str:
                continue
            obj = json.loads(line_str)
            obj["language"] = lang_code
            outfile.write(json.dumps(obj, ensure_ascii=False) + "\n")
            total += 1

    temp_path.replace(file_path)
    print(f"Updated {file_path.name} ({lang_code}) -> {total:,} records")


def main():
    for directory in DIRECTORIES:
        if not directory.exists():
            continue
        print(f"\nProcessing directory: {directory.relative_to(BASE_DIR)}")
        files = sorted(directory.glob("*.jsonl"))
        for file_path in files:
            process_jsonl_file(file_path)


if __name__ == "__main__":
    main()
