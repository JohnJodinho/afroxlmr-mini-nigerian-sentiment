from collections import defaultdict
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

OTHERS_DIR = BASE_DIR / "data" / "postprocessing" / "others"
WHATSAPP_DIR = BASE_DIR / "data" / "postprocessing" / "whatsapp"

KNOWN_LANGUAGES = ["english", "hausa", "ibo", "yoruba", "pidgin", "mixed"]
# ==============================================================================


def count_lines_in_file(file_path: Path) -> int:
    """Counts valid non-empty lines in a JSONL file."""
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def parse_language_and_split(filename: str):
    """Extracts language and split (train/dev/test) from filename."""
    name_lower = filename.lower()

    lang = "other"
    for kl in KNOWN_LANGUAGES:
        if (
            name_lower.startswith(kl)
            or f"_{kl}" in name_lower
            or f"{kl}_" in name_lower
        ):
            lang = kl
            break

    if "train" in name_lower:
        split = "train"
    elif "dev" in name_lower or "val" in name_lower:
        split = "dev"
    elif "test" in name_lower:
        split = "test"
    else:
        split = "unknown"

    return lang, split


def analyze_others(others_dir: Path):
    print("\n" + "=" * 90)
    print(" 1. DATASET BREAKDOWN: data/postprocessing/others")
    print("=" * 90)

    if not others_dir.exists():
        print(f"[ERROR] Directory not found: {others_dir}")
        return

    files = sorted(list(others_dir.glob("*.jsonl")))
    if not files:
        print(f"[INFO] No .jsonl files found in {others_dir}")
        return

    lang_split_counts = defaultdict(
        lambda: {"train": 0, "dev": 0, "test": 0, "unknown": 0}
    )
    file_details = []
    total_others = 0

    for file_path in files:
        count = count_lines_in_file(file_path)
        lang, split = parse_language_and_split(file_path.name)
        lang_split_counts[lang][split] += count
        total_others += count
        file_details.append((file_path.name, lang, split, count))

    print("\n--- File-by-File Breakdown ---")
    print(f"{'Filename':<48} | {'Language':<10} | {'Split':<6} | {'Count':>10}")
    print("-" * 82)
    for fname, lang, split, count in file_details:
        print(
            f"{fname:<48} | {lang.capitalize():<10} | {split.upper():<6} | {count:>10,}"
        )
    print("-" * 82)
    print(f"{'TOTAL SAMPLES IN OTHERS':<68} | {total_others:>10,}\n")

    print("--- Language & Split Aggregated Summary ---")
    header = f"{'Language':<12} | {'Train':>18} | {'Dev':>18} | {'Test':>18} | {'Total':>12} | {'% of Dataset':>12}"
    print(header)
    print("-" * len(header))

    split_totals = {"train": 0, "dev": 0, "test": 0}

    for lang in sorted(lang_split_counts.keys()):
        splits = lang_split_counts[lang]
        lang_total = (
            splits["train"] + splits["dev"] + splits["test"] + splits["unknown"]
        )
        if lang_total == 0:
            continue

        split_totals["train"] += splits["train"]
        split_totals["dev"] += splits["dev"]
        split_totals["test"] += splits["test"]

        pct_dataset = (lang_total / total_others * 100) if total_others > 0 else 0
        train_pct = (splits["train"] / lang_total * 100) if lang_total > 0 else 0
        dev_pct = (splits["dev"] / lang_total * 100) if lang_total > 0 else 0
        test_pct = (splits["test"] / lang_total * 100) if lang_total > 0 else 0

        train_str = f"{splits['train']:,} ({train_pct:5.1f}%)"
        dev_str = f"{splits['dev']:,} ({dev_pct:5.1f}%)"
        test_str = f"{splits['test']:,} ({test_pct:5.1f}%)"

        print(
            f"{lang.capitalize():<12} | {train_str:>18} | {dev_str:>18} | {test_str:>18} | {lang_total:>12,} | {pct_dataset:11.2f}%"
        )

    print("-" * len(header))
    all_train_pct = (
        (split_totals["train"] / total_others * 100) if total_others > 0 else 0
    )
    all_dev_pct = (split_totals["dev"] / total_others * 100) if total_others > 0 else 0
    all_test_pct = (
        (split_totals["test"] / total_others * 100) if total_others > 0 else 0
    )

    tot_train_str = f"{split_totals['train']:,} ({all_train_pct:5.1f}%)"
    tot_dev_str = f"{split_totals['dev']:,} ({all_dev_pct:5.1f}%)"
    tot_test_str = f"{split_totals['test']:,} ({all_test_pct:5.1f}%)"

    print(
        f"{'OVERALL':<12} | {tot_train_str:>18} | {tot_dev_str:>18} | {tot_test_str:>18} | {total_others:>12,} | {'100.00%':>12}"
    )
    print("=" * 90)

    return total_others


def analyze_whatsapp(whatsapp_dir: Path):
    print("\n" + "=" * 90)
    print(" 2. WHATSAPP DATASET BREAKDOWN: data/postprocessing/whatsapp")
    print("=" * 90)

    if not whatsapp_dir.exists():
        print(f"[ERROR] Directory not found: {whatsapp_dir}")
        return 0

    files = sorted(list(whatsapp_dir.glob("*.jsonl")))
    if not files:
        print(f"[INFO] No .jsonl files found in {whatsapp_dir}")
        return 0

    lang_split_counts = defaultdict(
        lambda: {"train": 0, "dev": 0, "test": 0, "unknown": 0}
    )
    file_details = []
    total_whatsapp = 0

    for file_path in files:
        count = count_lines_in_file(file_path)
        lang, split = parse_language_and_split(file_path.name)
        lang_split_counts[lang][split] += count
        total_whatsapp += count
        file_details.append((file_path.name, lang, split, count))

    print("\n--- File-by-File Breakdown ---")
    print(f"{'Filename':<48} | {'Language':<10} | {'Split':<6} | {'Count':>10}")
    print("-" * 82)
    for fname, lang, split, count in file_details:
        print(
            f"{fname:<48} | {lang.capitalize():<10} | {split.upper():<6} | {count:>10,}"
        )
    print("-" * 82)
    print(f"{'TOTAL SAMPLES IN WHATSAPP':<68} | {total_whatsapp:>10,}\n")

    print("--- Language & Split Aggregated Summary ---")
    header = f"{'Language':<12} | {'Train':>18} | {'Dev':>18} | {'Test':>18} | {'Total':>12} | {'% of Dataset':>12}"
    print(header)
    print("-" * len(header))

    split_totals = {"train": 0, "dev": 0, "test": 0}

    for lang in sorted(lang_split_counts.keys()):
        splits = lang_split_counts[lang]
        lang_total = (
            splits["train"] + splits["dev"] + splits["test"] + splits["unknown"]
        )
        if lang_total == 0:
            continue

        split_totals["train"] += splits["train"]
        split_totals["dev"] += splits["dev"]
        split_totals["test"] += splits["test"]

        pct_dataset = (lang_total / total_whatsapp * 100) if total_whatsapp > 0 else 0
        train_pct = (splits["train"] / lang_total * 100) if lang_total > 0 else 0
        dev_pct = (splits["dev"] / lang_total * 100) if lang_total > 0 else 0
        test_pct = (splits["test"] / lang_total * 100) if lang_total > 0 else 0

        train_str = f"{splits['train']:,} ({train_pct:5.1f}%)"
        dev_str = f"{splits['dev']:,} ({dev_pct:5.1f}%)"
        test_str = f"{splits['test']:,} ({test_pct:5.1f}%)"

        print(
            f"{lang.capitalize():<12} | {train_str:>18} | {dev_str:>18} | {test_str:>18} | {lang_total:>12,} | {pct_dataset:11.2f}%"
        )

    print("-" * len(header))
    all_train_pct = (
        (split_totals["train"] / total_whatsapp * 100) if total_whatsapp > 0 else 0
    )
    all_dev_pct = (
        (split_totals["dev"] / total_whatsapp * 100) if total_whatsapp > 0 else 0
    )
    all_test_pct = (
        (split_totals["test"] / total_whatsapp * 100) if total_whatsapp > 0 else 0
    )

    tot_train_str = f"{split_totals['train']:,} ({all_train_pct:5.1f}%)"
    tot_dev_str = f"{split_totals['dev']:,} ({all_dev_pct:5.1f}%)"
    tot_test_str = f"{split_totals['test']:,} ({all_test_pct:5.1f}%)"

    print(
        f"{'OVERALL':<12} | {tot_train_str:>18} | {tot_dev_str:>18} | {tot_test_str:>18} | {total_whatsapp:>12,} | {'100.00%':>12}"
    )
    print("=" * 90)

    return total_whatsapp


def main():
    total_others = analyze_others(OTHERS_DIR) or 0
    total_whatsapp = analyze_whatsapp(WHATSAPP_DIR) or 0

    grand_total = total_others + total_whatsapp
    print("\n" + "=" * 65)
    print(" 3. GRAND TOTAL SUMMARY")
    print("=" * 65)
    print(
        f"  - Others Dataset    : {total_others:>10,} samples ({(total_others / grand_total * 100) if grand_total else 0:.2f}%)"
    )
    print(
        f"  - WhatsApp Dataset  : {total_whatsapp:>10,} samples ({(total_whatsapp / grand_total * 100) if grand_total else 0:.2f}%)"
    )
    print("  " + "-" * 40)
    print(f"  - Grand Total       : {grand_total:>10,} samples (100.00%)")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
