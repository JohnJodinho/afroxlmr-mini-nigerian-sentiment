import json
import random
from collections import defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


WHATSAPP_DIR = BASE_DIR / "data" / "postprocessing" / "whatsapp"

TRAIN_RATIO = 0.80
DEV_RATIO = 0.10
TEST_RATIO = 0.10

# Reproducibility seed
RANDOM_SEED = 42

# Delete original unsplit file after successful split
DELETE_ORIGINAL = True

STRATIFIED = True


def split_data(
    records: list,
    train_ratio: float,
    dev_ratio: float,
    seed: int = 42,
    stratified: bool = True,
):
    """Splits records into train, dev, and test sets."""
    rng = random.Random(seed)

    if not stratified:
        shuffled = records.copy()
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        n_train = int(round(n_total * train_ratio))
        n_dev = int(round(n_total * dev_ratio))

        train = shuffled[:n_train]
        dev = shuffled[n_train : n_train + n_dev]
        test = shuffled[n_train + n_dev :]
        return train, dev, test

    # Stratified split by label
    by_label = defaultdict(list)
    for r in records:
        by_label[r.get("label", "unknown")].append(r)

    train_set, dev_set, test_set = [], [], []

    for label, group in by_label.items():
        rng.shuffle(group)
        n_group = len(group)
        n_train = int(round(n_group * train_ratio))
        n_dev = int(round(n_group * dev_ratio))

        # Ensure all records are accounted for
        train_set.extend(group[:n_train])
        dev_set.extend(group[n_train : n_train + n_dev])
        test_set.extend(group[n_train + n_dev :])

    # Shuffle the final combined splits
    rng.shuffle(train_set)
    rng.shuffle(dev_set)
    rng.shuffle(test_set)

    return train_set, dev_set, test_set


def write_jsonl(file_path: Path, data: list):
    """Writes list of dicts to JSONL file with UTF-8 encoding."""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def process_file(file_path: Path):
    """Reads a jsonl file, splits it into train/dev/test, and optionally removes the original."""
    stem = file_path.stem
    print(f"[PROCESSING] {file_path.name}...")

    # Read records
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                try:
                    records.append(json.loads(line_str))
                except json.JSONDecodeError:
                    continue

    total_count = len(records)
    if total_count == 0:
        print(f"  [WARN] {file_path.name} is empty. Skipping.")
        return

    train, dev, test = split_data(
        records,
        train_ratio=TRAIN_RATIO,
        dev_ratio=DEV_RATIO,
        seed=RANDOM_SEED,
        stratified=STRATIFIED,
    )

    parent_dir = file_path.parent
    train_file = parent_dir / f"{stem}_train.jsonl"
    dev_file = parent_dir / f"{stem}_dev.jsonl"
    test_file = parent_dir / f"{stem}_test.jsonl"

    write_jsonl(train_file, train)
    write_jsonl(dev_file, dev)
    write_jsonl(test_file, test)

    print(
        f"  -> Created: {train_file.name} ({len(train):,} samples, {len(train) / total_count * 100:.1f}%)"
    )
    print(
        f"  -> Created: {dev_file.name} ({len(dev):,} samples, {len(dev) / total_count * 100:.1f}%)"
    )
    print(
        f"  -> Created: {test_file.name} ({len(test):,} samples, {len(test) / total_count * 100:.1f}%)"
    )

    if DELETE_ORIGINAL:
        file_path.unlink()
        print(f"  -> Removed original file: {file_path.name}\n")
    else:
        print()


def main():
    print("=" * 65)
    print(" SPLIT WHATSAPP DATASET (Train: 80%, Dev: 10%, Test: 10%)")
    print("=" * 65)

    if not WHATSAPP_DIR.exists():
        print(f"[ERROR] Directory not found: {WHATSAPP_DIR}")
        return

    # Target original files: e.g. english.jsonl, mixed.jsonl, pidgin.jsonl
    # Skip any that are already split (e.g. *_train.jsonl, *_dev.jsonl, *_test.jsonl)
    target_files = [
        f
        for f in sorted(WHATSAPP_DIR.glob("*.jsonl"))
        if not (
            f.stem.endswith("_train")
            or f.stem.endswith("_dev")
            or f.stem.endswith("_test")
        )
    ]

    if not target_files:
        print(f"[INFO] No unsplit .jsonl files found in {WHATSAPP_DIR}")
        return

    print(
        f"[INFO] Found {len(target_files)} file(s) to split: {', '.join(f.name for f in target_files)}\n"
    )

    for f in target_files:
        process_file(f)

    print("=" * 65)
    print("[SUCCESS] Splitting completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
