import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

LANGUAGES = {
    "ibo": "ibo",
    "yor": "yoruba",
    "hau": "hausa",
    "eng": "english",
    "pcm": "pidgin",
}


def main():

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    env_path = project_root / ".env"
    lang = "pcm"

    load_dotenv(dotenv_path=env_path)
    hf_token = os.getenv("HF_READ_TOKEN")

    if not hf_token:
        print(
            "[WARNING] HF_READ_TOKEN not found in .env. Attempting public download if available..."
        )
    else:
        print("[INFO] HF_READ_TOKEN loaded successfully.")

    repo_id = "masakhane/afrisenti"
    repo_type = "dataset"

    subfolder_prefix = f"data/{lang}"

    output_dir = script_dir / "preprocessing" / LANGUAGES[lang]
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Listing files from {repo_id} ({subfolder_prefix})...")
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(
        repo_id=repo_id, repo_type=repo_type, token=hf_token
    )

    files = [
        f
        for f in all_files
        if f.startswith(subfolder_prefix + "/") and not f.endswith("/")
    ]

    if not files:
        print(f"[ERROR] No files found in {repo_id} under {subfolder_prefix}/")
        return

    print(
        f"[INFO] Found {len(files)} file(s) to download: {', '.join([Path(f).name for f in files])}"
    )

    # Download each file and place directly into data/preprocessing/<language>
    for file_path in files:
        file_name = Path(file_path).name
        dest_path = output_dir / file_name
        print(f"[DOWNLOADING] {file_path} -> {dest_path}...")

        downloaded_file = hf_hub_download(
            repo_id=repo_id, filename=file_path, repo_type=repo_type, token=hf_token
        )

        shutil.copy2(downloaded_file, dest_path)
        print(f"[SAVED] {file_name} ({dest_path.stat().st_size} bytes)")

    print(f"\n[SUCCESS] All {len(files)} files downloaded into {output_dir}")


if __name__ == "__main__":
    main()
