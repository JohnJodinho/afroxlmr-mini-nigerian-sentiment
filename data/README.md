# 📊 Data Preparation & Preprocessing Pipeline

This directory contains the end-to-end data acquisition, standardization, text sanitization, splitting, and audit scripts for the **SentimentScope: Afro-XLMR-Mini** project.

---

## 📚 Dataset Sources & Provenance

### 1. Public Multilingual Dataset (`data/postprocessing/others`)
The public training corpus combines two curated benchmark sentiment datasets:
- **[Masakhane AfriSenti Dataset](https://huggingface.co/datasets/masakhane/afrisenti/tree/main/data)**:
  - Language directories ingested: Yoruba (`yor`), Igbo (`ibo`), Nigerian Pidgin (`pcm`), Nigerian English (`eng`), and Hausa (`hau`).
  - Provides authentic African social media sentiment expressions with nuances, local slang, and idioms.
- **[Cardiff NLP TweetEval Sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval/tree/main/sentiment)**:
  - Ingested training, validation, and test splits to augment general English social media sentiment coverage.

### 2. Conversational WhatsApp Dataset (`data/postprocessing/whatsapp`)
- **Origin**: Private, strictly consented, and fully anonymized conversational text collected directly from WhatsApp users across Nigeria.
- **Modality**: Captures real-world conversational chat dynamics, code-switching (`en-pcm`), informal spelling, contractions, emojis, and shorthand.
- **Privacy & Security**: Tracked on GitHub via `.gitkeep` for directory structure preservation, while all actual data files remain excluded via `.gitignore`.

---

## 📁 Directory Structure

```tree
data/
├── postprocessing/
│   ├── others/                 # Cleaned, standardized, language-tagged public datasets (AfriSenti + TweetEval)
│   │   ├── english_train.jsonl
│   │   ├── english_dev.jsonl
│   │   ├── english_test.jsonl
│   │   ├── hausa_train.jsonl
│   │   ├── hausa_dev.jsonl
│   │   ├── hausa_test.jsonl
│   │   ├── ibo_train.jsonl
│   │   ├── ibo_dev.jsonl
│   │   ├── ibo_test.jsonl
│   │   ├── pidgin_train.jsonl
│   │   ├── pidgin_dev.jsonl
│   │   ├── pidgin_test.jsonl
│   │   ├── yoruba_train.jsonl
│   │   ├── yoruba_dev.jsonl
│   │   └── yoruba_test.jsonl
│   └── whatsapp/               # Private WhatsApp dataset (tracked via .gitkeep, data excluded)
│       └── .gitkeep
├── preprocessing/              # Raw downloads and intermediate CSV/TSV/Parquet sources
│   ├── english/
│   ├── hausa/
│   ├── ibo/
│   ├── pidgin/
│   └── yoruba/
├── add_language_field.py       # Adds ISO/canonical language code to JSONL records
├── clean_text_jsonl.py         # URL & @mention anonymization pipeline
├── convert_tags_to_label.py    # Converts one-hot dictionary tags to numeric labels (0, 1, 2)
├── convert_to_jsonl.py         # Robust CSV/TSV to JSONL converter with schema validation
├── count_samples.py            # Dataset distribution auditor & percentage reporter
├── get_data.py                 # Remote dataset fetcher from Hugging Face (AfriSenti)
├── parquet_to_csv.py           # Parquet extraction utility
└── split_whatsapp_data.py      # Stratified 80/10/10 split generator for WhatsApp domain data
```

---

## 🔄 Data Pipeline Architecture & Step-by-Step Flow

```mermaid
flowchart TD
    A["Raw Sources<br/>(Masakhane AfriSenti + Cardiff NLP TweetEval + WhatsApp)"] --> B["1. Ingestion & Conversion<br/>get_data.py / convert_to_jsonl.py"]
    B --> C["2. Tag & Label Standardization<br/>convert_tags_to_label.py<br/>0: Negative | 1: Neutral | 2: Positive"]
    C --> D["3. Text Sanitization & Privacy Anonymization<br/>clean_text_jsonl.py<br/>URLs &rarr; [URL], @mentions &rarr; [USER]"]
    D --> E["4. WhatsApp Stratified Splitting<br/>split_whatsapp_data.py<br/>80% Train | 10% Dev | 10% Test"]
    E --> F["5. Language Code Tagging<br/>add_language_field.py<br/>en, ha, ig, yo, pcm, en-pcm"]
    F --> G["6. Dataset Audit & Verification<br/>count_samples.py"]
```

---

## 🛠️ Script Reference & Usage

### 1. Remote Data Acquisition (`get_data.py`)
Downloads raw language splits from the Masakhane AfriSenti repository on Hugging Face using `HF_READ_TOKEN` from `.env`.
```bash
python data/get_data.py
```

### 2. Format Normalization (`convert_to_jsonl.py` & `parquet_to_csv.py`)
- Automatically identifies TSV/CSV encoding and delimiters.
- Normalizes column names (e.g., `tweet` &rarr; `text`).
- Converts text labels (`"positive"`, `"neutral"`, `"negative"`) to numeric format (`2`, `1`, `0`).
```bash
python data/convert_to_jsonl.py
```

### 3. One-Hot Tags to Numeric Labels (`convert_tags_to_label.py`)
Converts legacy dictionary representations:
```json
// Input:
{"text": "Sample text", "tags": {"positive": 1, "negative": 0, "neutral": 0}}
// Output:
{"text": "Sample text", "label": 2}
```

### 4. Text Cleaning & Privacy Anonymization (`clean_text_jsonl.py`)
In-place stream sanitization across all `.jsonl` files:
- **URLs**: `http://`, `https://`, `www.*` &rarr; `[URL]`
- **User Mentions**: `@username` &rarr; `[USER]`
- **Deduplication**: Consecutive `[USER] [USER]` &rarr; `[USER]`
- **Whitespace**: Normalizes redundant whitespace while preserving punctuation, emojis, and hashtags.
```bash
python data/clean_text_jsonl.py
```

### 5. Stratified WhatsApp Data Splitting (`split_whatsapp_data.py`)
Performs a reproducible, label-stratified 80/10/10 split on WhatsApp conversation files:
- **Train (80%)**: 847 samples across English, Pidgin, and Code-Mixed (`en-pcm`).
- **Dev (10%)**: 106 samples used for checkpoint selection in Stage 2 fine-tuning.
- **Test (10%)**: 105 strictly held-out samples for final domain evaluation.
```bash
python data/split_whatsapp_data.py
```

### 6. Language Code Injection (`add_language_field.py`)
Appends canonical language metadata based on filenames:
```json
{"text": "...", "label": 2, "language": "en"}
```
- Mapping: `en` (English), `ha` (Hausa), `ig` (Igbo), `yo` (Yoruba), `pcm` (Nigerian Pidgin), `en-pcm` (Mixed).
```bash
python data/add_language_field.py
```

### 7. Dataset Auditor & Distribution Report (`count_samples.py`)
Audits all datasets across folders, outputting structured statistics, file-by-file counts, and aggregated percentage breakdowns.
```bash
python data/count_samples.py
```

---

## 📈 Standard Label Taxonomy

| Class Label | Sentiment Category | Description & Example Context |
| :---: | :---: | :--- |
| `0` | **Negative** | Dissatisfaction, complaints, anger, insults, sorrow |
| `1` | **Neutral** | Factual statements, informational updates, general inquiries |
| `2` | **Positive** | Appreciation, excitement, happiness, praise, gratitude |
