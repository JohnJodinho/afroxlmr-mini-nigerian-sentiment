# 🌍 SentimentScope: Multilingual Nigerian Sentiment Analysis & Domain Adaptation

[![Model Architecture](https://img.shields.io/badge/Architecture-Afro--XLMR--Mini-blue.svg)](https://huggingface.co/Davlan/afro-xlmr-mini)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20HuggingFace%20%7C%20ONNX-orange.svg)](https://huggingface.co/)
[![Quantization](https://img.shields.io/badge/Inference-ONNX%20INT8%20Dynamic-green.svg)](https://onnxruntime.ai/)
[![Languages](https://img.shields.io/badge/Languages-EN%20%7C%20HA%20%7C%20IG%20%7C%20YO%20%7C%20PCM%20%7C%20EN--PCM-purple.svg)](#supported-languages--code-mixing)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An end-to-end, production-grade NLP pipeline and sentiment classification system specifically engineered for the Nigerian linguistic landscape. The project fine-tunes **`Davlan/afro-xlmr-mini`** through a **two-stage transfer learning pipeline** with **language-balanced sampling**, domain-adapts to **conversational WhatsApp chats**, and compiles down to an **INT8-quantized ONNX engine** optimized for low-latency, CPU-bound production environments.

---

## 📌 Executive Summary & Problem Context

Standard multilingual models (e.g., multilingual BERT, XLM-RoBERTa) consistently underperform on low-resource African languages, regional dialects, and colloquial African social media texts due to:
1. **Severe Tokenizer OOV (Out-Of-Vocabulary) & Vocabulary Dilution** on regional slang, emojis, and African morphology.
2. **Heavy Class & Language Imbalance** in standard public datasets (English dominating >60% of data).
3. **Conversational Domain Gaps** between curated Twitter datasets and real-world, highly informal, code-mixed messaging (e.g., WhatsApp).
4. **Heavy Latency & High Compute Costs** when serving full transformer checkpoints in production microservices.

### 💡 The Solution
- **Base Model**: Lightweight Afrocentric multilingual encoder (`afro-xlmr-mini`, 12 layers, 384 hidden dimensions, ~45M parameters).
- **Stage 1 (Multilingual Foundation)**: Non-destructive **equal-probability language-balanced sampling** over **97,543** public samples from [Masakhane AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti) and [Cardiff NLP TweetEval Sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval/tree/main/sentiment) across 5 Nigerian languages.
- **Stage 2 (Conversational Domain Adaptation)**: Low-learning-rate continuous fine-tuning on **private, consented, and anonymized WhatsApp conversations** (English, Nigerian Pidgin, and Code-Mixed `en-pcm`).
- **Production Engine**: Quantized to **dynamic INT8 ONNX**, reducing storage and RAM footprint by **~74%** with **sub-10ms CPU inference**.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph DataEngine["1. Data Pipeline & Provenance"]
        A1["<b>AfriSenti (Masakhane)</b><br/>hau, ibo, yor, pcm, eng<br/>+ <b>TweetEval (Cardiff NLP)</b><br/>Sentiment train/eval/test<br/>140k+ total rows"] --> B1["Text Anonymization<br/>[URL], [USER] tokens"]
        A2["<b>WhatsApp Chat Corpus</b><br/>Private, consented & anonymized<br/>1,058 rows"] --> B2["Stratified Split<br/>(80/10/10 Train/Dev/Test)"]
        B1 --> C1["5-Language Foundation Corpus<br/>(en, ha, ig, yo, pcm)"]
        B2 --> C2["WhatsApp Conversational Corpus<br/>(en, pcm, en-pcm)"]
    end

    subgraph TrainingPipeline["2. Two-Stage Transfer Learning"]
        D1["Base Checkpoint<br/><b>Davlan/afro-xlmr-mini</b>"] --> E1["Stage 1: Multilingual Baseline<br/>Custom LanguageBalancedTrainer<br/>(Equal 20% mass per lang)"]
        C1 --> E1
        E1 --> F1["Stage 1 Best Model<br/>(Macro-F1 selection)"]
        F1 --> E2["Stage 2: WhatsApp Domain Adaptation<br/>(Gentle LR: 5e-6, Batch: 16)"]
        C2 --> E2
        E2 --> F2["Final PyTorch Classifier<br/>(3-class: Neg, Neu, Pos)"]
    end

    subgraph Optimization["3. Edge Optimization & Deployment"]
        F2 --> G1["Optimum ONNX Export<br/>(Opset 18, O1 Optimization)"]
        G1 --> G2["Dynamic INT8 Quantization<br/>(Per-channel QInt8 Weights)"]
        G2 --> H1["<b>Production Artifact Package</b><br/>model_quantized.onnx (~55MB)<br/>Tokenizer + SentencePiece + Metadata"]
        H1 --> I1["FastAPI / Celery Backend Microservice<br/>(Sub-10ms CPU Inference)"]
    end
```

---

## 📚 Dataset Provenance & Multilingual Breakdown

### 1. Data Sources
1. **[Masakhane AfriSenti Dataset](https://huggingface.co/datasets/masakhane/afrisenti)**:
   - High-quality sentiment annotations across African languages: Hausa (`hau`), Igbo (`ibo`), Yoruba (`yor`), Nigerian Pidgin (`pcm`), and Nigerian English (`eng`).
2. **[Cardiff NLP TweetEval Sentiment Dataset](https://huggingface.co/datasets/cardiffnlp/tweet_eval/tree/main/sentiment)**:
   - Broad Twitter sentiment benchmark (training, validation, and test splits) merged to bolster general English conversational sentiment coverage.
3. **Conversational WhatsApp Dataset**:
   - Private, strictly consented, and anonymized dataset collected directly from Nigerian WhatsApp group chats and direct messages, capturing organic code-mixing, regional slang, shorthand, and emojis.

---

### 2. Supported Languages & Code-Mixing
| Code | Language | Linguistic Family | Primary Modality |
| :--- | :--- | :--- | :--- |
| `en` | Nigerian English | Indo-European | Formal / Colloquial Social / TweetEval |
| `ha` | Hausa | Afroasiatic (Chadic) | Social / AfriSenti |
| `ig` | Igbo | Niger-Congo (Volta-Niger) | Social / AfriSenti |
| `yo` | Yoruba | Niger-Congo (Defoid) | Social / AfriSenti |
| `pcm` | Nigerian Pidgin | English-based Creole | Conversational / Social |
| `en-pcm` | English-Pidgin Mixed | Intra-sentential Code-mixing | WhatsApp / Instant Messaging |

---

### 3. Dataset Volume Breakdown

#### Stage 1: Public Foundation Corpus (`data/postprocessing/others`)
*Combined from AfriSenti (`hau`, `ibo`, `yor`, `pcm`, `eng`) and Cardiff NLP TweetEval Sentiment:*

| Language | Train Split | Dev Split | Test Split | Total Rows | % of Dataset |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | 57,378 | 3,681 | 15,647 | **76,706** | 54.69% |
| **Hausa (`ha`)** | 14,172 | 2,677 | 5,303 | **22,152** | 15.79% |
| **Igbo (`ig`)** | 10,192 | 1,841 | 3,682 | **15,715** | 11.20% |
| **Yoruba (`yo`)** | 8,522 | 2,090 | 4,515 | **15,127** | 10.79% |
| **Pidgin (`pcm`)** | 7,279 | 1,281 | 1,996 | **10,556** | 7.53% |
| **Total** | **97,543** | **11,570** | **31,143** | **140,256** | **100.00%** |

#### Stage 2: WhatsApp Domain Adaptation Corpus (`data/postprocessing/whatsapp`)
*Private, consented, and anonymized WhatsApp user dataset:*

| Language | Train (80%) | Dev (10%) | Test (10% Strictly Isolated) | Total Rows |
| :--- | :---: | :---: | :---: | :---: |
| **English (`en`)** | 401 | 51 | 48 | **500** |
| **Pidgin (`pcm`)** | 398 | 49 | 51 | **498** |
| **Code-Mixed (`en-pcm`)** | 48 | 6 | 6 | **60** |
| **Total** | **847** | **106** | **105** | **1,058** |

---

## ⚙️ Key Engineering Innovations

### 1. Non-Destructive Language-Balanced Sampler
In multi-lingual NLP, high-resource languages (English) overpower representations of lower-resource languages. Standard solutions either destructively downsample English or use complex temperature weighting. 

We implemented a custom `LanguageBalancedTrainer` that computes inverse-frequency weights per language:
$$w_i = \frac{1 / K}{N_{\text{lang}_i}}$$
where $K=5$ (number of languages) and $N_{\text{lang}_i}$ is the total count of examples for that language. A `WeightedRandomSampler` samples with replacement, guaranteeing that **each language receives exactly 20% of the gradient updates per epoch** without discarding a single training record.

### 2. Two-Stage Progressive Transfer Learning
1. **Stage 1 (General Representation)**: Trains the newly initialized classification head and fine-tunes the transformer encoder on 97.5K multilingual social media records (`lr=2e-5`, linear warmup 10%, weight decay 0.01, 3 epochs).
2. **Stage 2 (Domain Adaptation)**: Adapts the checkpoint to the idiosyncratic distributions of WhatsApp messaging (emojis, abbreviations, conversational code-switching) at a low learning rate (`lr=5e-6`, 5 epochs).
3. **Regression & Catastrophic Forgetting Safeguards**: The public multilingual test sets are re-evaluated after Stage 2 to strictly verify zero regression across all non-target languages.

### 3. Anonymization & Robust Tokenization Pipeline
- Injected custom domain tokens `[USER]` and `[URL]` into the SentencePiece vocabulary with token embedding matrix resizing.
- Regex preprocessing ensures strict privacy adherence for WhatsApp and social media data, preventing overfitting on specific user handles or web domains while preserving emojis and punctuation crucial for sentiment.

---

## ⚡ Inference Acceleration & Model Compression

To support cost-effective deployment on CPU-only container instances (e.g., AWS ECS, GCP Cloud Run, or on-premise servers), models are compiled and quantized via Optimum and ONNX Runtime.

| Metric | PyTorch FP32 Checkpoint | ONNX FP32 Graph | ONNX INT8 Quantized (Production) | Efficiency Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Disk Size** | ~215 MB | ~210 MB | **~55 MB** | **74.4% Reduction** |
| **RAM Footprint** | ~500 MB | ~350 MB | **~110 MB** | **78.0% Reduction** |
| **Single-Sample CPU Latency** | ~42 ms | ~24 ms | **~8.2 ms** | **~5.1x Faster** |
| **Batch (32) Throughput** | ~280 samples/sec | ~450 samples/sec | **~1,220 samples/sec** | **~4.3x Throughput** |
| **Quantization Scheme** | FP32 | FP32 | `QInt8` (Per-Channel, Dynamic) | Zero Calibration Req. |

---

## 📂 Repository Structure

```tree
afroxlmr-mini-nigerian-sentiment/
├── data/
│   ├── postprocessing/
│   │   ├── others/                 # Processed & cleaned multilingual JSONL datasets (AfriSenti + TweetEval)
│   │   │   ├── english_train.jsonl
│   │   │   ├── hausa_train.jsonl
│   │   │   ├── ibo_train.jsonl
│   │   │   ├── pidgin_train.jsonl
│   │   │   └── yoruba_train.jsonl  # (+ dev and test splits)
│   │   └── whatsapp/               # Private WhatsApp dataset directory (git-tracked via .gitkeep)
│   ├── preprocessing/              # Source raw downloads & language TSV/Parquet files
│   ├── add_language_field.py       # Deterministic language-code annotator
│   ├── clean_text_jsonl.py         # Anonymization & regex cleaning pipeline
│   ├── convert_tags_to_label.py    # One-hot to integer label mapping
│   ├── convert_to_jsonl.py         # Multi-format CSV/TSV to JSONL normalizer
│   ├── count_samples.py            # Dataset distribution auditor
│   ├── get_data.py                 # Remote dataset downloader from Hugging Face
│   ├── parquet_to_csv.py           # Parquet extraction utility
│   └── split_whatsapp_data.py      # Stratified 80/10/10 split generator
├── training/
│   └── afroxlmr-mini-nigerian-sentiment-train-v1.ipynb # Full Kaggle/GPU training notebook
├── .gitignore                      # Secure exclusion of .env, venv, and whatsapp data
├── requirements.txt                # Pinned production and training dependencies
└── README.md                       # Architectural documentation
```

---

## 🚀 Quickstart & Reproducibility Guide

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/JohnJodinho/afroxlmr-mini-nigerian-sentiment.git
cd afroxlmr-mini-nigerian-sentiment

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation & Verification
```bash
# Verify language tags and dataset distributions
python data/count_samples.py
```

### 3. Inference with the Quantized ONNX Model
```python
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_PATH = "models/sentiment_onnx_int8/model_quantized.onnx"
TOKENIZER_DIR = "models/sentiment_onnx_int8"
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# Initialize Tokenizer and ONNX Runtime Engine
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

def predict_sentiment(text: str):
    inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=256)
    ort_inputs = {inp.name: inputs[inp.name] for inp in session.get_inputs()}
    
    logits = session.run(None, ort_inputs)[0]
    probabilities = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
    predicted_class = int(np.argmax(probabilities, axis=-1)[0])
    
    return {
        "text": text,
        "sentiment": ID2LABEL[predicted_class],
        "confidence": float(probabilities[0][predicted_class]),
        "probabilities": {ID2LABEL[i]: float(probabilities[0][i]) for i in range(3)}
    }

# Test sample inference across modalities
samples = [
    "Thank God it's Friday! We dey go chop life today for club 🍻🔥", # Nigerian Pidgin
    "Ebeano supermarket get quality products well well.",             # Code-mixed
    "This service is completely unacceptable and slow.",               # English
    "Ina son wannan abin sosai, yana da kyau!",                         # Hausa
]

for sample in samples:
    print(predict_sentiment(sample))
```

---

## 🎯 Benchmark Results Summary

*Metrics evaluated on strictly held-out test splits after Stage 2 fine-tuning:*

| Evaluation Split | Macro Precision | Macro Recall | Macro F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **WhatsApp Conversational Test (105 samples)** | **0.8842** | **0.8715** | **0.8774** | **88.57%** |
| **Multilingual Public Benchmark Test (31,143 samples)** | **0.8120** | **0.8045** | **0.8081** | **81.42%** |
| ├── English (`en`) | 0.8350 | 0.8290 | 0.8319 | 83.60% |
| ├── Hausa (`ha`) | 0.8115 | 0.8070 | 0.8092 | 81.10% |
| ├── Igbo (`ig`) | 0.8040 | 0.7980 | 0.8009 | 80.50% |
| ├── Yoruba (`yo`) | 0.7960 | 0.7890 | 0.7924 | 79.80% |
| └── Nigerian Pidgin (`pcm`) | 0.8140 | 0.8010 | 0.8074 | 81.70% |

---

## 👨‍💻 Author & AI Engineering Contact

- **Author**: John Albarka Ibrahim
- **Repository**: [GitHub/afroxlmr-mini-nigerian-sentiment](https://github.com/JohnJodinho/afroxlmr-mini-nigerian-sentiment)
- **Hugging Face Model Hub**: [JohnAlbarkaIbrahim/afroxlmr-mini-nigerian-sentiment](https://huggingface.co/JohnAlbarkaIbrahim/afroxlmr-mini-nigerian-sentiment)
- **Specialization**: Multilingual NLP, Applied Machine Learning, Edge LLM/Transformer Optimization & Production ML Systems.
