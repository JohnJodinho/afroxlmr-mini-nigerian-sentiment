# Training Log

This document records the training and model-development history for `afroxlmr-mini-nigerian-sentiment`.

## v1 — Initial Production-Oriented Training Run

**Training date:** 23 August 2026  
**Base model:** `Davlan/afro-xlmr-mini`  
**Task:** 3-class sentiment classification (`negative`, `neutral`, `positive`)  
**Runtime target:** CPU-friendly production inference with ONNX Runtime and dynamic INT8 quantization

### Dataset used

#### Public multilingual foundation corpus

The processed `others` corpus contains **140,256 samples** across five Nigerian language categories:

| Language | Train | Dev | Test | Total |
|---|---:|---:|---:|---:|
| English (`en`) | 57,378 | 3,681 | 15,647 | 76,706 |
| Hausa (`ha`) | 14,172 | 2,677 | 5,303 | 22,152 |
| Igbo (`ig`) | 10,192 | 1,841 | 3,682 | 15,715 |
| Yoruba (`yo`) | 8,522 | 2,090 | 4,515 | 15,127 |
| Pidgin (`pcm`) | 7,279 | 1,281 | 1,996 | 10,556 |
| **Total** | **97,543** | **11,570** | **31,143** | **140,256** |

The training split was language-balanced during fine-tuning so that high-resource English data did not dominate optimization.

#### WhatsApp conversational corpus

A separate **1,058-sample private, consented and anonymized** WhatsApp corpus was used for conversational domain adaptation:

| Language | Train | Dev | Test |
|---|---:|---:|---:|
| English (`en`) | 401 | 51 | 48 |
| Pidgin (`pcm`) | 398 | 49 | 51 |
| English–Pidgin mixed (`en-pcm`) | 48 | 6 | 6 |
| **Total** | **847** | **106** | **105** |

The WhatsApp test split was kept isolated from training and model selection.

### Training strategy

v1 used two-stage transfer learning:

1. **Stage 1 — Multilingual foundation:** fine-tune `Davlan/afro-xlmr-mini` using the language-balanced public corpus.
2. **Stage 2 — Conversational domain adaptation:** continue fine-tuning from the Stage 1 checkpoint using the private WhatsApp corpus at a lower learning rate.
3. **Production optimization:** export the resulting classifier to ONNX and dynamically quantize it to INT8 for CPU inference.

Text preprocessing includes anonymization of user mentions and URLs while preserving sentiment-bearing signals such as emojis and punctuation.

### v1 benchmark snapshot

| Evaluation | Macro F1 | Accuracy |
|---|---:|---:|
| WhatsApp test — 105 samples | **0.8774** | **88.57%** |
| Public multilingual test — 31,143 samples | **0.8081** | **81.42%** |

Per-language public-test Macro F1:

| Language | Macro F1 |
|---|---:|
| English (`en`) | 0.8319 |
| Hausa (`ha`) | 0.8092 |
| Igbo (`ig`) | 0.8009 |
| Yoruba (`yo`) | 0.7924 |
| Pidgin (`pcm`) | 0.8074 |

These are the benchmark results recorded for v1. No additional evaluation is being performed at this point.

### Production artifact

The final v1 model is published on Hugging Face:

`JohnAlbarkaIbrahim/afroxlmr-mini-nigerian-sentiment`

The production INT8 artifact is located under:

`v1/onnx_int8/`

### Current application

The model is intended for integration into the prototype Nigerian WhatsApp sentiment application:

- Frontend: `https://github.com/JohnJodinho/whatsapp-sentiment-frontend`
- Backend: `https://github.com/JohnJodinho/whatsapp-sentiment-backend`

The application is currently a **prototype**. The model's development therefore does not end with v1 training.

## Continuous Development Plan

This project is intentionally treated as a **continuous applied ML cycle**, rather than a one-time training exercise.

```text
Train
  ↓
Evaluate
  ↓
Deploy to prototype
  ↓
Observe real-world behaviour
  ↓
Identify failure cases / distribution gaps
  ↓
Improve data and/or training strategy
  ↓
Train next version
```

Future versions will be driven primarily by what is observed in the production/prototype application. Depending on real-world results, this may involve:

- collecting additional consented examples
- improving language and code-mixing coverage
- addressing systematic sentiment failure cases
- improving WhatsApp-domain robustness
- revisiting sampling and training strategy
- expanding evaluation coverage
- retraining and publishing a new model version
- re-optimizing the production ONNX artifact when necessary

A new version should only be introduced when there is evidence that the change improves the model's practical usefulness or addresses a meaningful production failure mode.

---

## Versioning Principle

`v1` represents the first complete training → optimization → publication cycle.

Future model versions should remain reproducible and document:

- dataset composition
- preprocessing changes
- training configuration
- evaluation results
- production observations motivating the change
- model/ONNX artifacts
- known limitations

The private WhatsApp corpus itself is **not published**. Only the derived model artifacts and non-sensitive aggregate information are documented publicly.
