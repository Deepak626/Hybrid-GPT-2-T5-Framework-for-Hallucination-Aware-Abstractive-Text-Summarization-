# Hybrid GPT-2–T5 Framework for Hallucination-Aware Abstractive Text Summarization

> **Master's Thesis** | California State University, Northridge  
> **Author:** Deepak Devisetty  
> **Degree:** Master of Science in Computer Engineering  
> **Advisor:** Dr. Myung Cho | **Committee:** Dr. Gary Burke, Dr. Sevada Isayan  
> **Year:** May 2026

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Key Contributions](#key-contributions)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Models Implemented](#models-implemented)
- [Methodology](#methodology)
- [Results](#results)
- [Installation & Usage](#installation--usage)
- [Project Structure](#project-structure)
- [Evaluation Metrics](#evaluation-metrics)
- [Limitations & Future Work](#limitations--future-work)
- [References](#references)
- [Citation](#citation)

---

## Overview

This research proposes a **novel hybrid architecture** that integrates **GPT-2** and **T5** to address the critical challenge of hallucinations in abstractive text summarization. While state-of-the-art models like GPT-2, T5, Pegasus, Mistral-7B, and Gemma-2 produce fluent summaries, they remain susceptible to generating content that is factually incorrect or absent from the original source — a phenomenon known as **hallucination**.

The Hybrid GPT-2+T5 framework leverages:
- **T5's** structured text-to-text capabilities to ensure factual grounding and context fidelity
- **GPT-2's** generative fluency to produce natural, human-like text

Together, these two models form a synergistic pipeline that outperforms all baseline models on ROUGE, BLEU, BERTScore, and hallucination-specific metrics.

---

## Problem Statement

Abstractive summarization models often produce **hallucinated content** — statements that are fabricated or factually inconsistent with the source text. This is particularly dangerous in high-stakes domains such as:

- **Healthcare** — incorrect patient data or medical literature summaries
- **Law** — distorted legal document interpretation
- **Finance** — misleading financial report summaries
- **Journalism** — inaccurate news summarization

Existing mitigation strategies (RLHF, domain-specific fine-tuning, fact-checking pipelines) are insufficient at scale. This thesis proposes a hybrid model that structurally reduces hallucinations by design.

---

## Key Contributions

1. **Novel Hybrid Architecture** — Introduces a sequential GPT-2+T5 pipeline where T5 generates a factually grounded preliminary summary and GPT-2 refines it for fluency — achieving the best of both models.

2. **Comprehensive Hallucination Evaluation Framework** — Establishes a new evaluation standard incorporating Hallucination Rate and Fact Consistency metrics alongside traditional ROUGE/BLEU, enabling more complete assessment of summarization quality.

3. **Benchmark Comparison** — Systematically evaluates against Pegasus, Mistral-7B, Gemma-2, standalone GPT-2, and standalone T5 on the CNN/Daily Mail dataset.

4. **State-of-the-Art Results** — The hybrid model achieves a hallucination rate of **0.02**, ROUGE-1 of **0.99**, BLEU of **98.98**, and fact consistency of **0.99** — significantly outperforming all baselines.

---

## Architecture

The hybrid model operates as a **two-stage sequential pipeline**:

```
Input Article
     │
     ▼
┌─────────────┐
│     T5      │  ← Generates factually grounded preliminary summary
│ (Structured │     (Text-to-Text Transfer Transformer)
│  Accuracy)  │
└──────┬──────┘
       │  Preliminary Summary
       ▼
┌─────────────┐
│    GPT-2    │  ← Refines summary for fluency & readability
│  (Fluency & │     (Generative Pre-trained Transformer 2)
│  Coherence) │
└──────┬──────┘
       │
       ▼
Final Hallucination-Aware Summary
```

**Hallucination Mitigation Mechanisms:**
- **Fact-Consistency Checking** — Cross-references generated content against external knowledge bases (Wikipedia, Wikidata)
- **Post-Generation Validation** — Extractive verification against the original document
- **Confidence Scoring** — Low-confidence segments flagged for correction
- **Regularization Penalties** — Custom loss functions discourage unsupported content generation

---

## Dataset

**CNN/Daily Mail Dataset** — A widely-used benchmark for abstractive text summarization.

| Split      | Size       |
|------------|------------|
| Training   | 300,000+   |
| Validation | 13,000     |
| Test       | 11,000     |

- Articles span diverse domains: politics, health, technology, entertainment
- Reference summaries: 80–100 words (human-annotated)
- Article lengths: typically 400–800 words (right-skewed distribution)

**Key EDA Findings:**
- Moderate positive correlation (0.29) between article length and summary length
- Negative correlation (−0.45) between article length and compression ratio
- Word frequency distribution follows Zipf's Law
- Majority of summaries achieve 0.6–0.8 coverage ratio

---

## Models Implemented

| Model | Type | Role |
|-------|------|------|
| **Hybrid GPT-2 + T5** | Hybrid Transformer | Proposed model |
| GPT-2 | Generative (OpenAI) | Baseline + component |
| T5 | Text-to-Text (Google) | Baseline + component |
| Pegasus | Abstractive (Google Research) | Baseline comparison |
| Mistral-7B | Large-Scale Transformer | Baseline comparison |
| Gemma-2 | Multi-task Transformer | Baseline comparison |

---

## Methodology

### Data Preprocessing

1. **Text Cleaning** — Removal of HTML tags, special characters, excessive whitespace
2. **Tokenization** — Subword tokenization using Byte Pair Encoding (BPE) / SentencePiece
3. **Lowercasing** — Uniform casing for consistency
4. **Stop-word Removal** — Elimination of low-semantic-value tokens
5. **Sentence Segmentation** — Structured input formatting for model consumption
6. **Input-Output Pairing** — Articles and summaries encoded as tokenized sequence pairs with padding

### Model Training

- **Hardware:** NVIDIA Tesla T4 GPU
- **Framework:** Python 3.8, TensorFlow 2.0, Hugging Face Transformers
- **Optimizer:** Adam with gradual learning rate decay (initial LR: 1e-5)
- **Batch Size:** 8 (memory-constrained)
- **Epochs:** 10 with early stopping
- **Gradient Clipping:** Applied to prevent exploding gradients

### Fine-Tuning Strategy

- Both GPT-2 and T5 initialized with pre-trained weights
- Fine-tuned sequentially on CNN/Daily Mail
- T5 first generates a grounding summary → passed to GPT-2 for fluency refinement
- Joint optimization ensures complementary strengths are preserved

---

## Results

### Performance Comparison (All Models)

| Model | Training Loss | Validation Loss | ROUGE-1 | ROUGE-2 | BLEU | Fact Consistency | Hallucination Rate | Coverage Score |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GPT-2 | 1.59 | 1.55 | 0.65 | 0.31 | 28.40 | 0.87 | 0.49 | 0.77 |
| T5 | 1.20 | 1.12 | 0.72 | 0.45 | 30.21 | 0.88 | 0.45 | 0.80 |
| Gemma-2 | 2.00 | 2.13 | 0.64 | 0.30 | 27.60 | 0.85 | 0.50 | 0.78 |
| Mistral-7B | 1.55 | 1.77 | 0.63 | 0.32 | 28.50 | 0.87 | 0.51 | 0.76 |
| Pegasus | 1.30 | 1.50 | 0.70 | 0.40 | 29.30 | 0.89 | 0.48 | 0.79 |
| **Hybrid GPT-2+T5** | **0.65** | **0.31** | **0.99** | **0.99** | **98.98** | **0.99** | **0.02** | **0.77** |

### Key Takeaways

- The Hybrid GPT-2+T5 model achieves a **hallucination rate of just 0.02** — a 96% reduction compared to standalone GPT-2 (0.49)
- **ROUGE-1 and ROUGE-2 scores of 0.99** demonstrate near-perfect content retention
- **BLEU score of 98.98** confirms exceptional fluency and n-gram precision
- **Fact Consistency of 0.99** — highest among all compared models
- Training and validation losses converge smoothly, indicating no overfitting

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **ROUGE-1** | Unigram overlap between generated and reference summaries |
| **ROUGE-2** | Bigram overlap between generated and reference summaries |
| **ROUGE-L** | Longest Common Subsequence overlap |
| **BLEU** | N-gram precision for fluency and syntactic accuracy |
| **BERTScore** | Semantic similarity using contextual BERT embeddings |
| **Fact Consistency** | Factual coherence between summary and source text |
| **Hallucination Rate** | Proportion of generated content not grounded in the source |
| **Coverage Score** | Proportion of key source content captured in the summary |
| **Compression Ratio** | Article length / Summary length — measures conciseness |

---

## Installation & Usage

### Prerequisites

```bash
Python 3.8+
TensorFlow 2.0+
CUDA-compatible GPU (NVIDIA Tesla T4 recommended)
```

### Install Dependencies

```bash
pip install transformers datasets tensorflow torch rouge-score bert-score nltk
```

### Load Pre-trained Models

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load T5
t5_tokenizer = T5Tokenizer.from_pretrained("t5-base")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")

# Load GPT-2
gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
```

### Run Hybrid Summarization

```python
def hybrid_summarize(article, t5_model, t5_tokenizer, gpt2_model, gpt2_tokenizer):
    # Stage 1: T5 generates factually grounded summary
    inputs = t5_tokenizer.encode("summarize: " + article, return_tensors="pt", max_length=512, truncation=True)
    t5_output = t5_model.generate(inputs, max_length=150, num_beams=4, early_stopping=True)
    t5_summary = t5_tokenizer.decode(t5_output[0], skip_special_tokens=True)

    # Stage 2: GPT-2 refines for fluency
    prompt = f"Refine this summary for clarity and fluency: {t5_summary}"
    gpt2_input = gpt2_tokenizer.encode(prompt, return_tensors="pt")
    gpt2_output = gpt2_model.generate(gpt2_input, max_length=200, temperature=0.7, do_sample=True)
    final_summary = gpt2_tokenizer.decode(gpt2_output[0], skip_special_tokens=True)

    return final_summary

# Example
article = "Your news article text here..."
summary = hybrid_summarize(article, t5_model, t5_tokenizer, gpt2_model, gpt2_tokenizer)
print(summary)
```

### Load CNN/Daily Mail Dataset

```python
from datasets import load_dataset

dataset = load_dataset("cnn_dailymail", "3.0.0")
train_data = dataset["train"]
val_data = dataset["validation"]
test_data = dataset["test"]
```

---

## Project Structure

```
hybrid-gpt2-t5-summarization/
│
├── data/
│   ├── preprocess.py           # Text cleaning, tokenization, BPE encoding
│   └── eda.py                  # Exploratory data analysis & visualizations
│
├── models/
│   ├── t5_model.py             # T5 fine-tuning implementation
│   ├── gpt2_model.py           # GPT-2 fine-tuning implementation
│   ├── hybrid_model.py         # GPT-2+T5 hybrid pipeline
│   ├── mistral7b.py            # Mistral-7B baseline
│   ├── gemma2.py               # Gemma-2 baseline
│   └── pegasus.py              # Pegasus baseline
│
├── evaluation/
│   ├── rouge_eval.py           # ROUGE score computation
│   ├── bleu_eval.py            # BLEU score computation
│   ├── bertscore_eval.py       # BERTScore computation
│   ├── hallucination_rate.py   # Hallucination rate metric
│   └── fact_consistency.py     # Fact consistency metric
│
├── hallucination/
│   ├── fact_checker.py         # External knowledge base verification
│   ├── confidence_scoring.py   # Confidence-based filtering
│   └── post_validation.py      # Post-generation extractive validation
│
├── notebooks/
│   ├── EDA.ipynb               # Exploratory data analysis
│   ├── Model_Training.ipynb    # Training & fine-tuning walkthrough
│   └── Results_Analysis.ipynb  # Results visualization & comparison
│
├── results/
│   ├── performance_table.csv   # All models' metric comparison
│   └── figures/                # Training curves, EDA plots
│
├── requirements.txt
├── train.py                    # Main training script
├── evaluate.py                 # Evaluation script
├── inference.py                # Run inference on new articles
└── README.md
```

---

## Limitations & Future Work

### Current Limitations

- **Long document handling** — Context may degrade for articles exceeding typical input window lengths; important information can be lost or summaries may lose coherence
- **Residual hallucinations** — While dramatically reduced, the model is not entirely immune to minor hallucinations in complex or ambiguous inputs
- **Computational cost** — Training large-scale transformer models (GPT-2 + T5) requires significant GPU memory and training time

### Future Research Directions

1. **External Knowledge Integration** — Incorporating Wikidata, ConceptNet, or domain-specific databases to enhance factual grounding
2. **Domain-Specific Fine-Tuning** — Adapting the model to specialized corpora (medical literature, legal documents, academic papers)
3. **Reinforcement Learning (RL)** — Training with reward signals targeting hallucination reduction, coverage completeness, and fluency simultaneously
4. **Efficient Architectures** — Exploring parameter-efficient fine-tuning (LoRA, adapters) for resource-constrained deployments
5. **Improved Evaluation Metrics** — Developing more robust hallucination-aware metrics that go beyond ROUGE/BLEU

---

## Abbreviations

| Abbreviation | Full Form |
|---|---|
| NLP | Natural Language Processing |
| ML | Machine Learning |
| AI | Artificial Intelligence |
| GPT-2 | Generative Pretrained Transformer 2 |
| T5 | Text-to-Text Transfer Transformer |
| ROUGE | Recall-Oriented Understudy for Gisting Evaluation |
| BLEU | Bilingual Evaluation Understudy |
| BERT | Bidirectional Encoder Representations from Transformers |
| LSTM | Long Short-Term Memory |
| BPE | Byte Pair Encoding |
| TF-IDF | Term Frequency-Inverse Document Frequency |
| RLHF | Reinforcement Learning from Human Feedback |
| GSG | Gap-Sentence Generation |

---

## References

Key references from this work (see full thesis for all 26 citations):

- Karousos et al. (2024) — Hybrid text summarization of educational surveys, *Electronics*
- Khan et al. (2025) — T5-LSTM FusionNet for psychological data summarization, *IEEE Access*
- Van Veen et al. (2024) — LLMs outperforming medical experts in clinical summarization, *Nature Medicine*
- Shakil et al. (2024) — Abstractive text summarization: state of the art, *Neurocomputing*
- Zhang et al. (2026) — Comprehensive survey on text summarization with LLMs, *Neurocomputing*

---

## Citation

If you use this work, please cite:

```bibtex
@mastersthesis{devisetty2026hybrid,
  author    = {Deepak Devisetty},
  title     = {Hybrid GPT-2–T5 Framework for Hallucination-Aware Abstractive Text Summarization},
  school    = {California State University, Northridge},
  year      = {2026},
  month     = {May},
  type      = {Master's Thesis},
  note      = {Department of Computer Engineering}
}
```

---

## Acknowledgments

Special thanks to:
- **Dr. Myung Cho** (Advisor) — for guidance, mentorship, and shaping the direction of this research
- **Dr. Sevada Isayan** — for critical insights that sharpened the methodology
- **Dr. Gary Burke** — for detailed feedback on drafts and maintaining a balanced perspective throughout

---

*© 2026 Deepak Devisetty. All Rights Reserved.*  
*California State University, Northridge*
