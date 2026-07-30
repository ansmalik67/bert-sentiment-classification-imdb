# Transformer-Based Sentiment Classification for Movie Reviews

**RMDS (7PAM2015) — Assignment 3: Large Language Models**
University of Hertfordshire, MSc Data Science with Advanced Research

## Overview

This project fine-tunes **DistilBERT** for binary sentiment classification (positive / negative) on the **IMDb Large Movie Review Dataset**, and compares it against a classical **TF-IDF + Logistic Regression** baseline. It includes a hyperparameter sweep and a qualitative error analysis of misclassified reviews.

## Results

| Model                                   | Accuracy   | Precision  | Recall     | F1         |
| --------------------------------------- | ---------- | ---------- | ---------- | ---------- |
| TF-IDF + Logistic Regression (baseline) | 88.04%     | 87.93%     | 88.18%     | 88.05%     |
| **DistilBERT (fine-tuned)**             | **91.42%** | **91.07%** | **91.84%** | **91.46%** |

Fine-tuning improved F1 by **3.4 percentage points** over the baseline.

### Hyperparameter sweep (4,000-review subset, for fast iteration)

| Learning rate | Epochs | Accuracy   | F1         |
| ------------- | ------ | ---------- | ---------- |
| 2e-5          | 2      | 88.81%     | 88.96%     |
| **5e-5**      | **2**  | **89.37%** | **89.44%** |
| 2e-5          | 3      | 89.17%     | 89.14%     |

Best config found: **lr=5e-5, 2 epochs**. Note: sweep runs use a data subset, so these numbers aren't directly comparable in absolute terms to the full-data main run above — see the notebook/report for the full caveat.

## Dataset

- **Source**: IMDb Large Movie Review Dataset (Maas et al., 2011)
- **Size**: 50,000 reviews — 25,000 train / 25,000 test
- **Labels**: Balanced 50/50 positive/negative in both splits
- **Text**: Long-form free text movie reviews (often several hundred words)

## Project Structure

```
├── IMDb_Sentiment_Analysis.ipynb   # Full notebook: data, training, evaluation, error analysis
├── IMDb_Sentiment_BERT_Report.docx # 3-page written report
└── README.md                       # This file
```

## Notebook Sections

1. **Setup and Configuration** — centralized `CONFIG` dict (model name, max length, batch size, learning rate, epochs, seed)
2. **Checkpointing to Google Drive** — resumable training across Colab sessions
3. **Load and Split Data** — IMDb train/test loading, class balance check
4. **Tokenization and PyTorch Dataset** — `IMDbDataset` class using the DistilBERT tokenizer
5. **Model Building** — `AutoModelForSequenceClassification` setup
6. **Train / Evaluate Functions** — reusable `train_epoch`, `evaluate`, `train_with_checkpointing`
7. **Baseline Model** — TF-IDF + Logistic Regression
8. **Train DistilBERT (Main Run)** — full 25k-review fine-tuning run
9. **Results Comparison** — baseline vs. DistilBERT, bar chart, confusion matrix
10. **Hyperparameter Sweep** — 3-config comparison (learning rate × epochs)
11. **Error Analysis** — misclassified examples + written interpretation of recurring failure patterns
12. **Summary** — final metrics table and key findings

## How to Run

1. Open `IMDb_Sentiment_Analysis.ipynb` in Google Colab
2. `Runtime > Change runtime type > GPU`
3. Run cells top to bottom. The notebook mounts Google Drive for checkpointing — you'll be prompted to authorize this
4. The IMDb dataset loads automatically via Hugging Face `datasets`; no manual file upload needed

**Requirements** (installed automatically in the setup cell): `torch`, `transformers`, `datasets`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`

## Key Findings

- Fine-tuning DistilBERT meaningfully outperforms a strong classical baseline (TF-IDF + Logistic Regression) on every metric.
- A higher learning rate (5e-5 vs. the default 2e-5) modestly improved results in the sweep, though this should be confirmed at full data scale.
- Manual review of misclassified examples shows errors concentrate in linguistically demanding cases rather than being spread uniformly:
  - **Sarcasm/irony** — positive-sounding language used to convey negative sentiment
  - **Reported speech** — sentiment words belonging to a quoted third party, not the reviewer's own opinion
  - **Meta-commentary** — negative framing directed at other critics/reviewers rather than the film
  - **Mixed/qualified sentiment** — genuinely ambivalent reviews compressed into a binary label
  - **Heavy negation chains** — comparative/negated phrasing that can flip perceived polarity
  - **Possible truncation effects** — evaluative content falling beyond the 256-token cutoff in longer reviews

## Limitations

- Hyperparameter sweep used a 4,000-review subset for speed; only 3 configurations were tested
- Error analysis is qualitative, based on manual reading of 10 misclassified examples rather than systematic categorization of all errors
- Max sequence length (256 tokens) may truncate evaluative content in longer reviews

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. _NAACL-HLT 2019_.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT. _arXiv:1910.01108_.
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. _ACL 2011_.
- Wolf, T., Debut, L., Sanh, V., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. _EMNLP 2020: System Demonstrations_.
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). _ICLR 2019_.

## Author

Ans Riaz — MSc Data Science with Advanced Research, University of Hertfordshire
