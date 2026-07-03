# Customer Voice Analytics — Aspect-Based Sentiment Analysis

A production-grade NLP pipeline that goes beyond standard sentiment analysis to answer:

> "What specifically are customers happy or unhappy about?"

Standard sentiment analysis returns positive or negative.
This project returns positive about WHAT and negative about WHAT.

Example:
"This coffee tastes amazing but the bag keeps tearing open"
    Taste     : POSITIVE
    Packaging : NEGATIVE

---

## Dataset

Amazon Fine Food Reviews — 568,440 real product reviews from Amazon.com
Source: Kaggle — snap/amazon-fine-food-reviews

| Field | Description |
|---|---|
| Text | Full review text (primary NLP input) |
| Score | Star rating 1-5 (ground truth for model validation) |
| Summary | Short review title |
| ProductId | Product identifier |
| HelpfulnessNumerator | Helpful votes received |
| HelpfulnessDenominator | Total votes received |

- Unique products: 74,258
- Date range: 1999 - 2012

---

## Project Structure

```
project/
├── data/
│   ├── Reviews.csv               <- raw dataset (download from Kaggle)
│   ├── reviews_eda.csv           <- after Notebook 01
│   ├── reviews_cleaned.csv       <- after Notebook 02
│   ├── reviews_sentiment.csv     <- after Notebook 03
│   └── reviews_aspects.csv       <- after Notebook 04
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Text_Cleaning.ipynb
│   ├── 03_Sentiment_Analysis.ipynb
│   ├── 04_Aspect_Extraction.ipynb
│   └── 05_ABSA.ipynb
├── outputs/
│   └── (all charts saved here)
└── README.md
```

---

## Notebook Pipeline

| Notebook | What it does |
|---|---|
| 01 - EDA | Data exploration, rating distributions, text statistics, class balance analysis |
| 02 - Text Cleaning | Dual-mode cleaning pipeline — scoring mode (preserves CAPS and exclamation marks for VADER) and NLP mode (full normalisation for TF-IDF) |
| 03 - Sentiment Analysis | VADER + HuggingFace RoBERTa scoring, model comparison, F1-weighted ensemble |
| 04 - Aspect Extraction | Keyword taxonomy, TF-IDF per aspect, SpaCy noun chunk extraction |
| 05 - ABSA | Sentiment per aspect, business priority matrix, actionable recommendations |

---

## NLP Models

| Model | Type | Details |
|---|---|---|
| VADER | Rule-based lexicon | nltk.sentiment.vader — handles CAPS, exclamation marks, negation |
| RoBERTa | Transformer | cardiffnlp/twitter-roberta-base-sentiment — fine-tuned on 58M tweets |
| Ensemble | F1-weighted combination | Combines both models weighted by F1 score vs star rating ground truth |

---

## Model Performance

Evaluated against star rating as ground truth (Positive >= 4 stars, Neutral = 3 stars, Negative <= 2 stars):

| Model | Accuracy | Weighted F1 |
|---|---|---|
| VADER | 0.7971 | 0.7664 |
| RoBERTa | 0.8334 | 0.8344 |
| Ensemble | 0.8424 | 0.8199 |

VADER vs RoBERTa label agreement: 81.4%
Pearson r between compound scores: 0.6101

---

## Aspect Categories

Six categories extracted from review text:

| Aspect | Example Keywords |
|---|---|
| Taste & Flavour | taste, flavor, smell, texture, sweet, bitter |
| Price & Value | price, expensive, worth, value, overpriced |
| Packaging | bag, container, seal, broken, leak, crushed |
| Delivery & Shipping | shipped, arrived, late, delay, damaged in transit |
| Freshness & Quality | fresh, stale, expired, organic, quality |
| Customer Service | refund, return, seller, unresponsive, resolved |

---

## Business Priority Matrix

Results from 568,440 reviews across 6 aspect categories:

| Aspect | Reviews | Sentiment Score | % Positive | % Negative | Avg Stars |
|---|---|---|---|---|---|
| Delivery & Shipping | 48,327 | +0.649 | 87.1% | 10.7% | 4.36 |
| Taste & Flavour | 271,356 | +0.642 | 86.4% | 11.5% | 4.20 |
| Freshness & Quality | 18,445 | +0.640 | 86.6% | 11.3% | 4.23 |
| Price & Value | 68,131 | +0.595 | 84.1% | 12.9% | 4.14 |
| Packaging | 111,102 | +0.512 | 79.0% | 17.6% | 4.03 |
| Customer Service | 10,834 | +0.491 | 76.8% | 19.8% | 3.95 |

All six aspects scored positively overall. Customer Service and Packaging
had the lowest sentiment scores and highest negative review rates —
these represent the greatest opportunity for improvement.

---

## Class Distribution

| Sentiment | Reviews | Percentage |
|---|---|---|
| Positive (4-5 stars) | 443,763 | 78.1% |
| Negative (1-2 stars) | 82,037 | 14.4% |
| Neutral (3 stars) | 42,640 | 7.5% |

Dataset is class-imbalanced — weighted F1 used for model evaluation, not accuracy.

---

## Installation

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
pip install nltk transformers torch
pip install spacy
python -m spacy download en_core_web_sm
```

```python
import nltk
nltk.download('vader_lexicon')
```

---

## How to Run

1. Download Reviews.csv from Kaggle and place in data/
2. Run notebooks in order: 01 to 02 to 03 to 04 to 05
3. Each notebook saves its output to data/ for the next notebook to load

Note: Notebook 03 scores 568,440 reviews with HuggingFace RoBERTa.
Runtime is approximately 20-40 minutes on CPU and 2-3 minutes on GPU.

---

## Tools and Libraries

- Python 3.x
- pandas, numpy, matplotlib, seaborn
- scikit-learn (TF-IDF)
- nltk (VADER)
- transformers, torch (HuggingFace RoBERTa)
- spacy (noun chunk extraction)
