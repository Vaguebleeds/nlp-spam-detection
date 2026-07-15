# nlp-spam-detection

An advanced data analysis project applying Natural Language Processing to SMS spam detection, built as part of the CodeMore Data Science internship track (Week 4, Task 4).

## 🎯 Objective

Explore an advanced analytical technique — NLP — on a real-world, unstructured text dataset: text preprocessing, feature extraction, classification, and interpretable insight generation.

## 📁 Repository Structure

```
nlp-spam-detection/
├── README.md
├── data/
│   ├── raw_dataset.tsv               # Raw SMS Spam Collection (5,572 messages)
│   └── final_cleaned_dataset.csv     # Cleaned + preprocessed (5,169 messages)
├── notebooks/
│   └── nlp_spam_detection.ipynb      # Full NLP pipeline, executed end-to-end
├── docs/
│   ├── project_report.md             # Technique, results, and insights
│   └── model_comparison_results.csv  # Raw model metrics
└── images/                           # EDA and results visualizations
```

## 🧠 Technique: Natural Language Processing

- **Preprocessing:** lowercasing, punctuation/digit removal, stopword removal, Porter stemming
- **Feature extraction:** TF-IDF vectorization (3,000 features)
- **Models:** Multinomial Naive Bayes vs. Logistic Regression
- **Insight generation:** most spam-indicative words extracted directly from the trained model's learned probabilities

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Multinomial Naive Bayes** | **97.00%** | **0.9902** | 0.7710 | **0.8670** |
| Logistic Regression | 96.13% | 0.9691 | 0.7176 | 0.8246 |

**Top spam-indicator words** (from the trained model): `prize, claim, tone, www, guarantee, service, ppm, award, ringtone, nokia`

Full write-up, EDA findings, and honest discussion of the recall/precision trade-off in [`docs/project_report.md`](docs/project_report.md).

## 🛠️ Tools Used

- Python (pandas, NumPy)
- NLTK (Porter stemmer)
- Scikit-learn (TfidfVectorizer, MultinomialNB, LogisticRegression)
- Matplotlib & Seaborn
- Jupyter Notebook
- Git & GitHub

## 📝 Status

Task: **Advanced Data Analysis Techniques (NLP)** — Week 4, Task 4
