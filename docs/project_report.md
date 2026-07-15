# Project Report: NLP for SMS Spam Detection

## Technique Chosen: Natural Language Processing (NLP)

Applied to a real, unstructured text classification problem — distinguishing spam from legitimate SMS messages — to gain hands-on experience with the core NLP pipeline: text preprocessing, feature extraction, and text classification.

## Problem

Classify SMS messages as **spam** or **ham** (legitimate), and identify which words are most indicative of spam. Unlike the structured/tabular datasets used earlier in the internship (Titanic, California Housing), this dataset is **unstructured text**, requiring a fundamentally different preprocessing pipeline before any modeling can happen.

**Dataset:** SMS Spam Collection — 5,572 real SMS messages (403 duplicates removed, leaving 5,169), labeled spam (12.6%) or ham (87.4%).

## Approach

1. **Data cleaning** — removed 403 duplicate messages; confirmed no missing values.
2. **EDA** — compared message length and word count between spam and ham.
3. **Text preprocessing** — lowercased text, stripped punctuation/digits, removed stopwords, applied Porter stemming (e.g. "winning" → "win").
4. **Feature extraction** — TF-IDF vectorization (top 3,000 terms) to convert cleaned text into numeric features.
5. **Modeling** — compared Multinomial Naive Bayes (the classic baseline for text classification) against Logistic Regression.
6. **Evaluation** — accuracy, precision, recall, F1 — chosen over accuracy alone because the ~13%/87% class imbalance makes accuracy an unreliable standalone metric.
7. **Insight generation** — extracted the words most statistically indicative of spam directly from the trained Naive Bayes model.

## Results

### EDA: Spam vs. Ham Are Structurally Different

| Metric | Ham (mean) | Spam (mean) |
|---|---|---|
| Message length (chars) | 70.9 | 137.7 |
| Word count | 14.2 | 23.7 |

Spam messages are, on average, **almost twice as long** as legitimate messages — a simple, real, measurable pattern before any modeling even begins.

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Multinomial Naive Bayes** | **97.00%** | **0.9902** | 0.7710 | **0.8670** |
| Logistic Regression | 96.13% | 0.9691 | 0.7176 | 0.8246 |

**Naive Bayes outperformed Logistic Regression on every metric.** This is a well-known pattern in text classification — Naive Bayes' independence assumption, while technically "wrong" for language, tends to work surprisingly well on sparse, high-dimensional bag-of-words/TF-IDF features, especially on moderate-sized datasets like this one.

**Precision vs. recall trade-off:** both models show high precision (99.0% for Naive Bayes) but comparatively lower recall (77.1%) — meaning when the model flags a message as spam, it's almost always right, but it still misses roughly 1 in 4 actual spam messages. For a real spam filter, this is usually the safer trade-off (better to occasionally let spam through than to block a legitimate message), but it's worth being explicit about rather than only reporting the strong accuracy number.

### Most Indicative Spam Words (from the trained model, not assumed)

Extracted directly from the Naive Bayes model's learned log-probabilities (words ranked by how much more likely they are to appear in spam vs. ham):

`prize, claim, tone, www, guarantee, service, ppm, award, ringtone, nokia, attempt, landline, pobox, entry, private`

These align closely with recognizable 2000s-era UK SMS spam patterns (ringtone subscriptions, prize/competition scams, premium-rate numbers) — a sanity check that the model learned genuine, sensible signal rather than noise.

## Insights

1. **Length alone is a strong, simple signal.** Spam messages are nearly 2x longer than ham on average — before any NLP modeling, this single feature already separates the classes substantially.
2. **Naive Bayes beat a more "modern" model.** Simpler isn't always worse — for sparse text features, Naive Bayes' assumptions align well with how TF-IDF features behave, outperforming Logistic Regression here on every metric.
3. **The model's vocabulary makes intuitive sense.** The top spam-indicator words (`prize`, `claim`, `guarantee`, `ringtone`, `nokia`) are exactly the kind of promotional/scam vocabulary a human would expect — the model isn't a black box here; its reasoning is inspectable and sensible.
4. **Recall is the real bottleneck, not accuracy.** The headline 97% accuracy number looks great but is partly a function of the class imbalance (87% ham) — a model predicting "ham" for everything would already score ~87% accuracy. The more honest performance signal is the 77.1% recall: roughly a quarter of spam still gets through, which is the number a production spam filter would need to improve on next.

## Conclusion

Multinomial Naive Bayes on TF-IDF features is the recommended approach for this dataset — highest F1, near-perfect precision, and fully interpretable via its learned word probabilities. The main direction for improvement would be recall: exploring n-grams (to catch multi-word spam phrases), a lower classification threshold, or ensembling with the Logistic Regression model to catch messages Naive Bayes alone misses.
