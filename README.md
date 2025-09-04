# NLP-Preprocessing-Text-Classification-Pipeline

# 📝 NLP Preprocessing & Text Classification Pipeline

## 📌 Project Overview
This project implements a **complete NLP pipeline** to preprocess raw text data and train a classification model.  
We use the **IMDB Movie Reviews dataset** (`IMDB_dataset.csv`) for **sentiment analysis (positive/negative)**.  

The pipeline is modular, reusable, and can be adapted for any **text classification task** (spam detection, news categorization, etc.).

---

## 🎯 Features
1. **Data Loading**
   - Uses IMDB dataset (`review`, `sentiment` columns).
   - Splits data into training and testing sets.

2. **Preprocessing**
   - Converts text to lowercase  
   - Removes stopwords, punctuation, numbers, and special characters  
   - Tokenization  
   - Lemmatization (WordNet)  

3. **Feature Engineering**
   - TF-IDF Vectorizer (Bag of Words can also be used)  

4. **Model Training**
   - Logistic Regression (default)  
   - Can be replaced with **Naïve Bayes, SVM, or Random Forest**  

5. **Evaluation**
   - Accuracy, Precision, Recall, F1-score  
   - Confusion Matrix  

---

---

## 📊 Dataset
- **Current Dataset**: [IMDB Movie Reviews Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)  
- Shape: `50,000 rows × 2 columns`  
- Columns:
  - `review`: Text of the review
  - `sentiment`: `positive` / `negative`

---

📌 Changing the Dataset

You can replace IMDB Dataset.csv with any text dataset:

For Classification (e.g., spam detection, news categorization):

Ensure dataset has at least:

text or review column (input feature)

label or sentiment column (target class)


For Regression (predicting a numeric value, e.g., rating prediction):

Replace classification model with a regression model (e.g., Linear Regression).

Ensure dataset has:

text column

target column with numeric values

📈 Results (IMDB Dataset)

Logistic Regression + TF-IDF

Accuracy: ~88–90%

Confusion Matrix shows clear distinction between positive and negative reviews.

✅ Best Practices

Preprocessing is modular → reusable for any dataset

Random seed ensures reproducibility

Easy to switch between models (Logistic Regression, Naïve Bayes, SVM)
