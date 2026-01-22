# 🏥 Clinical Notes Disease Classification using NLP & Transformers

A multi-model NLP framework for automated disease classification from unstructured clinical notes.

## 📌 Overview
Clinical notes contain rich diagnostic insights but are highly unstructured, with abbreviations, negations, and inconsistent formatting. This project builds a complete NLP pipeline to classify diseases from clinical narratives using:

- **Classical Machine Learning:** Logistic Regression, Random Forest, Naive Bayes, XGBoost  
- **Deep Learning:** CNN, LSTM, BiLSTM  
- **Transformer Models:** BERT, RoBERTa, BioClinicalBERT  

The dataset used is the **AGBonnet Augmented Clinical Notes** corpus, containing 160,000+ clinical notes with disease labels. After preprocessing, ~18,885 samples across **10 disease classes** were used for modeling.

---

## 🎯 Problem Statement
Manual extraction of diseases from clinical notes is:

- Time-consuming  
- Error-prone  
- Inconsistent  

Automating this process improves:

- Clinical workflows  
- ICD coding  
- Decision support systems  
- Population-level disease surveillance  

> “Clinicians are overwhelmed with documentation — fast and accurate disease extraction improves workflows.”

---

## 📊 Dataset Summary

| Attribute       | Details |
|-----------------|---------|
| Corpus          | [AGBonnet Augmented Clinical Notes](https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes) |
| Samples Used    | ~18,885 cleaned notes |
| Labels          | 10 diseases (cancer, hypertension, diabetes, fracture, infection, etc.) |
| Format          | Free-text clinical narratives |
| Class Distribution | Highly imbalanced — cancer & hypertension dominate |

**Class Distribution Highlights:**
- Cancer: 7402  
- Hypertension: 2855  
- Diabetes: 2684  
- Fracture: 2069  
- Infection: 2022  
- Remaining classes: 50–700 samples  

**Note Length:** Most notes contain 310–330 tokens.

---

## 🧭 Project Architecture
The pipeline includes:

1. **Text Preprocessing**
   - Lowercasing, punctuation & special character removal, lemmatization, whitespace normalization
2. **Medical Abbreviation Expansion**
   - Examples: `htn → hypertension`, `dm → diabetes mellitus`, `cad → coronary artery disease`, `af → atrial fibrillation`
3. **Negation Detection**
   - Patterns like `no history of …`, `denies …` to avoid mislabeling
4. **Label Assignment**
   - Keywords mapped to 10 disease classes
5. **Data Split**
   - Stratified Train/Validation/Test split (70% / 10% / 20%)

---

## 🧪 Exploratory Data Analysis
- Significant class imbalance  
- Note lengths consistent across disease classes (310–330 tokens)  
- Visualizations confirm minor variations across classes  

---

## 🧬 Feature Engineering
1. **TF–IDF Vectorization** (for classical ML)  
   - Uni-gram + Bi-gram, max 30,000 features  
2. **Sequence Encoding** (for CNN/LSTM/BiLSTM)  
   - Token → integer ID mapping, padded/truncated to length 256  
3. **Transformer Tokenization**  
   - BERT → WordPiece, RoBERTa → BPE, BioClinicalBERT → domain-specific tokenizer  

---

## 🤖 Models Implemented

### Classical Machine Learning
- Logistic Regression (OvR strategy on TF–IDF)  
- Random Forest (balanced subsample, 200 trees)  
- Naive Bayes (baseline classifier)  
- XGBoost (highest ML performance)  
- Ensemble: Voting & Stacking Classifiers  

### Deep Learning
- CNN, LSTM, BiLSTM  

### Transformers
- BERT, RoBERTa, BioClinicalBERT  

---

## 🏆 Results Summary

| Rank | Model | Accuracy |
|------|-------|---------|
| 🥇 1  | XGBoost (DMatrix + Early Stopping) | 0.9812 |
| 🥈 2  | Stacking Classifier | 0.9809 |
| 🥉 3  | Voting Classifier | 0.9238 |
| 4    | Random Forest | 0.9116 |
| 5    | Transformers (BERT/RoBERTa/BioClinicalBERT) | ~0.85–0.90 |
| 6    | CNN | ~0.80 |
| 7    | LSTM/BiLSTM | 0.65–0.75 |

**Key Insights:**
- Domain-specific transformers (BioClinicalBERT) outperform general models.  
- Classical ML with TF–IDF (especially XGBoost) achieves near state-of-the-art accuracy.  
- Class imbalance is mitigated through weighted metrics and robust models.  

---

## 🛠️ Skills & Tools
- **NLP & Text Processing:** TF–IDF, Tokenization, Sequence Encoding, Negation Detection  
- **Machine Learning & Deep Learning:** Logistic Regression, Random Forest, Naive Bayes, XGBoost, CNN, LSTM, BiLSTM  
- **Transformers:** BERT, RoBERTa, BioClinicalBERT  
- **Python Libraries:** pandas, scikit-learn, TensorFlow/Keras, HuggingFace Transformers, NLTK, spaCy  
