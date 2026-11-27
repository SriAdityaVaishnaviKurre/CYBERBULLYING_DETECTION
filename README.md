# Cyberbullying Detection Using Natural Language Processing

An NLP-based multi-class text classification system that identifies and categorizes cyberbullying in online text using a fine-tuned DistilBERT model.

<p align="center">
  <a href="https://cyberbullyingdetection-4pnncpqdcxpcxlbx4uybaf.streamlit.app/">
    <strong>🚀 Launch Live Application</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert">
    <strong>🤗 View Trained Model</strong>
  </a>
</p>

## 📌 Project Overview

Cyberbullying is a growing concern across digital communication platforms. This project uses Natural Language Processing and deep learning to classify text into different cyberbullying-related categories.

The system uses a fine-tuned DistilBERT transformer model and provides an interactive Streamlit application for individual text analysis, batch processing, and model performance visualization.

## 🎯 Project Objectives

- Develop an NLP-based cyberbullying text classification system.
- Identify different categories of cyberbullying.
- Compare traditional machine learning algorithms with a transformer-based model.
- Provide an interactive interface for text and batch analysis.
- Communicate prediction uncertainty and model limitations.

## ✨ Key Features

- **Text Analysis:** Analyze individual text messages.
- **Batch Analysis:** Upload CSV files for multiple text predictions.
- **Six-Class Classification:** Identify cyberbullying-related categories.
- **Confidence-Aware Feedback:** Display model scores and uncertainty warnings.
- **Model Comparison:** Compare DistilBERT with traditional machine learning models.
- **Performance Dashboard:** Visualize classification metrics and model performance.
- **Validation Error Analysis:** Explore misclassified examples and model weaknesses.

## 🖥️ Application Screenshots

### 1. Text Analysis
![Text Analysis](https://github.com/user-attachments/assets/8e05df8a-3250-4312-8021-e8b6155e3653)

### 2. Batch Analysis
![Batch Analysis](https://github.com/user-attachments/assets/15733bd5-c730-4871-a3b6-4865ba06cf19)

### 3. Model Performance
![Model Performance](https://github.com/user-attachments/assets/4ca87686-7693-4631-b2f1-2035a322d4f7)

## 🏗️ System Architecture

```text
             User Input
                 |
                 v
        Text Preprocessing
                 |
                 v
       DistilBERT Tokenizer
                 |
                 v
       Fine-Tuned DistilBERT
                 |
                 v
       Softmax Classification
                 |
                 v
        Predicted Category
                 |
                 v
       Streamlit Application
```

### Processing Workflow

1. Accept individual text or batch text records.
2. Prepare the input for model inference.
3. Tokenize the input using the DistilBERT tokenizer.
4. Generate classification scores using the fine-tuned model.
5. Identify the predicted category.
6. Display predictions and model scores through Streamlit.

## 🧠 Classification Categories

The model predicts six categories:

1. Age
2. Ethnicity
3. Gender
4. Not Cyberbullying
5. Other Cyberbullying
6. Religion

## 📊 Dataset

**Dataset:** [Cyberbullying Classification Dataset – Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

| Dataset Information | Count |
|---|---:|
| Original records | 47,692 |
| Cleaned records | 44,378 |
| Training samples | 35,502 |
| Testing samples | 8,876 |
| Classification categories | 6 |

The preprocessing pipeline includes handling missing values, removing empty text entries, resolving conflicting labels, and removing duplicate text records.

## 📈 Model Performance

The fine-tuned DistilBERT model was evaluated on the held-out test dataset.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 90.04% |
| Macro Precision | 89.19% |
| Macro Recall | 89.07% |
| Macro F1-Score | 89.11% |
| Weighted F1-Score | 90.12% |

### Baseline Model Comparison

| Model | Accuracy | Macro F1-Score |
|---|---:|---:|
| Naive Bayes | 79.38% | 75.97% |
| Logistic Regression | 87.58% | 86.32% |
| Linear SVM | 88.16% | 86.87% |
| **DistilBERT** | **90.04%** | **89.11%** |

### Experimental Notes

- DistilBERT was fine-tuned for two epochs.
- Metrics above represent held-out test-set performance.
- Softmax scores are not calibrated probabilities or guarantees of correctness.
- The model can confuse non-cyberbullying and other cyberbullying categories.

## 💻 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP Model | DistilBERT |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web Framework | Streamlit |
| Model Hosting | Hugging Face Hub |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 🤗 Pre-trained Model

The fine-tuned DistilBERT model is hosted on Hugging Face.

**Model Repository:** [KSAVaishnavi123/cyberbullying-distilbert](https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert)

The application downloads the model and tokenizer automatically when they are first loaded. An internet connection is required for the initial download.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION.git
```

### 2. Navigate to the Project

```bash
cd CYBERBULLYING_DETECTION
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at the local Streamlit address displayed in your terminal.

## 📁 Project Structure

```text
CYBERBULLYING_DETECTION/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── analyze_validation_errors.py
│   ├── audit_training_labels.py
│   ├── check_duplicates.py
│   ├── inspect_data.py
│   ├── inspect_training_data.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── split_data.py
│   ├── train_models.py
│   └── tune_svm.py
│
├── models/
│   ├── distilbert/
│   │   ├── config.json
│   │   ├── label_mapping.json
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   ├── Linear_SVM.joblib
│   ├── Logistic_Regression.joblib
│   ├── Naive_Bayes.joblib
│   └── best_svm.joblib
│
├── results/
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── test_metrics.json
│   ├── training_history.csv
│   └── figures/
│
└── screenshots/
```

*This is a high-level overview of the repository. Refer to the actual folders for individual files.*

## ⚠️ Limitations and Responsible Use

- Predictions depend on the quality and coverage of the training dataset.
- Sarcasm, slang, cultural context, and ambiguous messages can affect classification.
- Softmax confidence scores are not calibrated probabilities.
- False positives and false negatives are possible.
- Human review is recommended before taking action based on model predictions.

This application is an assistive classification tool, not a definitive judge of whether a person has engaged in cyberbullying.

## 🔮 Future Improvements

- Improve classification of overlapping categories.
- Explore data augmentation and class-specific training strategies.
- Evaluate confidence calibration.
- Test performance on an independent external dataset.
- Improve robustness against sarcasm, slang, and contextual ambiguity.
- Explore multilingual cyberbullying detection.

## 👩‍💻 Project Information

**Project Title:** Cyberbullying Detection Using Natural Language Processing

**Application Name:** CyberShield AI

**Developer:** Sri Aditya Vaishnavi Kurre

**Institution:** Pragati Engineering College

---

<p align="center">
  <strong>Building technology for safer digital communication.</strong>
</p>
