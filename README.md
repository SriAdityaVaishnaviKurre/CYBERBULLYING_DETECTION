# Cyberbullying Detection Using Natural Language Processing

An NLP-based multi-class text classification system that identifies and categorizes cyberbullying in online text using a fine-tuned DistilBERT model.

## 🌐 Project Demonstration

| Resource | Link |
|---|---|
| **Live Application** | [Launch CyberShield AI](https://cyberbullyingdetection-4pnncpqdcxpcxlbx4uybaf.streamlit.app/) |
| **Source Code** | [GitHub Repository](https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION) |
| **Trained Model** | [Hugging Face Model](https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert) |

Try the application to explore text analysis, batch analysis, and model performance.

## 🏗️ System Architecture

CyberShield AI follows an NLP-based machine learning pipeline to identify and classify cyberbullying in text.

```text
              User Input
                  |
                  v
          Text Preprocessing
                  |
                  v
       DistilBERT Tokenization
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
        Streamlit Dashboard
```

### Processing Workflow

1. **Input:** Accept individual text or a batch of text records.
2. **Preprocessing:** Prepare text for model inference.
3. **Tokenization:** Convert text into DistilBERT-compatible tokens.
4. **Classification:** Generate predictions using the fine-tuned DistilBERT model.
5. **Output:** Display the predicted category and model confidence scores.
6. **Visualization:** Present analysis and model performance through Streamlit.

### Model Architecture

- Base model: DistilBERT
- Task: Multi-class text classification
- Number of classes: 6
- Maximum sequence length: 128 tokens
- Training epochs: 2

### Prediction Categories

- Age
- Ethnicity
- Gender
- Not Cyberbullying
- Other Cyberbullying
- Religion

## 📊 Dataset and Experimental Results

### Dataset

The project uses the Cyberbullying Classification Dataset from Kaggle.

- **Source:** [Cyberbullying Classification Dataset – Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
- **Original records:** 47,692
- **Cleaned records:** 44,378
- **Training samples:** 35,502
- **Testing samples:** 8,876
- **Classification categories:** 6

### Classification Categories

1. Age
2. Ethnicity
3. Gender
4. Not Cyberbullying
5. Other Cyberbullying
6. Religion

### Model Performance

The fine-tuned DistilBERT model was evaluated on the held-out test dataset.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 90.04% |
| Macro Precision | 89.19% |
| Macro Recall | 89.07% |
| Macro F1-Score | 89.11% |
| Weighted F1-Score | 90.12% |

### Baseline Model Comparison

The project also compares DistilBERT with traditional machine learning approaches.

| Model | Accuracy | Macro F1-Score |
|---|---:|---:|
| Naive Bayes | 79.38% | 75.97% |
| Logistic Regression | 87.58% | 86.32% |
| Linear SVM | 88.16% | 86.87% |
| **DistilBERT** | **90.04%** | **89.11%** |

### Experimental Notes

- DistilBERT was fine-tuned for two training epochs.
- Performance metrics represent evaluation on the held-out test set.
- Softmax confidence scores are model scores, not calibrated probabilities.
- Predictions may be ambiguous, particularly between non-cyberbullying and other cyberbullying categories. Human review is recommended for sensitive decisions.

## 💻 Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP Model | DistilBERT |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Hosting | Hugging Face Hub |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION.git
```

### 2. Navigate to the Project Directory

```bash
cd CYBERBULLYING_DETECTION
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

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

The application will open in your browser at the local Streamlit address.

### 🤗 Model Download

The trained DistilBERT model is hosted on Hugging Face and is downloaded automatically when the application loads the model for the first time.

**Model Repository:**  
https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert

## 🚀 Live Demo

**Try the deployed application:**  
[🌐 Cyberbullying Detection System – Live Application](https://cyberbullyingdetection-4pnncpqdcxpcxlbx4uybaf.streamlit.app/)

**Hugging Face Model:**  
[DistilBERT Cyberbullying Classifier](https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert)
CyberShield AI is a machine-learning-based application designed to classify text into different cyberbullying-related categories. It uses Natural Language Processing (NLP) and a fine-tuned DistilBERT model to analyze text and identify potentially harmful online content.

## 🎯 Project Objective

To develop an AI-assisted system that helps identify and categorize potentially harmful online messages, supporting awareness and safer digital communication.

## ✨ Key Features

- **Text Analysis:** Analyze an individual text message and predict its category.
- **Batch Analysis:** Upload a CSV file to analyze multiple text entries.
- **Confidence-Aware Feedback:** Display prediction scores and caution users when predictions are uncertain.
- **Model Comparison:** Compare DistilBERT against traditional machine-learning models.
- **Performance Dashboard:** View classification metrics, confusion matrices, and category-wise performance.
- **Validation Error Analysis:** Explore misclassified examples to understand model weaknesses.

## 🧠 Classification Categories

The model predicts one of six categories:

1. Age
2. Ethnicity
3. Gender
4. Not Cyberbullying
5. Other Cyberbullying
6. Religion

## 🏗️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| NLP Model | DistilBERT |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Streamlit |
| Application Interface | Streamlit |

## 📊 Dataset

**Source:** [Kaggle – Cyberbullying Classification Dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

| Dataset Detail | Value |
|---|---:|
| Original records | 47,692 |
| Cleaned records | 44,378 |
| Training records | 35,502 |
| Testing records | 8,876 |
| Number of categories | 6 |

Data preprocessing includes handling missing values, removing empty text entries, resolving conflicting labels, and removing duplicate text records.

## 📈 Model Performance

The models were evaluated using a held-out test set.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 79.38% | 75.97% |
| Logistic Regression | 87.58% | 86.32% |
| Linear SVM | 88.16% | 86.87% |
| **DistilBERT** | **90.04%** | **89.11%** |

DistilBERT achieved the highest accuracy and macro F1 score among the evaluated models.


## 🤖 Pre-trained Model

The fine-tuned DistilBERT model is hosted on Hugging Face.

- **Model Repository:** https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert
- **Architecture:** DistilBERT
- **Number of Classes:** 6
- **Inference Device:** CPU

The application automatically downloads the model and tokenizer from Hugging Face when first launched. An internet connection is required for the initial download.

## 🔍 Technical Contribution

The project combines several practical components:

- Comparison of traditional machine-learning approaches with a transformer-based model.
- Confidence-aware prediction feedback to communicate uncertainty.
- Category-wise precision, recall, and F1-score visualization.
- Misclassification analysis to identify frequently confused categories.
- Validation error exploration to investigate model weaknesses.

These components help evaluate the system beyond overall accuracy.

## ⚠️ Limitations

- Predictions depend on the quality and coverage of the training dataset.
- Sarcasm, slang, cultural context, and ambiguous messages can affect classification.
- Softmax confidence scores are not calibrated probabilities or guarantees of correctness.
- The system may produce false positives and false negatives.
- Human review is necessary before taking action based on a prediction.

**CyberShield AI is an assistive classification tool, not a definitive judge of whether a person has engaged in cyberbullying.**

## 🚀 Running the Application

Clone the repository:

```bash
git clone https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION.git
cd CYBERBULLYING_DETECTION
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The trained model and required data files must be available in their expected project directories.

## 📁 Project Structure

```text
CYBERBULLYING_DETECTION/
│
├── app.py
├── preprocess.py
├── requirements.txt
│
├── data/
│   └── processed/
│
├── models/
│   ├── distilbert/
│   │   └── results/
│   └── predict.py
│
└── README.md
```

*The structure above is a simplified overview.*

## 🔮 Future Improvements

- Improve classification of overlapping categories.
- Explore data augmentation and class-specific training strategies.
- Evaluate confidence calibration.
- Test performance on an independent external dataset.
- Improve robustness against sarcasm, slang, and contextual ambiguity.
- Explore multilingual cyberbullying detection.

## 👩‍💻 Project Status

Developed as an AI/NLP project focused on cyberbullying classification, model evaluation, and responsible AI-assisted text analysis.
