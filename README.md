# CyberShield AI
### AI-Powered Cyberbullying Detection Using Natural Language Processing

CyberShield AI is an AI-assisted text classification application that uses a fine-tuned DistilBERT model to identify and categorize potentially harmful online content. It provides individual and batch text analysis, model performance reporting, validation error analysis, and a human moderation review workflow.

The project focuses on responsible AI-assisted moderation: model predictions are intended to support human assessment, not replace it.

## Project Links

- **GitHub Repository:** https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION
- **Live Application:** https://cyberbullyingdetection-4pnncpqdcxpcxlbx4uybaf.streamlit.app/
- **Hugging Face Model:** https://huggingface.co/KSAVaishnavi123/cyberbullying-distilbert

## Key Features
- **Explainable AI:** Uses Captum Layer Integrated Gradients to estimate token-level contributions to predictions, with positive/negative highlighting and a Most Influential Tokens section.

- **Text Analysis:** Classifies individual text messages into six categories.
- **Batch Analysis:** Processes multiple messages uploaded through a CSV file.
- **Model Score Feedback:** Displays the highest model score and warnings for selected uncertain predictions.
- **Model Comparison:** Compares DistilBERT with traditional machine-learning baselines.
- **Performance Dashboard:** Displays accuracy, precision, recall, F1-score and confusion matrices.
- **Validation Error Analysis:** Examines incorrect predictions and commonly confused categories.
- **Human Moderation Review:** Allows reviewers to confirm predictions, flag incorrect predictions or request additional context.
- **Moderation Audit Dashboard:** Summarizes recorded human review decisions and supports CSV export.
- **Robustness Evaluation:** Tests model behaviour on a separate manually created challenge dataset.

## Classification Categories

The model predicts one of six dataset categories:

1. Age
2. Ethnicity
3. Gender
4. Not Cyberbullying
5. Other Cyberbullying
6. Religion

These categories follow the original dataset's labelling conventions. They should not be interpreted as universally precise definitions of cyberbullying.

## Dataset and Preprocessing

**Dataset source:** [Kaggle - Cyberbullying Classification Dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

### Dataset cleaning audit

| Dataset detail | Records |
|---|---:|
| Original records | 47,692 |
| Rows removed due to conflicting labels | 3,278 |
| Additional exact duplicate rows removed | 36 |
| Final cleaned records | 44,378 |

The raw dataset contained 46,017 unique text messages. Among these, 1,639 unique messages had conflicting category assignments, accounting for 3,278 rows.

The preprocessing pipeline:

1. Loads the original dataset.
2. Removes missing and empty text or label entries.
3. Identifies identical messages associated with multiple labels.
4. Excludes all records associated with conflicting labels.
5. Removes remaining exact duplicate messages.
6. Saves the cleaned dataset and prints a cleaning report.

### Train/test split

A stratified 80:20 split was generated using `random_state=42`.

| Split | Records |
|---|---:|
| Training | 35,502 |
| Testing | 8,876 |
| Total | 44,378 |

An overlap check on the saved files confirmed zero identical text messages between the training and testing sets.

## Model Performance

The recorded held-out test results are:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 79.38% | 75.97% |
| Logistic Regression | 87.58% | 86.32% |
| Linear SVM | 88.16% | 86.87% |
| **DistilBERT** | **90.04%** | **89.11%** |

DistilBERT achieved the highest recorded accuracy and macro F1 among these models.

**Evaluation note:** The classical baselines use the saved training and testing files. The available DistilBERT evaluation artifacts match the test-set size and six-category distribution, but exact example-level split identity has not been independently reconstructed.

## Additional Robustness Evaluation

A separate manually labelled synthetic challenge set containing 30 examples was created to investigate model behaviour on direct identity-targeted attacks, generic insults and non-bullying messages.

| Metric | Result |
|---|---:|
| Challenge examples | 30 |
| Correct predictions | 9 |
| Incorrect predictions | 21 |
| Accuracy | 30.00% |

This small challenge set is exploratory. Its manually assigned labels reflect a narrower interpretation of targeted abuse than some of the original dataset's category conventions. Therefore, its score must not be interpreted as general model accuracy or directly compared with the held-out test accuracy.

The challenge highlights areas requiring further investigation, particularly age-, ethnicity- and gender-related abuse.

## Human-in-the-Loop Moderation

CyberShield AI includes a human moderation review workflow.

Reviewers can record one of three decisions:

- Confirmed
- Incorrect prediction
- Needs more context

The moderation audit dashboard summarizes review decisions and provides CSV export functionality.

Human decisions are stored separately from the original AI predictions. This prevents a reviewer decision from silently changing the model's output.

**Current limitation:** Review records are maintained in Streamlit session state and are not yet stored in a permanent database.

## Explainable AI
CyberShield AI uses Captum's Layer Integrated Gradients to estimate how individual input tokens contribute to the model's predicted category.

### Explanation Workflow

1. Obtains the model prediction for the input text.
2. Uses the predicted category as the attribution target.
3. Computes token attributions using model input embeddings.
4. Aggregates attribution values across embedding dimensions.
5. Processes subword tokens and removes special tokens.
6. Displays positive and negative token contributions and the most influential tokens.

### Implementation Details

- Method: Layer Integrated Gradients
- Baseline: Padding token IDs
- Integration steps: 16
- Attribution target: Predicted category

**Limitation:** Token attributions are estimates relative to the selected baseline. They do not establish causation or guarantee prediction correctness.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| NLP architecture | DistilBERT |
| Deep learning | PyTorch |
| Model framework | Hugging Face Transformers |
| Traditional ML | Scikit-learn |
| Data processing | Pandas, NumPy |
| Visualizations | Matplotlib, Altair |
| Application | Streamlit |
| Model hosting | Hugging Face |
| Explainable AI | Captum |

## Responsible AI and Limitations

- Dataset labels may contain ambiguity and overlapping category conventions.
- Sarcasm, slang, context and indirect harassment can affect predictions.
- Softmax model scores are not calibrated probabilities or guarantees of correctness.
- False positives and false negatives are possible.
- Synthetic robustness results are exploratory and are not representative of real-world performance.
- Human review is recommended before moderation action is taken.
- The application is an assistive classification tool, not a definitive judge of whether a person has engaged in cyberbullying.

## Running the Application Locally

Clone the repository:

```bash
git clone https://github.com/SriAdityaVaishnaviKurre/CYBERBULLYING_DETECTION.git
cd CYBERBULLYING_DETECTION
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the Streamlit application:

```powershell
streamlit run app.py
```

The fine-tuned model is hosted on Hugging Face and may require an internet connection for its initial download.

## Future Improvements

- Improve detection of indirect and context-dependent harassment.
- Investigate ambiguous and overlapping category labels.
- Expand the robustness benchmark with independently reviewed examples.
- Compare Integrated Gradients with SHAP or LIME.
- Validate explanations against human-reviewed examples.
- Implement persistent moderation history with a database.
- Evaluate score calibration and threshold selection.
- Test on an independent external dataset.
- Explore multilingual cyberbullying detection


## Project Status

CyberShield AI combines transformer-based text classification, traditional machine-learning comparisons, dataset quality analysis, robustness testing and human-in-the-loop moderation.

The project is being developed with an emphasis on evaluation transparency, responsible AI and practical moderation support.