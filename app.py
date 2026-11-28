import html
import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

from src.predict import load_model, predict_text, explain_text


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CyberShield AI | Cyberbullying Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert"

CATEGORIES = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion"
]

DISPLAY_NAMES = {
    "age": "Age-based Bullying",
    "ethnicity": "Ethnicity-based Bullying",
    "gender": "Gender-based Bullying",
    "not_cyberbullying": "Not Cyberbullying",
    "other_cyberbullying": "Other Cyberbullying",
    "religion": "Religion-based Bullying"
}

SAMPLE_MESSAGES = {
    "Select a sample": "",
    "Positive message": "You are doing a great job!",
    "Potentially harmful message": "You are so stupid and nobody likes you.",
    "Friendly conversation": "I enjoyed spending time with my friends today.",
    "Age-related example": "People of your age cannot do anything properly.",
    "Gender-related example": "You cannot do this job because of your gender."
}


#
# --------------------------------------------------
# CUSTOM CSS - CYBER DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
    :root {
        --bg: #080f1d;
        --panel: #111c2e;
        --panel-border: #24344b;
        --text: #e8f0fc;
        --muted: #9aabc2;
        --cyan: #22d3ee;
        --purple: #8b5cf6;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, #142947 0%, transparent 42%),
            #080f1d;
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 29, 0.88);
    }

    [data-testid="stSidebar"] {
        background: #0c1728;
        border-right: 1px solid var(--panel-border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    .hero {
        padding: 32px;
        border: 1px solid #28506a;
        border-radius: 20px;
        background: linear-gradient(120deg, #10243c, #123c59, #25204d);
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25);
    }

    .hero h1 {
        color: #ffffff;
        font-size: 2.15rem;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .hero p {
        color: #c5d9ef;
        font-size: 1.05rem;
        line-height: 1.7;
    }

    h1, h2, h3 {
        color: #edf6ff;
    }

    p, label, .stMarkdown {
        color: var(--text);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #14243a, #101c2d);
        border: 1px solid var(--panel-border);
        border-radius: 15px;
        padding: 20px;
    }

    [data-testid="stMetricLabel"] {
        color: #a8bdd4;
    }

    [data-testid="stMetricValue"] {
        color: #55dff2;
        font-weight: 750;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
        border: 1px solid #31506c;
        transition: all 0.2s ease;
    }

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {
        background: linear-gradient(100deg, #0891b2, #2563eb);
        color: white;
        border: none;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        border-color: var(--cyan);
        color: var(--cyan);
        transform: translateY(-1px);
    }

    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {
        background: #0c1728;
        color: #edf6ff;
        border: 1px solid #31445d;
        border-radius: 10px;
    }

    [data-testid="stFileUploader"] {
        background: #101d30;
        border: 1px dashed #3a6480;
        border-radius: 14px;
        padding: 12px;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--panel-border);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #06b6d4, #6366f1);
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: #263950;
    }

    .small-note {
        color: var(--muted);
        font-size: 13px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1rem;
        }

        .hero {
            padding: 22px;
        }

        .hero h1 {
            font-size: 1.6rem;
        }
    }

/* Dropdown styling */
div[data-baseweb="select"] > div {
    background-color: #111C2E !important;
    border: 1px solid #30435D !important;
    color: #E8F0FC !important;
    border-radius: 9px !important;
}

/* Text input styling */
.stTextArea textarea,
.stTextInput input {
    background-color: #0A1626 !important;
    color: #E8F0FC !important;
    border: 1px solid #30435D !important;
    border-radius: 9px !important;
}

/* Input placeholder */
.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #8FA3BC !important;
}

/* Input focus */
.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 1px solid #22D3EE !important;
    box-shadow: 0 0 0 1px #22D3EE !important;
}

/* Dashboard tab navigation */
[data-baseweb="tab-list"] {
    gap: 22px;
    border-bottom: 1px solid #263950;
}

/* Individual tabs */
button[data-baseweb="tab"] {
    color: #A9BBD0 !important;
    font-weight: 600 !important;
    background: transparent !important;
    border: none !important;
    padding: 12px 8px !important;
}

/* Active tab */
button[data-baseweb="tab"][aria-selected="true"] {
    color: #FF6B6B !important;
    border-bottom: 3px solid #FF6B6B !important;
}

/* Tab hover */
button[data-baseweb="tab"]:hover {
    color: #22D3EE !important;
}

/* Remove default focus outline */
button[data-baseweb="tab"]:focus {
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)



# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading AI model...")
def get_model():
    return load_model()


def get_prediction(text, tokenizer, model, labels):
    return predict_text(text, tokenizer, model, labels)


def display_category(category):
    return DISPLAY_NAMES.get(
        category,
        category.replace("_", " ").title()
    )


def save_history(text, result):
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.insert(
        0,
        {
            "Text": text,
            "Prediction": display_category(result["prediction"]),
            "Confidence (%)": result["confidence"]
        }
    )

    st.session_state.history = st.session_state.history[:50]


# --------------------------------------------------
# SESSION INITIALIZATION
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "moderation_reviews" not in st.session_state:
    st.session_state.moderation_reviews = []
if "last_explanation" not in st.session_state:
    st.session_state.last_explanation = None

if "last_explanation_analysis_id" not in st.session_state:
    st.session_state.last_explanation_analysis_id = None

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 16px 0;">
        <h2 style="color:#22D3EE; margin-bottom:4px;">
            🛡️ CyberShield AI
        </h2>
        <p style="color:#9AABC2; font-size:13px; margin-top:0;">
            AI-powered Cyberbullying Detection
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigation")

    st.markdown("""
    <div style="line-height:2.6; font-size:15px;">
        <div style="color:#FF6B6B;">📝 &nbsp; Text Analysis</div>
        <div style="color:#FBBF24;">📁 &nbsp; Batch Analysis</div>
        <div style="color:#60A5FA;">📊 &nbsp; Model Performance</div>
        <div style="color:#22D3EE;">ℹ️ &nbsp; About the Project</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Model Information")

    st.markdown("""
    <div style="
        background:#111C2E;
        border:1px solid #24344B;
        border-radius:10px;
        padding:13px;
        margin-bottom:10px;
    ">
        <p style="color:#9AABC2; font-size:12px; margin:0;">
            ARCHITECTURE
        </p>
        <p style="color:#E8F0FC; font-size:16px; font-weight:600; margin:4px 0 0;">
            DistilBERT
        </p>
    </div>

    <div style="
        background:#111C2E;
        border:1px solid #24344B;
        border-radius:10px;
        padding:13px;
        margin-bottom:10px;
    ">
        <p style="color:#9AABC2; font-size:12px; margin:0;">
            TASK
        </p>
        <p style="color:#E8F0FC; font-size:16px; font-weight:600; margin:4px 0 0;">
            Text Classification
        </p>
    </div>

    <div style="
        background:#111C2E;
        border:1px solid #24344B;
        border-radius:10px;
        padding:13px;
        margin-bottom:10px;
    ">
        <p style="color:#9AABC2; font-size:12px; margin:0;">
            CATEGORIES
        </p>
        <p style="color:#E8F0FC; font-size:16px; font-weight:600; margin:4px 0 0;">
            6 Categories
        </p>
    </div>

    <div style="
        background:#111C2E;
        border:1px solid #24344B;
        border-radius:10px;
        padding:13px;
    ">
        <p style="color:#9AABC2; font-size:12px; margin:0;">
            INFERENCE
        </p>
        <p style="color:#E8F0FC; font-size:16px; font-weight:600; margin:4px 0 0;">
            CPU
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption(
        "Educational AI prototype. Predictions should be reviewed "
        "by humans before any action is taken."
    )


# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🛡️ Cyberbullying Detection System</h1>
    <p>
        An AI-powered platform for analyzing online text and identifying
        potential cyberbullying categories using fine-tuned DistilBERT.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📝 Text Analysis",
    "📂 Batch Analysis",
    "📊 Model Performance",
    "ℹ️ About Project",
    "🛡️ Moderation Audit"
])


# ==================================================
# TAB 1: TEXT ANALYSIS
# ==================================================

with tab1:

    st.subheader("Analyze an Individual Message")

    st.write(
        "Enter a tweet, social media comment, or message "
        "to identify its predicted category."
    )

    selected_sample = st.selectbox(
        "Try a sample message",
        options=list(SAMPLE_MESSAGES.keys())
    )

    default_text = SAMPLE_MESSAGES[selected_sample]

    with st.form("single_analysis_form"):

        user_text = st.text_area(
            "Enter text to analyze",
            value=default_text,
            placeholder="Type or paste a message here...",
            height=150,
            max_chars=10000
        )

        analyze_button = st.form_submit_button(
            "🔍 Analyze Message",
            type="primary",
            use_container_width=True
        )

    if analyze_button:

        if not user_text.strip():
            st.warning("Please enter a message before analyzing.")

        else:
            try:
                with st.spinner("Analyzing message with DistilBERT..."):

                    tokenizer, model, labels = get_model()

                    result = get_prediction(
                        user_text,
                        tokenizer,
                        model,
                        labels
                    )

                    st.session_state.last_result = {
                        "analysis_id": str(uuid.uuid4()),
                        "text": user_text,
                        "result": result
                    }

                    st.session_state.last_explanation = None
                    st.session_state.last_explanation_analysis_id = None

                    save_history(user_text, result)

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    # Display the most recent result

    if st.session_state.last_result is not None:

        text = st.session_state.last_result["text"]
        result = st.session_state.last_result["result"]

        st.divider()
        st.subheader("Analysis Result")

        predicted_category = result["prediction"]
        confidence = result["confidence"]

        top_scores = sorted(
            result["scores"].items(),
            key=lambda item: item[1],
            reverse=True
        )

        first_score = top_scores[0][1]
        second_score = top_scores[1][1]
        score_gap = first_score - second_score

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Category",
                display_category(predicted_category)
            )

        with col2:
            st.metric(
                "Top Model Score",
                f"{confidence:.2f}%"
            )

        if score_gap < 5:
            st.warning(
                "Uncertain result: the two highest category scores "
                "are very close. Human review is recommended."
            )

        elif confidence < 50:
            st.warning(
                "The highest category score is below 50%. "
                "Treat this prediction cautiously."
            )

        elif predicted_category == "not_cyberbullying":
            st.success(
                "The model predicts that this message is not cyberbullying."
            )

        else:
            st.warning(
                "The model identified a potential cyberbullying category. "
                "This is a prediction, not a confirmed finding."
            )

        st.subheader("Category-wise Scores")

        for category, score in top_scores:

            st.write(
                f"**{display_category(category)}** — {score:.2f}%"
            )

            st.progress(min(max(score / 100, 0.0), 1.0))

        st.caption(
            "Scores are softmax model outputs. They are not calibrated "
            "probabilities or guarantees of correctness."
        )

        # ------------------------------------------
        # EXPLAINABLE AI - INTEGRATED GRADIENTS
        # ------------------------------------------

        analysis_id = st.session_state.last_result["analysis_id"]

        st.divider()
        st.subheader("Explainable AI")

        st.write(
            "Explore how individual words contribute to "
            "the model's selected prediction."
        )

        if st.button(
            "Explain This Prediction",
            key=f"explain_{analysis_id}",
            use_container_width=True
        ):
            try:
                with st.spinner(
                    "Calculating token attributions..."
                ):
                    tokenizer, model, labels = get_model()

                    explanation = explain_text(
                        text,
                        tokenizer,
                        model,
                        labels
                    )

                    st.session_state.last_explanation = explanation
                    st.session_state.last_explanation_analysis_id = analysis_id

            except Exception as error:
                st.error(f"Explanation failed: {error}")

        # Display only the explanation for the current analysis.
        if (
            st.session_state.last_explanation is not None
            and st.session_state.last_explanation_analysis_id == analysis_id
        ):
            explanation = st.session_state.last_explanation

            st.markdown("#### Token Attribution")

            st.markdown(
                """
                <span style="background:#14532d;color:#dcfce7;padding:5px 9px;border-radius:6px;">
                    Positive attribution
                </span>
                &nbsp;
                <span style="background:#7f1d1d;color:#fee2e2;padding:5px 9px;border-radius:6px;">
                    Negative attribution
                </span>
                """,
                unsafe_allow_html=True
            )

            highlighted_words = []

            for item in explanation["tokens"]:
                word = html.escape(item["token"])
                score = item["attribution"]

                if score > 0:
                    background = "#14532d"
                    foreground = "#dcfce7"
                elif score < 0:
                    background = "#7f1d1d"
                    foreground = "#fee2e2"
                else:
                    background = "#334155"
                    foreground = "#e2e8f0"

                highlighted_words.append(
                    f'<span style="display:inline-block;'
                    f'background:{background};'
                    f'color:{foreground};'
                    f'padding:5px 8px;'
                    f'margin:4px 3px;'
                    f'border-radius:6px;">{word}</span>'
                )

            st.markdown(
                " ".join(highlighted_words),
                unsafe_allow_html=True
            )

            st.markdown("#### Most Influential Tokens")

            ranked_tokens = sorted(
                explanation["tokens"],
                key=lambda item: abs(item["attribution"]),
                reverse=True
            )

            for item in ranked_tokens[:5]:
                st.write(
                    f'**{item["token"]}** — '
                    f'{item["attribution"]:+.6f}'
                )

            st.caption(
                f"Method: {explanation['method']}"
            )

            st.info(explanation["note"])


        with st.expander("View analyzed message"):
            st.write(text)

        st.divider()
        st.subheader("Human Moderation Review")

        st.write(
            "Review the AI prediction and record an independent "
            "human decision. The original AI prediction will not "
            "be changed."
        )

        analysis_id = st.session_state.last_result["analysis_id"]

        already_reviewed = any(
            review["Analysis ID"] == analysis_id
            for review in st.session_state.moderation_reviews
        )

        if already_reviewed:

            st.success(
                "This analysis has already been reviewed "
                "during the current session."
            )

        else:

            with st.form(f"moderation_review_{analysis_id}"):

                review_decision = st.radio(
                    "Reviewer decision",
                    [
                        "Confirmed",
                        "Incorrect prediction",
                        "Needs more context"
                    ]
                )

                review_notes = st.text_area(
                    "Review notes (optional)",
                    placeholder=(
                        "Explain why you agree or disagree "
                        "with the AI prediction..."
                    ),
                    max_chars=2000
                )

                save_review = st.form_submit_button(
                    "Save Human Review",
                    type="primary",
                    use_container_width=True
                )

                if save_review:

                    review_record = {
                        "Analysis ID": analysis_id,
                        "Timestamp (UTC)": datetime.now(
                            timezone.utc
                        ).isoformat(timespec="seconds"),
                        "Message": text,
                        "AI Prediction": display_category(
                            predicted_category
                        ),
                        "Top Model Score (%)": confidence,
                        "Reviewer Decision": review_decision,
                        "Reviewer Notes": review_notes.strip()
                    }

                    st.session_state.moderation_reviews.insert(
                        0,
                        review_record
                    )

                    st.success(
                        "Human review saved successfully."
                    )

                    st.rerun()




# ==================================================
# TAB 2: BATCH ANALYSIS
# ==================================================

with tab2:

    st.subheader("Analyze Multiple Messages")

    st.write(
        "Upload a CSV file containing messages to analyze multiple "
        "entries in one session."
    )

    st.info(
        "Your CSV must contain a column named 'text' or 'tweet_text'. "
        "A maximum of 500 messages can be processed at once."
    )

    sample_csv = pd.DataFrame({
        "text": [
            "You are doing a great job!",
            "Nobody likes you.",
            "I enjoyed my day with friends."
        ]
    })

    st.download_button(
        "⬇️ Download Sample CSV",
        data=sample_csv.to_csv(index=False).encode("utf-8"),
        file_name="sample_messages.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"]
    )
        # Clear previous results when a different CSV is uploaded
    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        current_file_signature = hashlib.sha256(
            file_bytes
        ).hexdigest()

        previous_file_signature = st.session_state.get(
            "batch_file_signature"
        )

        if current_file_signature != previous_file_signature:

            st.session_state.pop("batch_results", None)

            st.session_state["batch_file_signature"] = (
                current_file_signature
            )

    if uploaded_file is not None:

        try:
            input_df = pd.read_csv(uploaded_file)

            text_column = next(
                (
                    col for col in ["text", "tweet_text"]
                    if col in input_df.columns
                ),
                None
            )

            if text_column is None:
                st.error(
                    "CSV must contain a 'text' or 'tweet_text' column."
                )

            elif len(input_df) == 0:
                st.warning("The uploaded CSV is empty.")

            elif len(input_df) > 500:
                st.error(
                    "Please upload a CSV with 500 or fewer messages."
                )

            else:
                st.write("### Uploaded Data Preview")

                st.dataframe(
                    input_df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "🚀 Analyze All Messages",
                    type="primary",
                    use_container_width=True
                ):

                    try:
                        tokenizer, model, labels = get_model()

                        output_rows = []
                        progress = st.progress(0)
                        status = st.empty()

                        total = len(input_df)

                        for index, row in input_df.iterrows():

                            message = row[text_column]

                            if pd.isna(message) or not str(message).strip():

                                output_rows.append({
                                    "text": "",
                                    "prediction": "Empty input",
                                    "Top Model Score (%)": 0.0
                                })

                            else:

                                result = get_prediction(
                                    str(message),
                                    tokenizer,
                                    model,
                                    labels
                                )

                                output_rows.append({
                                    "text": str(message),
                                    "prediction": display_category(
                                        result["prediction"]
                                    ),
                                    "Top Model Score (%)": result["confidence"],
                                    **{
                                        f"{display_category(category)} (%)": score
                                        for category, score
                                        in result["scores"].items()
                                    }
                                })

                                save_history(str(message), result)

                            progress.progress((index + 1) / total)
                            status.write(
                                f"Processed {index + 1} of {total} messages"
                            )

                        result_df = pd.DataFrame(output_rows)

                        st.session_state.batch_results = result_df

                        status.success("Batch analysis completed!")

                    except Exception as error:
                        st.error(f"Batch analysis failed: {error}")

                if "batch_results" in st.session_state:

                    result_df = st.session_state.batch_results

                    st.subheader("Batch Analysis Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_output = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Analysis Results",
                        data=csv_output,
                        file_name="cyberbullying_batch_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Unable to read CSV: {error}")


# ==================================================
# TAB 3: MODEL PERFORMANCE
# ==================================================


# ==================================================
# TAB 3: MODEL PERFORMANCE
# ==================================================

with tab3:

    st.subheader("📊 Model Performance Overview")

    st.caption(
        "Evaluation results from the recorded DistilBERT "
        "evaluation on the held-out test split."
    )

    # ----------------------------------------------
    # PROFESSIONAL METRIC CARDS
    # ----------------------------------------------

    st.markdown("""
    <style>
    .performance-card {
        background: linear-gradient(145deg, #17283A, #101D2E);
        border: 1px solid #29415B;
        border-radius: 14px;
        padding: 20px 16px;
        text-align: center;
        min-height: 125px;
    }

    .performance-label {
        color: #A9BBD0;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .performance-value {
        font-size: 29px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .performance-description {
        color: #8296AD;
        font-size: 11px;
    }
    </style>
    """, unsafe_allow_html=True)

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.markdown("""
        <div class="performance-card">
            <div class="performance-label">🎯 TEST ACCURACY</div>
            <div class="performance-value" style="color:#FF6B6B;">
                90.04%
            </div>
            <div class="performance-description">
                Overall correct predictions
            </div>
        </div>
        """, unsafe_allow_html=True)

    with metric2:
        st.markdown("""
        <div class="performance-card">
            <div class="performance-label">📈 MACRO F1 SCORE</div>
            <div class="performance-value" style="color:#FBBF24;">
                89.11%
            </div>
            <div class="performance-description">
                Balanced class performance
            </div>
        </div>
        """, unsafe_allow_html=True)

    with metric3:
        st.markdown("""
        <div class="performance-card">
            <div class="performance-label">🗂️ TEST SAMPLES</div>
            <div class="performance-value" style="color:#38BDF8;">
                8,876
            </div>
            <div class="performance-description">
                Held-out evaluation records
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # ----------------------------------------------
    # MODEL COMPARISON
    # ----------------------------------------------

    st.subheader("⚖️ Classical ML vs Transformer Models")

    st.caption(
        "Comparison of recorded accuracy and macro F1 scores."
    )

    comparison_df = pd.DataFrame({
        "Model": [
            "Naive Bayes",
            "Logistic Regression",
            "Linear SVM",
            "DistilBERT"
        ],
        "Accuracy (%)": [
            79.38, 87.58, 88.16, 90.04
        ],
        "Macro F1 (%)": [
            75.97, 86.32, 86.87, 89.11
        ]
    })

    st.dataframe(
        comparison_df.style.format({
            "Accuracy (%)": "{:.2f}%",
            "Macro F1 (%)": "{:.2f}%"
        }).highlight_max(
            subset=["Accuracy (%)", "Macro F1 (%)"],
            color="#174C45"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Model Score Comparison")

    chart_data = comparison_df.set_index("Model")


    st.bar_chart(
    chart_data,
    y=["Accuracy (%)", "Macro F1 (%)"],
    color=["#38BDF8", "#FF6B6B"]
)


    st.divider()

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    st.subheader("🔍 DistilBERT Confusion Matrix")

    confusion_path = MODEL_DIR / "confusion_matrix.png"

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            caption="DistilBERT test-set confusion matrix",
            use_container_width=True
        )

    else:
        st.warning(
            "Confusion matrix image was not found."
        )

    st.divider()




# ----------------------------------------------
# CLASSIFICATION REPORT & CATEGORY ANALYSIS
# ----------------------------------------------

report_path = (
    MODEL_DIR / "results" / "classification_report.csv"
)

st.subheader("📋 Per-Category Classification Report")

if report_path.exists():

    try:
        report_df = pd.read_csv(report_path)

                # Display accuracy separately because it is a single metric
        accuracy_row = report_df[
            report_df["Unnamed: 0"] == "accuracy"
        ]

        if not accuracy_row.empty:
            accuracy_value = float(
                accuracy_row.iloc[0]["precision"]
            )

            st.metric(
                "Held-out Test Accuracy",
                f"{accuracy_value * 100:.2f}%"
            )

        # Keep category-wise and average metrics in the report
        display_report_df = report_df[
            report_df["Unnamed: 0"] != "accuracy"
        ].copy()

        display_report_df = display_report_df.rename(
            columns={
                "Unnamed: 0": "Category",
                "precision": "Precision",
                "recall": "Recall",
                "f1-score": "F1 Score",
                "support": "Support"
            }
        )

        for column in ["Precision", "Recall", "F1 Score"]:
            display_report_df[column] = (
                display_report_df[column] * 100
            ).round(2)

        st.dataframe(
            display_report_df,
            use_container_width=True,
            hide_index=True
        )

        category_df = report_df[
            report_df["Unnamed: 0"].isin([
                "age",
                "ethnicity",
                "gender",
                "not_cyberbullying",
                "other_cyberbullying",
                "religion"
            ])
        ].copy()

        st.divider()
        st.markdown("### 📊 Category-wise Performance")

        category_df = category_df.set_index("Unnamed: 0")

        category_df = category_df[
            ["precision", "recall", "f1-score"]
        ] * 100
        category_df.columns = [
            "Precision (%)",
            "Recall (%)",
            "F1 Score (%)"
        ]

        # Category-wise Performance Chart
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(12, 5))

        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#1F2937")

        categories = category_df.index.tolist()
        metrics = [
            "Precision (%)",
            "Recall (%)",
            "F1 Score (%)"
        ]

        x = np.arange(len(categories))
        width = 0.25

        colors = ["#82C4FF", "#34D399", "#FBBF24"]

        for i, metric in enumerate(metrics):
            ax.bar(
                x + (i - 1) * width,
                category_df[metric],
                width,
                label=metric,
                color=colors[i]
            )

        ax.set_title(
            "Category-wise Model Performance",
            color="white",
            fontsize=14
        )
        ax.set_xlabel("Category", color="white")
        ax.set_ylabel("Score (%)", color="white")

        ax.set_xticks(x)
        ax.set_xticklabels(
            categories,
            rotation=20,
            ha="right",
            color="white"
        )

        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", colors="white")
        ax.grid(
            axis="y",
            color="#4B5563",
            linestyle="--",
            alpha=0.5
        )

        ax.legend(facecolor="#1F2937", labelcolor="white")
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)


        st.divider()

        # Validation Error Analysis
        st.subheader("🧪 Validation Error Analysis")

        validation_error_path = (
            MODEL_DIR / "results" / "validation_analysis"
            / "validation_errors.csv"
        )

        if validation_error_path.exists():
            validation_df = pd.read_csv(validation_error_path)

            st.caption(
                "Analysis of misclassified examples from the validation set. "
                "These are separate from the held-out test-set results."
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Validation Errors", len(validation_df))

            with col2:
                st.metric(
                    "Average Top Score on Errors",
                    f"{validation_df['confidence'].mean():.2f}%"
                )

            with col3:
                high_confidence = (
                    validation_df["confidence"] > 80
                ).sum()
                st.metric(
                    "Errors with Top Score Above 80%",
                    int(high_confidence)
                )

            st.markdown("### Most Common Classification Errors")

            error_pairs = (
                validation_df.groupby(
                    ["actual_label", "predicted_label"]
                )
                .size()
                .reset_index(name="Count")
                .sort_values("Count", ascending=False)
                .head(10)
            )

            error_pairs["Actual Category"] = (
                error_pairs["actual_label"].str.replace(
                    "_", " "
                ).str.title()
            )

            error_pairs["Predicted Category"] = (
                error_pairs["predicted_label"].str.replace(
                    "_", " "
                ).str.title()
            )

            st.dataframe(
                error_pairs[
                    ["Actual Category", "Predicted Category", "Count"]
                ],
                use_container_width=True,
                hide_index=True
            )
            st.markdown("### Explore Misclassified Examples")

            selected_category = st.selectbox(
                "Filter by actual category",
                ["All"] + sorted(
                    validation_df["actual_label"].unique().tolist()
                )
            )

            filtered_errors = validation_df.copy()

            if selected_category != "All":
                filtered_errors = filtered_errors[
                    filtered_errors["actual_label"] == selected_category
                ]

            display_errors = filtered_errors[
                [
                    "tweet_text",
                    "actual_label",
                    "predicted_label",
                    "confidence"
                ]
            ].rename(columns={
                "confidence": "Top Model Score (%)"
            })

            st.dataframe(
                display_errors,
                use_container_width=True,
                hide_index=True
            )
        st.markdown("### 🔍 Category-wise Misclassification Analysis")
        confusion_csv = (
            MODEL_DIR / "results" / "confusion_matrix.csv"
        )

        if confusion_csv.exists():

            matrix_df = pd.read_csv(
                confusion_csv,
                index_col=0
            )

            error_data = []

            for category in matrix_df.index:

                actual_count = int(matrix_df.loc[category].sum())
                correct_count = int(matrix_df.loc[category, category])
                incorrect_count = actual_count - correct_count

                error_data.append({
                    "Category": category.replace(
                        "_", " "
                    ).title(),
                    "Correct Predictions": correct_count,
                    "Incorrect Predictions": incorrect_count,
                    "Total Samples": actual_count
                })

            error_df = pd.DataFrame(error_data)

            st.dataframe(
                error_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("Confusion matrix CSV is not available.")

    except Exception as error:
        st.warning(
            f"Unable to load classification analysis: {error}"
        )

else:
    st.info("Classification report CSV is not available.")

st.divider()


# ==================================================
# TAB 4: ABOUT THE PROJECT
# ==================================================


# ==================================================
# TAB 4: ABOUT THE PROJECT
# ==================================================

with tab4:

    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #101c35, #172b4d);
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #38bdf8;
        margin-bottom: 22px;
    ">
        <h2 style="color:#f8fafc; margin-bottom:8px;">
            🛡️ About CyberShield AI
        </h2>
        <p style="color:#cbd5e1; font-size:16px; line-height:1.7;">
            An AI-powered educational platform that analyzes online text
            and identifies potential cyberbullying categories using
            a fine-tuned DistilBERT transformer model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # PROJECT OVERVIEW
    st.subheader("🎯 Project Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="
            background:#172033;
            padding:18px;
            border-radius:12px;
            min-height:145px;
        ">
            <h4 style="color:#38bdf8;">Problem</h4>
            <p style="color:#d1d5db;">
                Online harassment and cyberbullying can be difficult
                to identify because harmful language varies across
                contexts and communication styles.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background:#172033;
            padding:18px;
            border-radius:12px;
            min-height:145px;
        ">
            <h4 style="color:#34d399;">Objective</h4>
            <p style="color:#d1d5db;">
                Develop a text classification prototype that helps
                identify potentially harmful online language and
                supports further human review.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # CLASSIFICATION CATEGORIES
    st.subheader("🏷️ Classification Categories")

    st.caption(
        "The model predicts one of the following six categories:"
    )

    category_cols = st.columns(3)

    for i, category in enumerate(CATEGORIES):
        with category_cols[i % 3]:
            st.markdown(
                f"""
                <div style="
                    background:#172033;
                    border:1px solid #334155;
                    border-radius:10px;
                    padding:15px;
                    margin-bottom:12px;
                    text-align:center;
                    color:#e2e8f0;
                    font-weight:600;
                ">
                    {display_category(category)}
                </div>
                """,
                unsafe_allow_html=True
            )


    st.divider()

    # TECHNICAL ARCHITECTURE
    st.subheader("⚙️ Technical Architecture")

    architecture_cols = st.columns(3)

    architecture = [
        (
            "📂 Dataset Preparation",
            [
                "Public cyberbullying text dataset",
                "Duplicate and conflicting-label handling",
                "Stratified data splitting"
            ]
        ),
        (
            "🧠 Model Development",
            [
                "TF-IDF classical ML baselines",
                "Fine-tuned DistilBERT transformer",
                "Six-class classification"
            ]
        ),
        (
            "🔍 Prediction Pipeline",
            [
                "Text tokenization",
                "Model inference",
                "Softmax category scores",
                "Result presentation"
            ]
        )
    ]

    for i, (heading, points) in enumerate(architecture):
        with architecture_cols[i]:
            st.markdown(
                f"""
                <div style="
                    background:#172033;
                    border:1px solid #334155;
                    border-radius:12px;
                    padding:17px;
                    min-height:220px;
                ">
                    <h4 style="color:#38bdf8;">{heading}</h4>
                    <ul style="
                        color:#cbd5e1;
                        padding-left:18px;
                        line-height:1.9;
                    ">
                        {''.join(f'<li>{point}</li>' for point in points)}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # DATASET INFORMATION
    st.subheader("📊 Dataset and Model Information")

    info1, info2, info3 = st.columns(3)

    with info1:
        st.metric("Dataset Records", "44,378")

    with info2:
        st.metric("Classification Classes", "6")

    with info3:
        st.metric("Transformer Model", "DistilBERT")

    st.info(
        "The model was trained using a cleaned dataset of 44,378 "
        "records derived from the public Kaggle Cyberbullying "
        "Classification dataset."
    )

    st.markdown(
        "[🔗 View Original Dataset on Kaggle]"
        "(https://www.kaggle.com/datasets/andrewmvd/"
        "cyberbullying-classification)"
    )

    st.divider()

    # RESPONSIBLE AI
    st.subheader("⚖️ Responsible AI and Limitations")

    st.warning("""
    **Important considerations when interpreting predictions:**

    - The system may produce incorrect classifications.
    - Sarcasm, slang, context, and cultural differences can affect results.
    - The dataset may not represent every online community.
    - Softmax model scores are not calibrated probabilities or guarantees of correctness.
    - A prediction is not proof that cyberbullying occurred.
    - Human review is necessary before taking any action.
    """)

    st.success(
        "CyberShield AI is an educational decision-support prototype. "
        "It is not designed to automatically punish users or make "
        "final moderation decisions."
    )
# ==================================================
# TAB 5: MODERATION AUDIT
# ==================================================

with tab5:

    st.subheader("Human Moderation Audit Dashboard")

    st.write(
        "Review AI predictions alongside independent human "
        "decisions. Original model predictions are preserved."
    )

    reviews = st.session_state.moderation_reviews

    if not reviews:

        st.info(
            "No moderation reviews have been recorded yet. "
            "Analyze a message in Text Analysis and submit "
            "a human review to populate this dashboard."
        )

    else:

        review_df = pd.DataFrame(reviews)

        total_reviews = len(review_df)

        confirmed_count = (
            review_df["Reviewer Decision"] == "Confirmed"
        ).sum()

        incorrect_count = (
            review_df["Reviewer Decision"] == "Incorrect prediction"
        ).sum()

        context_count = (
            review_df["Reviewer Decision"] == "Needs more context"
        ).sum()

        st.markdown("### Review Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total_reviews)
        col2.metric("Confirmed", int(confirmed_count))
        col3.metric("Incorrect Predictions", int(incorrect_count))
        col4.metric("Needs More Context", int(context_count))

        st.divider()

        st.markdown("### Human Decision Breakdown")

        decision_summary = pd.DataFrame({
            "Decision": [
                "Confirmed",
                "Incorrect prediction",
                "Needs more context"
            ],
            "Number of Reviews": [
                int(confirmed_count),
                int(incorrect_count),
                int(context_count)
            ]
        })

        st.bar_chart(
            decision_summary.set_index("Decision")
        )

        st.divider()

        st.markdown("### Moderation Review Records")

        st.dataframe(
            review_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = review_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Moderation Audit CSV",
            data=csv_data,
            file_name="cybershield_moderation_audit.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "Audit records are stored in Streamlit session state "
            "and are not permanently saved. Download the CSV if "
            "you need to retain the records."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94a3b8;
        padding:12px;
        font-size:13px;
    ">
        🛡️ <b>CyberShield AI</b>
        <br>
        AI-Powered Cyberbullying Detection
        <br>
        Educational Prototype • Human Review Recommended
    </div>
    """,
    unsafe_allow_html=True
)




