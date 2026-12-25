
import streamlit as st
import json
import math
import re
import csv
import pandas as pd

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Stress Detector | AI Dashboard",
    page_icon="🧠",
    layout="wide"
)


# ==================================================
# 2. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    with open("stress_model.json", "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
except (FileNotFoundError, json.JSONDecodeError) as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# ==================================================
# 3. TEXT PREPROCESSING
# ==================================================

def tokenize(text):
    return re.findall(r"\b[a-z]+\b", str(text).lower())


# ==================================================
# 4. NAIVE BAYES PREDICTION
# ==================================================


def predict_text(text):

    words = tokenize(text)

    if not words:
        return None, 0.0

    vocabulary = set(model["vocabulary"])

    # Keep only words found in the training vocabulary
    known_words = [
        word for word in words
        if word in vocabulary
    ]

    # Do not predict if no known words are available
    if not known_words:
        return None, 0.0

    classes = model["class_counts"]
    total_samples = model["total_samples"]
    vocabulary_size = len(vocabulary)

    scores = {}

    for label, class_count in classes.items():

        score = math.log(class_count / total_samples)

        total_words = model["total_words"][label]

        for word in known_words:

            word_count = model["word_counts"][label].get(word, 0)

            probability = (
                word_count + 1
            ) / (
                total_words + vocabulary_size
            )

            score += math.log(probability)

        scores[label] = score

    prediction = max(scores, key=scores.get)

    maximum = max(scores.values())

    probabilities = {
        label: math.exp(score - maximum)
        for label, score in scores.items()
    }

    total = sum(probabilities.values())

    model_score = probabilities[prediction] / total

    return prediction, model_score


# ==================================================
# 5. MODEL EVALUATION
# ==================================================

def evaluate_model():

    try:

        with open("test_dataset.csv", "r", encoding="utf-8") as file:
            test_data = list(csv.DictReader(file))

        actual = []
        predicted = []

        for item in test_data:

            text_value = item.get("text", "").strip()
            actual_label = item.get("label", "").strip()

            if not text_value or not actual_label:
                continue

            prediction, _ = predict_text(text_value)

            if prediction is not None:
                actual.append(actual_label)
                predicted.append(prediction)

        if not actual:
            return None

        correct = sum(
            a == p for a, p in zip(actual, predicted)
        )

        accuracy = correct / len(actual)

        labels = sorted(set(actual) | set(predicted))

        report = {}

        for label in labels:

            tp = sum(
                a == label and p == label
                for a, p in zip(actual, predicted)
            )

            fp = sum(
                a != label and p == label
                for a, p in zip(actual, predicted)
            )

            fn = sum(
                a == label and p != label
                for a, p in zip(actual, predicted)
            )

            precision = (
                tp / (tp + fp)
                if tp + fp else 0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn else 0
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            )

            report[label] = {
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1
            }

        matrix = []

        for label in labels:

            row = {"Actual": label}

            for predicted_label in labels:

                count = sum(
                    a == label and p == predicted_label
                    for a, p in zip(actual, predicted)
                )

                row[predicted_label] = count

            matrix.append(row)

        return {
            "accuracy": accuracy,
            "report": report,
            "matrix": matrix,
            "total": len(actual)
        }

    except (FileNotFoundError, csv.Error):
        return None


# ==================================================
# 6. DASHBOARD HEADER
# ==================================================

st.title("🧠 Stress Detector")

st.subheader("AI-Powered Academic Text Classification")

st.write(
    "An experimental Natural Language Processing application "
    "using a Multinomial Naive Bayes classifier."
)

st.warning(
    "Educational demonstration only. This application identifies "
    "patterns in academic-workload text. It is not a medical or "
    "psychological assessment."
)


# ==================================================
# 7. SIDEBAR
# ==================================================

st.sidebar.title("Project Information")

st.sidebar.write("**Algorithm:** Multinomial Naive Bayes")
st.sidebar.write("**Language:** Python")
st.sidebar.write("**Interface:** Streamlit")
st.sidebar.write("**Technique:** Natural Language Processing")

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.metric(
    "Training Samples",
    model["total_samples"]
)

st.sidebar.metric(
    "Vocabulary Size",
    len(model["vocabulary"])
)


# ==================================================
# 8. APPLICATION TABS
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "Text Analysis",
    "Batch Analysis",
    "Model Performance"
])


# ==================================================
# 9. TAB 1: TEXT ANALYSIS
# ==================================================

with tab1:

    st.header("Individual Text Analysis")

    st.write(
        "Enter a sample academic-workload sentence "
        "to classify its text pattern."
    )

    user_text = st.text_area(
        "Enter your text",
        placeholder="Example: I have several assignments due this week...",
        height=130
    )

    if st.button("Analyze Text", type="primary"):

        if user_text.strip():

            prediction, score = predict_text(user_text)

            if prediction is not None:

                st.divider()

                st.subheader("Analysis Result")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Category",
                        prediction
                    )

                with col2:
                    st.metric(
                        "Model Score",
                        f"{score * 100:.2f}%"
                    )

                st.progress(score)

                st.caption(
                    "The model score is not calibrated confidence "
                    "and does not measure real-world accuracy."
                )

                st.success("Text classification completed.")

            else:
                st.warning("Please enter meaningful text.")

        else:
            st.warning("Please enter some text.")


# ==================================================
# 10. TAB 2: BATCH ANALYSIS
# ==================================================

with tab2:

    st.header("Batch Text Analysis")

    st.write(
        "Upload a CSV file with a column named 'text' "
        "to classify multiple sentences."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file)

            if "text" not in batch_data.columns:

                st.error(
                    "The uploaded CSV must contain a 'text' column."
                )

            elif batch_data.empty:

                st.warning("The uploaded CSV contains no data.")

            else:

                st.write(
                    f"Number of uploaded records: {len(batch_data)}"
                )

                if st.button(
                    "Analyze Uploaded Data",
                    type="primary"
                ):

                    results = []

                    for text_value in batch_data["text"].fillna(""):

                        prediction, score = predict_text(text_value)

                        results.append({
                            "Text": text_value,
                            "Predicted Category": prediction or "Invalid",
                            "Model Score (%)": round(score * 100, 2)
                        })

                    result_df = pd.DataFrame(results)

                    st.subheader("Batch Prediction Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="prediction_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Unable to process the uploaded file: {error}"
            )


# ==================================================
# 11. TAB 3: MODEL PERFORMANCE
# ==================================================

with tab3:

    st.header("Model Performance Dashboard")

    evaluation = evaluate_model()

    if evaluation is None:

        st.warning(
            "Evaluation data unavailable. "
            "Please check test_dataset.csv."
        )

    else:

        # Overall metrics

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Test Accuracy",
                f"{evaluation['accuracy'] * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Test Samples",
                evaluation["total"]
            )

        st.caption(
            "Results are based on the small demonstration test dataset "
            "and do not establish real-world model performance."
        )

        st.divider()

        # Classification report

        st.subheader("Classification Report")

        report_df = pd.DataFrame(
            evaluation["report"]
        ).T

        report_percent = (report_df * 100).round(2)

        st.dataframe(
            report_percent,
            use_container_width=True
        )

        st.caption("Metric values are displayed as percentages.")

        # Metrics chart

        st.subheader("Performance Metrics Visualization")

        st.bar_chart(
            report_percent,
            y_label="Score (%)",
            height=300
        )

        st.divider()

        # Confusion matrix

        st.subheader("Confusion Matrix")

        matrix_df = pd.DataFrame(
            evaluation["matrix"]
        )

        matrix_df = matrix_df.set_index("Actual")

        st.dataframe(
            matrix_df,
            use_container_width=True
        )

        # Confusion matrix chart

        st.subheader("Confusion Matrix Visualization")

        st.bar_chart(
            matrix_df,
            y_label="Number of predictions",
            height=300,
            stack=None
        )

        st.divider()

        # Download reports

        st.subheader("Download Evaluation Reports")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Classification Report",
                data=report_percent.to_csv().encode("utf-8"),
                file_name="classification_report.csv",
                mime="text/csv"
            )

        with col2:

            st.download_button(
                "Download Confusion Matrix",
                data=matrix_df.to_csv().encode("utf-8"),
                file_name="confusion_matrix.csv",
                mime="text/csv"
            )

        st.divider()

        # Model architecture

        st.subheader("Model Architecture")

        st.write("""
        1. Input academic text.
        2. Convert text into lowercase tokens.
        3. Extract word frequencies.
        4. Calculate Naive Bayes probabilities.
        5. Apply Laplace smoothing.
        6. Predict the most likely text category.
        7. Evaluate predictions using classification metrics.
        """)


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "Stress Detector | AI/ML Portfolio Project | "
    "Python | NLP | Naive Bayes | Streamlit"
)
