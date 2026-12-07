from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "Data" / "results"
VECTOR_PATH = PROCESSED_DIR / "text_vectorizer.keras"
MODEL_PATH = RESULTS_DIR / "best_model.keras"
CONFIG_PATH = PROCESSED_DIR / "preprocessing_config.json"


def normalize_text(text: str) -> str:
    """Keep inference normalization identical to Preprocessing.ipynb."""
    text = html.unescape(text).lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading the saved classifier…")
def load_assets():
    missing = [path for path in (VECTOR_PATH, MODEL_PATH, CONFIG_PATH) if not path.is_file()]
    if missing:
        names = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise FileNotFoundError(names)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    label_to_id = config["label_to_id"]
    class_names = [name for name, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    vectorizer = tf.keras.models.load_model(VECTOR_PATH, compile=False)
    classifier = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return vectorizer, classifier, class_names


def predict_article(text: str, vectorizer, classifier, class_names: list[str]):
    cleaned = normalize_text(text)
    if not cleaned:
        raise ValueError("The article is empty after text cleaning.")

    token_ids = vectorizer(tf.constant([cleaned]))
    probabilities = classifier.predict(token_ids, verbose=0)[0]
    if probabilities.shape != (len(class_names),):
        raise ValueError("The saved model output does not match the saved class mapping.")
    return int(np.argmax(probabilities)), probabilities


def main() -> None:
    st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="centered")
    st.title("AG News article classifier")
    st.write("Classify an article as World, Sports, Business, or Sci/Tech.")

    try:
        vectorizer, classifier, class_names = load_assets()
    except (FileNotFoundError, KeyError, OSError, ValueError) as error:
        st.error("The trained model files are not ready yet.")
        st.code(str(error))
        st.info(
            "Run Preprocessing.ipynb, Experiment1_Embedding.ipynb, "
            "Experiment2_Word2Vec.ipynb, then Evaluation.ipynb. "
            "Evaluation.ipynb selects and saves best_model.keras."
        )
        st.stop()

    input_mode = st.radio("Article source", ("Paste text", "Upload a .txt file"), horizontal=True)
    with st.form("prediction_form"):
        article_text = ""
        if input_mode == "Paste text":
            article_text = st.text_area("Article", height=220, placeholder="Paste the article here…")
        else:
            uploaded = st.file_uploader("Choose a UTF-8 text file", type=["txt"])
            if uploaded is not None:
                article_text = uploaded.getvalue().decode("utf-8", errors="replace")
        submitted = st.form_submit_button("Classify article", type="primary")

    if submitted:
        if not article_text.strip():
            st.warning("Enter or upload an article first.")
            return
        try:
            predicted_id, probabilities = predict_article(
                article_text, vectorizer, classifier, class_names
            )
        except (ValueError, tf.errors.OpError) as error:
            st.error(f"Could not classify this article: {error}")
            return

        st.subheader(f"Predicted category: {class_names[predicted_id]}")
        probability_table = pd.DataFrame(
            {"Probability": probabilities}, index=class_names
        ).sort_values("Probability", ascending=False)
        st.bar_chart(probability_table, x_label="Category", y_label="Probability")
        st.dataframe(
            probability_table.style.format({"Probability": "{:.1%}"}),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()