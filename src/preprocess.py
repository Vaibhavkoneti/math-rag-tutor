"""Stage 1: convert the raw MATH dataset (per-problem JSON files under data/raw/{train,test}/algebra)
into train_algebra.csv / test_algebra.csv, with LaTeX-aware text cleaning and an optional
NLTK lemmatize/stopword pass for downstream NLP use."""
import glob
import json
import os
import re

import pandas as pd

from src.config import (
    CLEANED_DATA_PATH, PROCESSED_DATA_PATH, TEST_RAW_PATH, TRAIN_RAW_PATH, ensure_dirs,
)


def preprocess_latex(text):
    """Convert LaTeX to readable text using sympy, falling back to regex if parsing fails."""
    try:
        from sympy.parsing.latex import parse_latex
        return str(parse_latex(text))
    except Exception:
        text = re.sub(r"\$(.*?)\$", r"\1", text)
        text = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1 over \2", text)
        text = re.sub(r"\^\{(\d+)\}", r"^\1", text)
        text = re.sub(r"\\sqrt\{([^}]*)\}", r"sqrt(\1)", text)
        return text.strip()


def load_json_file(path):
    try:
        with open(path, "r") as f:
            data = json.load(f)
            return {
                "problem": data.get("problem", ""),
                "solution": data.get("solution", ""),
                "level": data.get("level", ""),
                "type": data.get("type", ""),
            }
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


def build_dataframe(json_dir):
    files = glob.glob(os.path.join(json_dir, "*.json"))
    if not files:
        raise ValueError(f"No JSON files found in {json_dir}")
    records = [load_json_file(f) for f in files]
    records = [r for r in records if r and r["problem"] and r["solution"]]
    if not records:
        raise ValueError(f"No valid records found in {json_dir}")

    df = pd.DataFrame(records)
    for col in ["problem", "solution"]:
        df[col] = df[col].apply(preprocess_latex)
    df["input_text"] = df["problem"]
    df["output_text"] = df["solution"]
    return df


def run_raw_to_csv():
    """Step 1: raw MATH json -> train_algebra.csv / test_algebra.csv."""
    ensure_dirs()
    train_df = build_dataframe(TRAIN_RAW_PATH)
    test_df = build_dataframe(TEST_RAW_PATH)

    train_csv = os.path.join(PROCESSED_DATA_PATH, "train_algebra.csv")
    test_csv = os.path.join(PROCESSED_DATA_PATH, "test_algebra.csv")
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    print(f"Saved {len(train_df)} train rows -> {train_csv}")
    print(f"Saved {len(test_df)} test rows -> {test_csv}")
    return train_df, test_df


_LEMMATIZER = None
_STOPWORDS = None


def _nltk_resources():
    global _LEMMATIZER, _STOPWORDS
    if _LEMMATIZER is None:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        for resource in ["punkt", "punkt_tab", "wordnet", "stopwords"]:
            nltk.download(resource, quiet=True)
        _LEMMATIZER = WordNetLemmatizer()
        _STOPWORDS = set(stopwords.words("english"))
    return _LEMMATIZER, _STOPWORDS


def clean_text(text):
    """Tokenize, lemmatize, and strip stopwords/non-alphanumerics for NLP analysis."""
    from nltk.tokenize import word_tokenize

    lemmatizer, stop_words = _nltk_resources()
    text = str(text) if pd.notnull(text) else ""
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    tokens = [re.sub(r"[^a-zA-Z0-9]", "", word) for word in tokens if word not in stop_words and word.strip()]
    return " ".join(t for t in tokens if t)


def run_nltk_cleaning(train_df, test_df):
    """Step 2 (optional): lemmatize/stopword-strip every text column, used for word-frequency EDA."""
    os.makedirs(CLEANED_DATA_PATH, exist_ok=True)

    train_cols = ["problem", "solution", "level", "type", "input_text", "output_text"]
    test_cols = ["problem", "solution", "level", "type"]

    for col in train_cols:
        train_df[col] = train_df[col].apply(clean_text)
    for col in test_cols:
        test_df[col] = test_df[col].apply(clean_text)

    train_path = os.path.join(CLEANED_DATA_PATH, "train_algebra_cleaned.csv")
    test_path = os.path.join(CLEANED_DATA_PATH, "test_algebra_cleaned.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved cleaned train -> {train_path}")
    print(f"Saved cleaned test -> {test_path}")
    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = run_raw_to_csv()
    run_nltk_cleaning(train_df, test_df)
