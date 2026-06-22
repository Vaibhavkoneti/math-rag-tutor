"""Exploratory data analysis on train_algebra.csv: problem/solution length, level distribution,
LaTeX usage, word cloud, and top word frequency. Produces the plots saved under reports/."""
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import GRAPHS_PATH, TRAIN_CSV


def show_basic_stats(df):
    print(df.info())
    print(df.head(3))


def plot_problem_length(df, save_path):
    df["problem_length"] = df["problem"].apply(lambda x: len(str(x).split()))
    plt.figure(figsize=(10, 6))
    sns.histplot(df["problem_length"], bins=30)
    plt.title("Distribution of Problem Length (Words)")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(save_path, "problem_length.png"), bbox_inches="tight")
    plt.close()


def plot_level_distribution(df, save_path):
    if "level" not in df.columns:
        return
    level_counts = df["level"].value_counts(dropna=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=level_counts.index, y=level_counts.values)
    plt.title("Distribution of Problem Levels")
    plt.xlabel("Level")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(save_path, "level_distribution.png"), bbox_inches="tight")
    plt.close()


def plot_latex_usage(df, save_path):
    has_latex = df["problem"].str.contains(r"\$|\\frac|\\sqrt", regex=True, na=False)
    counts = [(~has_latex).sum(), has_latex.sum()]
    plt.figure(figsize=(8, 6))
    plt.pie(counts, labels=["No LaTeX", "Has LaTeX"], autopct="%1.1f%%", startangle=90,
            colors=["#66b3ff", "#99ff99"])
    plt.title("LaTeX Usage in Problems")
    plt.savefig(os.path.join(save_path, "latex_usage.png"), bbox_inches="tight")
    plt.close()


def plot_solution_length(df, save_path):
    df["solution_length"] = df["solution"].apply(lambda x: len(str(x).split()))
    plt.figure(figsize=(10, 6))
    sns.histplot(df["solution_length"], bins=30)
    plt.title("Distribution of Solution Length (Words)")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(save_path, "solution_length.png"), bbox_inches="tight")
    plt.close()


def plot_word_cloud(df, save_path):
    from wordcloud import WordCloud

    all_text = " ".join(df["problem"].astype(str))
    wc = WordCloud(width=800, height=400, background_color="white").generate(all_text)
    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of Problems")
    plt.savefig(os.path.join(save_path, "wordcloud_problems.png"), bbox_inches="tight")
    plt.close()


def plot_top_words(df, save_path, top_n=20):
    def extract_words(text):
        return re.findall(r"\b[a-zA-Z]{3,}\b", str(text).lower())

    all_words = [w for text in df["problem"] for w in extract_words(text)]
    word_freq = pd.Series(Counter(all_words)).sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    word_freq.plot(kind="barh", color="skyblue")
    plt.title(f"Top {top_n} Most Frequent Words in Problems")
    plt.xlabel("Frequency")
    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(save_path, "top_words.png"), bbox_inches="tight")
    plt.close()


def run_eda(df=None, output_dir=None):
    output_dir = output_dir or GRAPHS_PATH
    os.makedirs(output_dir, exist_ok=True)
    df = df if df is not None else pd.read_csv(TRAIN_CSV)

    show_basic_stats(df)
    plot_problem_length(df, output_dir)
    plot_level_distribution(df, output_dir)
    plot_latex_usage(df, output_dir)
    plot_solution_length(df, output_dir)
    plot_word_cloud(df, output_dir)
    plot_top_words(df, output_dir)
    print(f"EDA plots saved to {output_dir}")


if __name__ == "__main__":
    run_eda()
