"""Stage 3: build a FAISS index over the fine-tuned SBERT embeddings and retrieve the
top-k most similar (problem, solution) pairs for a new query."""
import os

import numpy as np
import pandas as pd

from src.config import FAISS_INDEX_PATH, MODELS_PATH, PROCESSED_DATA_PATH


def build_index(embeddings):
    import faiss

    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # cosine similarity via inner product on normalized vectors
    index.add(embeddings)
    return index, embeddings


def save_index(index, path=FAISS_INDEX_PATH):
    import faiss

    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)
    print(f"FAISS index saved -> {path}")


def load_index(path=FAISS_INDEX_PATH):
    import faiss

    return faiss.read_index(path)


def retrieve_top_k(index, df, query_embedding, k=5):
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    distances, indices = index.search(np.array([query_embedding]), k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        row = df.iloc[idx]
        results.append({
            "distance": float(dist),
            "problem": row["problem"],
            "solution": row["solution"],
            "level": row.get("level"),
        })
    return results


def visualize_embeddings_tsne(embeddings_sample, labels_sample, save_path=None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.manifold import TSNE

    reduced = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(embeddings_sample)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=labels_sample, palette="tab10", s=60, alpha=0.8)
    plt.title("t-SNE Visualization of Embeddings")
    plt.legend(title="Difficulty Level")
    if save_path:
        plt.savefig(save_path)
    plt.close()


def run_pipeline():
    csv_path = os.path.join(PROCESSED_DATA_PATH, "combined_with_embeddings.csv")
    embeddings_path = os.path.join(MODELS_PATH, "test_embeddings.npy")

    df = pd.read_csv(csv_path).dropna(subset=["combined_text"])
    embeddings = np.load(embeddings_path)

    if len(df) != len(embeddings):
        df = df.head(len(embeddings)).reset_index(drop=True)

    index, embeddings = build_index(embeddings)
    save_index(index)
    return index, df, embeddings


if __name__ == "__main__":
    run_pipeline()
