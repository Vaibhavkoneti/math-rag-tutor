"""Stage 2: fine-tune a math-domain SBERT model (AnReu/math_pretrained_bert) in two phases
(triplet loss, then contrastive loss) so that problems of similar difficulty level embed
close together, then attach the resulting embeddings to the full dataset."""
import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import LEVEL_MAP, MODELS_PATH, PROCESSED_DATA_PATH, TEST_CSV, TRAIN_CSV, ensure_dirs

warnings.filterwarnings("ignore")

BASE_MODEL = "AnReu/math_pretrained_bert"


def clean_math_text(text):
    """Strip LaTeX/markup and label-leaking words ('solve', 'find', ...) before embedding."""
    import re

    if not isinstance(text, str) or pd.isna(text):
        return ""
    text = re.sub(r"\$.*?\$", "", text)
    text = re.sub(r"\\text\{.*?\}", "", text)
    text = re.sub(r"[{}]", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = re.sub(r"[^\w\s.]", " ", text)
    text = re.sub(r"\b(problem|solve|find|question|example|difficulty)\b", "", text.lower())
    return " ".join(text.split())


def load_datasets():
    train_df = pd.read_csv(TRAIN_CSV, on_bad_lines="skip")
    test_df = pd.read_csv(TEST_CSV, on_bad_lines="skip")

    train_df["combined_text"] = train_df.apply(
        lambda row: f"{clean_math_text(row.problem)} [SEP] {clean_math_text(row.solution)}", axis=1)
    test_df["combined_text"] = test_df.apply(
        lambda row: f"{clean_math_text(row.problem)} [SEP] {clean_math_text(row.solution)}", axis=1)

    train_df["level_num"] = train_df["level"].map(LEVEL_MAP)
    test_df["level_num"] = test_df["level"].map(LEVEL_MAP)

    train_df, val_df = train_test_split(
        train_df, test_size=0.2, stratify=train_df["level"], random_state=42, shuffle=True)

    train_problems = set(train_df["problem"].str.strip().str.lower())
    val_df = val_df[~val_df["problem"].str.strip().str.lower().isin(train_problems)]
    test_df = test_df[~test_df["problem"].str.strip().str.lower().isin(train_problems)]

    print(f"Train: {train_df.shape}, Validation: {val_df.shape}, Test: {test_df.shape}")
    return train_df, val_df, test_df


def create_triplets(df, num_per_level=1500):
    """Anchor/positive from the same difficulty level, negative from a different level."""
    from sentence_transformers import InputExample

    triplets = []
    groups = df.groupby("level")["combined_text"].apply(list).to_dict()
    all_levels = list(groups.keys())

    for anchor_level in groups:
        anchors = groups[anchor_level]
        other_levels = [l for l in all_levels if l != anchor_level]
        for _ in range(num_per_level):
            anchor = np.random.choice(anchors)
            pos_candidates = [p for p in anchors if p != anchor]
            if not pos_candidates:
                continue
            pos = np.random.choice(pos_candidates)
            neg_level = np.random.choice(other_levels)
            neg = np.random.choice(groups[neg_level])
            triplets.append(InputExample(texts=[anchor, pos, neg]))

    print(f"Created {len(triplets)} triplet examples")
    return triplets


def create_contrastive_pairs(df, num_per_level=1000):
    from sentence_transformers import InputExample

    pairs = []
    for level_name, group in df.groupby("level"):
        same_level = group["combined_text"].tolist()
        other_level = df[df["level"] != level_name]["combined_text"].tolist()
        for _ in range(num_per_level):
            anchor = np.random.choice(same_level)
            pos = np.random.choice([x for x in same_level if x != anchor])
            neg = np.random.choice(other_level)
            pairs.append(InputExample(texts=[anchor, pos], label=1))
            pairs.append(InputExample(texts=[anchor, neg], label=0))

    print(f"Created {len(pairs)} contrastive pairs")
    return pairs


def fine_tune_with_triplet(model_name, train_df, val_df, batch_size=16, epochs=5, config_name="triplet"):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.evaluation import TripletEvaluator
    from sentence_transformers.losses import TripletLoss

    train_triplets = create_triplets(train_df, num_per_level=1500)
    val_triplets = create_triplets(val_df, num_per_level=1000)

    model = SentenceTransformer(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    train_dataloader = DataLoader(train_triplets, shuffle=True, batch_size=batch_size)
    train_loss = TripletLoss(model)
    evaluator = TripletEvaluator.from_input_examples(val_triplets, name="val")

    best_score = 0.0

    def callback(score, epoch, steps):
        nonlocal best_score
        print(f"Epoch {epoch:.2f}, Step {steps}, Val Score: {score:.4f}")
        if score > best_score:
            best_score = score
            model.save(os.path.join(MODELS_PATH, f"{config_name}_best"))

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        evaluation_steps=100,
        epochs=epochs,
        output_path=os.path.join(MODELS_PATH, config_name),
        warmup_steps=100,
        optimizer_params={"lr": 2e-5},
        weight_decay=0.01,
        use_amp=True,
        checkpoint_save_steps=200,
        callback=callback,
        show_progress_bar=True,
        save_best_model=True,
    )
    model.save(os.path.join(MODELS_PATH, f"{config_name}_final"))
    return model


def fine_tune_with_contrastive(model, train_df, val_df, batch_size=16, epochs=5, config_name="contrastive"):
    from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
    from sentence_transformers.losses import ContrastiveLoss

    train_pairs = create_contrastive_pairs(train_df, num_per_level=1000)
    val_pairs = create_contrastive_pairs(val_df, num_per_level=500)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    labels = [ex.label for ex in train_pairs]
    class_counts = Counter(labels)
    weights = [1.0 / class_counts[label] for label in labels]
    sampler = WeightedRandomSampler(weights, len(train_pairs), replacement=True)

    train_dataloader = DataLoader(train_pairs, sampler=sampler, batch_size=batch_size)
    train_loss = ContrastiveLoss(model, margin=2.0)
    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(val_pairs, name="val")

    best_score = 0.0

    def callback(score, epoch, steps):
        nonlocal best_score
        print(f"Epoch {epoch:.2f}, Step {steps}, Val Score: {score:.4f}")
        if score > best_score:
            best_score = score
            model.save(os.path.join(MODELS_PATH, f"{config_name}_best"))

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        evaluation_steps=100,
        epochs=epochs,
        output_path=os.path.join(MODELS_PATH, config_name),
        warmup_steps=100,
        optimizer_params={"lr": 1e-5},
        weight_decay=0.01,
        use_amp=True,
        checkpoint_save_steps=200,
        callback=callback,
        show_progress_bar=True,
        save_best_model=True,
    )
    model.save(os.path.join(MODELS_PATH, f"{config_name}_final"))
    return model


def visualize_embeddings_tsne(embeddings, labels, title, save_path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    reduced = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(embeddings)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=labels, palette="tab10", s=50, alpha=0.7)
    plt.title(title)
    plt.legend(title="Level")
    plt.savefig(save_path)
    plt.close()


def save_combined_with_embeddings(model, df, filename="combined_with_embeddings.csv"):
    embeddings = model.encode(df["combined_text"].tolist(), show_progress_bar=True)
    df["embedding"] = list(embeddings)
    out_path = os.path.join(PROCESSED_DATA_PATH, filename)
    df.to_csv(out_path, index=False)
    print(f"Saved combined dataset with embeddings -> {out_path}")
    return df


def run_pipeline():
    ensure_dirs()
    train_df, val_df, test_df = load_datasets()

    triplet_model = fine_tune_with_triplet(BASE_MODEL, train_df, val_df, epochs=5)
    final_model = fine_tune_with_contrastive(triplet_model, train_df, val_df, epochs=5)
    final_model.save(os.path.join(MODELS_PATH, "final_model"))

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    save_combined_with_embeddings(final_model, full_df)

    test_embeddings = final_model.encode(test_df["combined_text"].tolist(), show_progress_bar=True)
    np.save(os.path.join(MODELS_PATH, "test_embeddings.npy"), test_embeddings)
    return final_model, full_df


if __name__ == "__main__":
    run_pipeline()
