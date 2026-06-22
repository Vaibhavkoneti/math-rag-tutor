"""Stage 5: evaluation metrics for the RAG tutor — retrieval accuracy@k, plus BERTScore/ROUGE
for generated-answer quality against reference solutions."""
import numpy as np
import pandas as pd


def evaluate_retrieval_accuracy(df, index, embeddings, k=5):
    """Fraction of rows whose own problem text is recovered within the top-k of its own embedding
    (sanity check that the index round-trips); for held-out queries, compare against ground truth instead."""
    correct = 0
    total = len(df)
    for idx, row in df.iterrows():
        query_embedding = embeddings[idx]
        _, indices = index.search(np.array([query_embedding]), k)
        retrieved_problems = df.iloc[indices[0]]["problem"].tolist()
        if row["problem"] in retrieved_problems:
            correct += 1
    accuracy = correct / total
    print(f"Retrieval Accuracy @k={k}: {accuracy * 100:.2f}%")
    return accuracy


def evaluate_answer_quality(candidates, references):
    from bert_score import score as bert_score
    from rouge_score import rouge_scorer

    P, R, F1 = bert_score(candidates, references, lang="en")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rouge_scores = [scorer.score(gen, ref) for gen, ref in zip(candidates, references)]

    return {
        "bert_score_f1": F1.mean().item(),
        "rouge1": float(np.mean([s["rouge1"].fmeasure for s in rouge_scores])),
        "rougeL": float(np.mean([s["rougeL"].fmeasure for s in rouge_scores])),
    }


def log_interaction(log_path, query, generated_answer, reference_answer, retrieved_count, metrics):
    row = {
        "query": query,
        "generated_answer": generated_answer,
        "reference_answer": reference_answer,
        "retrieved_count": retrieved_count,
        "bert_score": metrics["bert_score_f1"],
        "rouge1": metrics["rouge1"],
        "rougeL": metrics["rougeL"],
    }
    df_log = pd.DataFrame([row])
    df_log.to_csv(log_path, mode="a", header=not __import__("os").path.exists(log_path), index=False)
    print(f"Interaction logged -> {log_path}")
