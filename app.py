"""Gradio front-end for the Math RAG Tutor: retrieves similar solved problems via FAISS,
then generates a personalized, level-aware explanation with Mistral-7B-Instruct."""
import os

import gradio as gr
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src import generate, retrieve
from src.config import MODELS_PATH, PROCESSED_DATA_PATH

HF_TOKEN = os.environ.get("HF_TOKEN")


def load_pipeline():
    sbert_model = SentenceTransformer(os.path.join(MODELS_PATH, "final_model"))
    df = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "combined_with_embeddings.csv"))
    embeddings = np.load(os.path.join(MODELS_PATH, "test_embeddings.npy"))
    if len(df) != len(embeddings):
        df = df.head(len(embeddings)).reset_index(drop=True)
    index, embeddings = retrieve.build_index(embeddings)
    tokenizer, gen_model = generate.load_generator(HF_TOKEN)
    return sbert_model, df, index, tokenizer, gen_model


SBERT_MODEL, DF, INDEX, TOKENIZER, GEN_MODEL = load_pipeline()


def solve_math_problem(query):
    query_embedding = SBERT_MODEL.encode([query], convert_to_numpy=True)[0]
    retrieved_examples = retrieve.retrieve_top_k(INDEX, DF, query_embedding, k=5)
    answer = generate.rag_generate_answer(TOKENIZER, GEN_MODEL, SBERT_MODEL, query, retrieved_examples)

    memory_trace = ""
    if generate.learner_memory:
        memory_trace = "Past Interactions:\n" + "\n".join(
            f"{i}. Q: {m['query']}\n   A: {m['response']}\n"
            for i, m in enumerate(generate.learner_memory[-3:], start=1)
        )

    example_text = "Retrieved Examples:\n" + "\n".join(
        f"\n{i + 1}. Problem: {ex['problem']}\n   Solution: {ex['solution']}"
        for i, ex in enumerate(retrieved_examples[:3])
    )

    status = f"Learner Level: {generate.estimate_learner_level().capitalize()}"
    return answer, memory_trace, example_text, status


interface = gr.Interface(
    fn=solve_math_problem,
    inputs=gr.Textbox(lines=2, placeholder="Enter a math problem...", label="Math Problem"),
    outputs=[
        gr.Textbox(label="Final Answer"),
        gr.Textbox(label="Past Interactions", lines=10),
        gr.Textbox(label="Retrieved Examples", lines=10),
        gr.Text(label="Learner Understanding Level"),
    ],
    title="Personalized Math Tutor",
    description="Ask a math question and watch how the system personalizes its explanation based on your learning history.",
)

if __name__ == "__main__":
    interface.launch()
