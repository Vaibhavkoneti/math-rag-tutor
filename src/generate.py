"""Stage 4: retrieval-augmented generation with Mistral-7B-Instruct (4-bit quantized), plus a
lightweight cross-session "learner memory" that personalizes explanations to the student's level."""
import re

import numpy as np
import torch

GEN_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

# Cross-session memory of past interactions, used to estimate learner level and add continuity.
learner_memory = []


def load_generator(hf_token):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL_NAME, token=hf_token, quantization_config=quant_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model


def clean_final_answer(text):
    """Pull the boxed answer out of a generated explanation, or fall back to the last numeric line."""
    boxed_match = re.search(r"\\boxed\{([^}]*)\}", text)
    if boxed_match:
        return boxed_match.group(1).strip()

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in reversed(lines):
        if "=" in line or any(char.isdigit() for char in line):
            return line.strip()
    return "Answer not found"


def add_to_memory(sbert_model, query, response, knowledge_level="intermediate"):
    query_embedding = sbert_model.encode([query], convert_to_numpy=True)[0]
    learner_memory.append({
        "query": query, "response": response, "embedding": query_embedding, "knowledge_level": knowledge_level,
    })


def retrieve_from_memory(current_query_embedding, top_k=3):
    if not learner_memory:
        return []
    from sentence_transformers import util

    scores = [float(util.cos_sim(current_query_embedding, mem["embedding"])) for mem in learner_memory]
    indices = np.argsort(scores)[-top_k:][::-1]
    return [learner_memory[i] for i in indices]


def estimate_learner_level():
    if len(learner_memory) < 2:
        return "beginner"
    recent = [m["knowledge_level"] for m in learner_memory[-5:]]
    if all(l == "advanced" for l in recent):
        return "advanced"
    if all(l in ("intermediate", "advanced") for l in recent):
        return "intermediate"
    return "beginner"


def rag_generate_answer(tokenizer, model, sbert_model, query, retrieved_examples, max_new_tokens=300):
    """Build a level-aware, memory-aware prompt, generate with Mistral, and log the interaction."""
    query_embedding = sbert_model.encode([query], convert_to_numpy=True)[0]
    learner_level = estimate_learner_level()
    memory_items = retrieve_from_memory(query_embedding)

    messages = [
        {"role": "system", "content": f"You are an AI tutor. Tailor explanations to learner level: {learner_level}"},
        {"role": "user", "content": f"Solve this problem:\n{query}\n\n"},
    ]
    if memory_items:
        messages[1]["content"] += "\nBased on what you've previously learned:\n"
        for item in memory_items:
            messages[1]["content"] += f"\nQuestion: {item['query']}\nResponse: {item['response']}"

    messages[1]["content"] += "\n\nUse these examples to help:\n"
    for idx, ex in enumerate(retrieved_examples):
        messages[1]["content"] += f"\nExample {idx + 1}:\nProblem: {ex['problem']}\nSolution: {ex['solution']}"

    hint = {
        "beginner": "Since you're just starting out, explain step-by-step.",
        "intermediate": "Let's walk through the logic together.",
        "advanced": "Here's a concise breakdown.",
    }[learner_level]
    messages[1]["content"] += f"\n\n{hint}\n\nFinal Answer:"

    input_text = tokenizer.apply_chat_template(messages, tokenize=False)
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    cleaned = clean_final_answer(answer)
    add_to_memory(sbert_model, query, cleaned, learner_level)
    return cleaned
