# Math RAG Tutor

Personalized math tutoring system built for an M.Sc. Data Analytics dissertation (BSBI/UCA).
Given a math problem, the system retrieves similar solved problems from the MATH dataset
(algebra, Levels 1-5) via a fine-tuned SBERT + FAISS retriever, then generates a step-by-step,
learner-level-aware explanation with Mistral-7B-Instruct, served through a Gradio interface.

## Pipeline

1. **`src/preprocess.py`** — raw MATH JSON files (`data/raw/{train,test}/algebra/*.json`) →
   LaTeX-aware cleaning (sympy) → `train_algebra.csv` / `test_algebra.csv`, plus an optional
   NLTK lemmatize/stopword pass for word-frequency analysis.
2. **`src/eda.py`** — problem/solution length, difficulty-level distribution, LaTeX usage,
   word cloud, top word frequency (see `reports/eda/`, `reports/preprocess/`).
3. **`src/embed_finetune.py`** — fine-tunes `AnReu/math_pretrained_bert` in two phases (triplet
   loss, then contrastive loss) so problems of similar difficulty embed close together.
4. **`src/retrieve.py`** — builds a FAISS index over the fine-tuned embeddings; `retrieve_top_k`
   returns the most similar (problem, solution) pairs for a query.
5. **`src/generate.py`** — RAG generation with Mistral-7B-Instruct (4-bit quantized), with a
   cross-session "learner memory" that personalizes explanations to estimated skill level.
6. **`src/evaluate.py`** — retrieval accuracy@k, BERTScore and ROUGE for generated-answer quality.
7. **`app.py`** — Gradio front-end wiring the full retrieve → generate flow together.

`notebooks/thesis_pipeline_reference.ipynb` is the original Colab notebook these modules were
extracted from, kept for reference/reproducibility of the dissertation results.

## Setup

```bash
pip install -r requirements.txt
export THESIS_DATA_DIR=/path/to/data   # defaults to ./data
export HF_TOKEN=hf_...                  # required for Mistral-7B-Instruct
```

Expected raw data layout (not included in this repo — see `archive/` for the legacy attempt):

```
data/raw/train/algebra/*.json
data/raw/test/algebra/*.json
```

Run the pipeline stages in order:

```bash
python -m src.preprocess
python -m src.eda
python -m src.embed_finetune
python -m src.retrieve
python app.py   # launches the Gradio tutor
```

## Repo layout

- `src/` — pipeline modules (see above)
- `app.py` — Gradio app
- `notebooks/` — reference Colab notebook for the final pipeline
- `reports/` — result figures referenced in the dissertation (EDA, preprocessing, training, validation)
- `archive/` — earlier/abandoned approach (ASSISTments dataset) and exploratory hyperparameter
  iterations, kept for provenance only — see the `README.md` in each subfolder
