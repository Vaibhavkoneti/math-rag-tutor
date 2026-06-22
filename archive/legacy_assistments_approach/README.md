# Legacy approach (superseded)

Early prototype of the tutoring system built on the ASSISTments 2012-2013 student-response
dataset (`Dataset/2012-2013-data-with-predictions-4-final.csv`, ~3GB, git-ignored). Used KMeans
clustering over SBERT embeddings of student answers, and FLAN-T5-small for feedback generation.

This direction was abandoned in favor of the MATH-dataset RAG tutor in `src/` and
`notebooks/thesis_pipeline_reference.ipynb`, which is what the dissertation results and report
figures (`EDA/`, `Preprocess/`, `training/`, `Val/`) are based on. Kept here for reference only —
not part of the active pipeline.
