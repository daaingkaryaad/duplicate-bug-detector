import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("BUG_DETECTOR_DATA_DIR", str(ROOT_DIR / "data"))).expanduser()
BUGS_PATH = DATA_DIR / "eclipse.csv"
EMBEDDINGS_PATH = DATA_DIR / "eclipse_minilm_embeddings.npy"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
METADATA_FIELDS = ("component", "product", "version")


def load_bugs(path=BUGS_PATH):
    bugs = pd.read_csv(
        path,
        usecols=["id", "short_desc", *METADATA_FIELDS],
        low_memory=False,
    )
    bugs["id"] = pd.to_numeric(bugs["id"], errors="coerce")
    bugs = bugs.dropna(subset=["id"])
    bugs["id"] = bugs["id"].astype(int)

    bugs["short_desc"] = bugs["short_desc"].fillna("").astype(str).str.strip()
    bugs = (
        bugs.loc[bugs["short_desc"] != ""]
        .drop_duplicates(subset="id")
        .reset_index(drop=True)
    )

    for column in METADATA_FIELDS:
        bugs[column] = bugs[column].fillna("").astype(str).str.strip().str.lower()

    return bugs


def load_embeddings(bug_count, mmap_mode=None, path=EMBEDDINGS_PATH):
    embeddings = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
    expected_shape = (bug_count, EMBEDDING_DIMENSIONS)
    if embeddings.shape != expected_shape or not bug_count:
        raise ValueError(
            f"Expected embeddings of shape {expected_shape} for a nonempty corpus, "
            f"got {embeddings.shape}. Rebuild embeddings for the current eclipse.csv."
        )
    return embeddings
