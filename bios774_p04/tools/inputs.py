"""inputs.py — shared loader: what a tool analyses (feature matrices and/or a learned embedding).

--inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1
    preprocessed matrices from O/features/ (preprocess.py). With more than one
    block, each block is z-scored on train and divided by sqrt(its dimension),
    so every modality contributes equally (weighted early fusion).
--embedding O/<model>[:key]
    a representation learned by train.py (embeddings.npz; key default 'joint').
Both may be given; they are then concatenated the same way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import feature_path, load_embeddings, load_features


def describe(inputs: str | None, embedding: str | None) -> str:
    parts = []
    if inputs:
        parts += [s.split(":")[0] for s in inputs.split(",")]
    if embedding:
        parts.append(Path(embedding.split(":")[0]).name)
    return "+".join(parts)


def load_blocks(out, inputs: str | None, embedding: str | None, tr: np.ndarray):
    blocks, names = [], []
    if inputs:
        for item in inputs.split(","):
            mod, spec = item.split(":", 1)
            X, _ = load_features(feature_path(out, mod, spec))
            blocks.append(X)
            names.append(item)
    if embedding:
        path, _, key = embedding.partition(":")
        emb = load_embeddings(path)
        key = key or ("joint" if "joint" in emb else list(emb)[0])
        blocks.append(emb[key].astype(np.float32))
        names.append(f"{Path(path).name}:{key}")
    if not blocks:
        raise SystemExit("give --inputs and/or --embedding")
    if len(blocks) == 1:
        return blocks[0], names
    out_ = []
    for B in blocks:
        mu, sd = B[tr].mean(0), B[tr].std(0)
        out_.append((B - mu) / np.where(sd > 0, sd, 1) / np.sqrt(B.shape[1]))
    return np.hstack(out_).astype(np.float32), names
