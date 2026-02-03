#builds embeddings + FAISS index once, saves to disk


import os, json, hashlib
from typing import List, Tuple, Dict
import numpy as np, faiss
from sentence_transformers import SentenceTransformer
from config import INDEX_DIR, DOC_DIR, EMB_MODEL
from loaders import load_mixed_chunks

META_PATH   = os.path.join(INDEX_DIR, "meta.npy")
FAISS_PATH  = os.path.join(INDEX_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.txt")
EMBINFO     = os.path.join(INDEX_DIR, "emb_info.json")

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()

def main():
    print(f"[INGEST] Loading files from {DOC_DIR} ...")
    chunks: List[Tuple[str,str]] = load_mixed_chunks(DOC_DIR)
    if not chunks:
        raise SystemExit(f"[ERR] No chunks found in {DOC_DIR}")

    ids  = [c[0] for c in chunks]
    texts= [c[1] for c in chunks]
    print(f"[INGEST] {len(texts)} chunks")

    # embed
    print(f"[INGEST] Embedding with {EMB_MODEL}")
    embedder = SentenceTransformer(EMB_MODEL)
    embs = embedder.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    if embs.ndim == 1: embs = embs.reshape(1,-1)
    dim = embs.shape[1]

    # FAISS
    print(f"[INGEST] Building FAISS (dim={dim})")
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # save
    print(f"[INGEST] Saving index to {INDEX_DIR}")
    faiss.write_index(index, FAISS_PATH)

    # meta (simple dict per chunk)
    meta = np.array([{"id": ids[i], "h": sha1(ids[i])} for i in range(len(ids))], dtype=object)
    np.save(META_PATH, meta, allow_pickle=True)

    # chunk cache (fast retrieval of raw text)
    with open(CHUNKS_PATH, "w", encoding="utf-8", errors="ignore") as f:
        f.write("\n\0\n".join(texts))

    with open(EMBINFO, "w", encoding="utf-8") as f:
        json.dump({"emb_model": EMB_MODEL, "dim": int(dim)}, f, indent=2)

    print("[INGEST] Done.")

if __name__ == "__main__":
    main()
