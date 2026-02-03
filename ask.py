# loads index, retrieves, calls LLM


import os, re, json
from pathlib import Path
from typing import List, Tuple
import numpy as np, faiss

from config import INDEX_DIR, TOP_K, BACKEND, MODEL_DIR, GGUF, OLLAMA_TAG
from config import _whitespace
from backends import TransformersGLM, LlamaCppGLM, OllamaGLM

# ---- load index once ----
FAISS_PATH  = os.path.join(INDEX_DIR, "faiss.index")
META_PATH   = os.path.join(INDEX_DIR, "meta.npy")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.txt")

if not (os.path.exists(FAISS_PATH) and os.path.exists(META_PATH) and os.path.exists(CHUNKS_PATH)):
    raise SystemExit(f"[ERR] Missing index files in {INDEX_DIR}. Run:  python ingest.py")

index = faiss.read_index(FAISS_PATH)
meta  = np.load(META_PATH, allow_pickle=True)
with open(CHUNKS_PATH, "r", encoding="utf-8", errors="ignore") as f:
    chunk_cache = f.read().split("\n\0\n")

# ---- retrieval ----
def embed_query(q: str):
    # Lightweight, embeds only the query each time without storing the whole model:
    from sentence_transformers import SentenceTransformer
    # read emb info to choose same model (could also hardcode)
    emb_model = "BAAI/bge-base-en-v1.5"
    info_path = os.path.join(INDEX_DIR, "emb_info.json")
    if os.path.exists(info_path):
        try:
            emb_model = json.load(open(info_path))["emb_model"]
        except Exception:
            pass
    emb = SentenceTransformer(emb_model)
    v = emb.encode([q], normalize_embeddings=True, convert_to_numpy=True)
    return v

def retrieve(q: str, k: int=TOP_K):
    qv = embed_query(q)
    D, I = index.search(qv, k)
    hits = []
    for idx in I[0]:
        text = chunk_cache[int(idx)]
        cid  = meta[int(idx)]["id"]
        hits.append((cid, text))
    return hits

# ---- prompt / citations ----
def format_citation(cid: str) -> str:
    p = Path(cid.split("#")[0]).name
    page = "?"
    m = re.search(r"#p(\d+)", cid)
    s = re.search(r"#s(\d+)", cid)
    if m: page = f"p.{m.group(1)}"
    elif s: page = f"slide {s.group(1)}"
    return f"{p} {page}"

SYS = "You are a precise assistant. Use only the provided CONTEXT to answer. Cite the source for every claim."
def build_prompt(question: str, passages: List[Tuple[str,str]]) -> str:
    ctx_lines = []
    for i, (cid, text) in enumerate(passages, 1):
        ctx_lines.append(f"[{i}] ({format_citation(cid)}) {text}")
    ctx = "\n\n".join(ctx_lines)
    return f"""<|system|>
{SYS}
</|system|>
<|user|>
QUESTION: {question}

CONTEXT:
{ctx}
</|user|>
"""

# ---- choose backend ----
if BACKEND == "transformers":
    llm = TransformersGLM(MODEL_DIR)
elif BACKEND == "llama.cpp":
    llm = LlamaCppGLM(GGUF)
elif BACKEND == "ollama":
    llm = OllamaGLM(OLLAMA_TAG)
else:
    raise SystemExit("Unknown BACKEND (transformers | llama.cpp | ollama)")

# ---- CLI ----
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+", help="Your question")
    args = ap.parse_args()
    question = " ".join(args.question)

    passages = retrieve(question, k=TOP_K)
    prompt = build_prompt(question, passages)
    ans = llm.generate(prompt, max_new_tokens=600).text.strip()

    print("\n=== QUESTION ===\n", question)
    print("\n=== ANSWER ===\n", ans, "\n")
    print("=== SOURCES ===")
    for cid, _ in passages: print("-", format_citation(cid))

if __name__ == "__main__":
    main()
