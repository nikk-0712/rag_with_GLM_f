import os, re
from pathlib import Path

# === Paths ===
DOC_DIR = os.environ.get("DOC_DIR", "data")
INDEX_DIR = os.environ.get("INDEX_DIR", "index")
Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)

# === Chunking ===
CHARS_PER_CHUNK = int(os.environ.get("CHARS_PER_CHUNK", "1200"))
CHUNK_OVERLAP   = int(os.environ.get("CHUNK_OVERLAP", "200"))

# === Embeddings ===
EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-base-en-v1.5")

# === Retrieval ===
TOP_K = int(os.environ.get("TOP_K", "5"))

# === LLM Backends ===
BACKEND = os.environ.get("BACKEND", "ollama")  # transformers | llama.cpp | ollama
MODEL_DIR = os.environ.get("MODEL_DIR", "./models/glm4_32b")  # for transformers
GGUF = os.environ.get("GGUF", "/home/cemilac/Documents/model/GLM-4-32B-0414-Q4_K_M.gguf")  # for llama.cpp
OLLAMA_TAG = os.environ.get("OLLAMA_TAG", "JollyLlama/GLM-4-32B-0414-Q4_K_M:latest")

# === Misc ===
_whitespace = re.compile(r"\s+")
SUPPORTED_EXTS = {
    ".pdf", ".txt", ".md", ".rtf", ".docx", ".pptx",
    ".html", ".htm", ".csv", ".tsv", ".xlsx"
}
