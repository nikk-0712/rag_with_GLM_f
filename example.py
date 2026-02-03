import os, glob, re, faiss
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict

# -------------------- 0) CONFIG --------------------
EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-base-en-v1.5")   # or local HF dir
DOC_DIR   = os.environ.get("DOC_DIR", "data")                      # folder with mixed files
CHARS_PER_CHUNK = int(os.environ.get("CHARS_PER_CHUNK", "1200"))
CHUNK_OVERLAP   = int(os.environ.get("CHUNK_OVERLAP", "200"))
TOP_K = int(os.environ.get("TOP_K", "5"))

SUPPORTED_EXTS = {
    ".pdf", ".txt", ".md", ".rtf", ".docx", ".pptx",
    ".html", ".htm", ".csv", ".tsv", ".xlsx"
}

# -------------------- helpers --------------------
_whitespace = re.compile(r"\s+")
def clean_text(t: str) -> str:
    return _whitespace.sub(" ", t).strip()

def chunk_text(text: str, max_len: int, overlap: int) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks, n, start = [], len(text), 0
    while start < n:
        end = min(n, start + max_len)
        chunks.append(text[start:end])
        if end == n: break
        start = max(0, end - overlap)
    return chunks

def warn(msg: str):
    print(f"[WARN] {msg}")

# -------------------- 1) EXTRACTORS --------------------
def extract_pdf(path: str) -> List[Tuple[str, str]]:
    """Return list of (cid, text) per page-chunk."""
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        warn(f"PyMuPDF not installed; skipping PDF: {path} ({e})")
        return []
    items = []
    with fitz.open(path) as doc:
        for pageno, page in enumerate(doc, 1):
            text = page.get_text("text") or ""
            for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
                cid = f"{path}#p{pageno}#c{ci}"
                items.append((cid, ch))
    return items

def extract_txt_like(path: str) -> List[Tuple[str, str]]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        warn(f"read_text failed: {path} ({e})"); return []
    items=[]
    for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#c{ci}"
        items.append((cid, ch))
    return items

def extract_docx(path: str) -> List[Tuple[str, str]]:
    try:
        import docx
    except Exception as e:
        warn(f"python-docx not installed; skipping DOCX: {path} ({e})"); return []
    try:
        doc = docx.Document(path)
        text = "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        warn(f"docx parse failed: {path} ({e})"); return []
    items=[]
    for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#c{ci}"
        items.append((cid, ch))
    return items

def extract_pptx(path: str) -> List[Tuple[str, str]]:
    try:
        from pptx import Presentation
    except Exception as e:
        warn(f"python-pptx not installed; skipping PPTX: {path} ({e})"); return []
    try:
        prs = Presentation(path)
        slides_text = []
        for s in prs.slides:
            slide_buf = []
            for shp in s.shapes:
                if hasattr(shp, "text"):
                    slide_buf.append(shp.text)
            slides_text.append("\n".join(slide_buf))
        text = "\n\n".join(slides_text)
    except Exception as e:
        warn(f"pptx parse failed: {path} ({e})"); return []
    items=[]
    for si, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#s{si}"
        items.append((cid, ch))
    return items

def extract_html(path: str) -> List[Tuple[str, str]]:
    try:
        from bs4 import BeautifulSoup
    except Exception as e:
        warn(f"beautifulsoup4 not installed; skipping HTML: {path} ({e})"); return []
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "lxml")
        # remove scripts/styles
        for tag in soup(["script", "style", "noscript"]): tag.extract()
        text = soup.get_text(separator=" ")
    except Exception as e:
        warn(f"html parse failed: {path} ({e})"); return []
    items=[]
    for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#c{ci}"
        items.append((cid, ch))
    return items

def extract_csv_tsv(path: str) -> List[Tuple[str, str]]:
    try:
        import pandas as pd
    except Exception as e:
        warn(f"pandas not installed; skipping CSV/TSV: {path} ({e})"); return []
    try:
        if path.lower().endswith(".tsv"):
            df = pd.read_csv(path, sep="\t")
        else:
            df = pd.read_csv(path)
        text = df.to_csv(index=False)
    except Exception as e:
        warn(f"csv/tsv parse failed: {path} ({e})"); return []
    items=[]
    for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#c{ci}"
        items.append((cid, ch))
    return items

def extract_xlsx(path: str) -> List[Tuple[str, str]]:
    try:
        import pandas as pd
    except Exception as e:
        warn(f"pandas not installed; skipping XLSX: {path} ({e})"); return []
    try:
        # concatenate all sheets
        xls = pd.ExcelFile(path)
        frames = [xls.parse(s) for s in xls.sheet_names]
        import pandas as pd
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        text = df.to_csv(index=False)
    except Exception as e:
        warn(f"xlsx parse failed: {path} ({e})"); return []
    items=[]
    for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
        cid = f"{path}#c{ci}"
        items.append((cid, ch))
    return items

def extract_any(path: str) -> List[Tuple[str, str]]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext in {".txt", ".md", ".rtf"}:
        return extract_txt_like(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext == ".pptx":
        return extract_pptx(path)
    if ext in {".html", ".htm"}:
        return extract_html(path)
    if ext in {".csv", ".tsv"}:
        return extract_csv_tsv(path)
    if ext == ".xlsx":
        return extract_xlsx(path)
    warn(f"Unsupported extension {ext}: {path}")
    return []

# -------------------- 2) LOAD ALL FILES --------------------
def load_mixed_chunks(folder: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str,str]] = []
    # recursive glob for all supported exts
    for ext in SUPPORTED_EXTS:
        for path in glob.glob(os.path.join(folder, f"**/*{ext}"), recursive=True):
            try:
                items.extend(extract_any(path))
            except Exception as e:
                warn(f"Extractor failed for {path}: {e}")
    return items

# -------------------- 3) EMBEDDINGS + FAISS --------------------
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer(EMB_MODEL)

chunks: List[Tuple[str,str]] = load_mixed_chunks(DOC_DIR)
if not chunks:
    raise SystemExit(f"No chunks found in '{DOC_DIR}'. Put PDFs/DOCX/TXT/… there.")

texts = [c[1] for c in chunks]
embs = embedder.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
if embs.ndim == 1:     # ensure 2D
    embs = embs.reshape(1, -1)

index = faiss.IndexFlatIP(embs.shape[1])
index.add(embs)

# Map id -> text
id2text: Dict[str,str] = {c[0]: c[1] for c in chunks}

def retrieve(query: str, k: int = TOP_K) -> List[Tuple[str, str]]:
    qv = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    D, I = index.search(qv, k)
    return [chunks[i] for i in I[0]]

# -------------------- 4) PROMPT BUILDER --------------------
SYS = "You are a precise assistant. Use only the provided CONTEXT to answer. Cite source file and page/sheet/slide when available."
def format_citation(cid: str) -> str:
    # Common IDs:
    # PDF: "<path>#p<page>#c<ci>"
    # Others: "<path>#c<ci>" or "#s<si>"
    p = Path(cid.split("#")[0]).name
    page = "?"
    m = re.search(r"#p(\d+)", cid)
    s = re.search(r"#s(\d+)", cid)
    if m: page = f"p.{m.group(1)}"
    elif s: page = f"slide {s.group(1)}"
    return f"{p} {page}"

def build_prompt(question: str, passages: List[Tuple[str, str]]) -> str:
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

# -------------------- 5) BACKENDS --------------------
@dataclass
class LLMResponse:
    text: str

class TransformersGLM:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
    def generate(self, prompt, max_new_tokens=512):
        tok = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**tok, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return LLMResponse(text=text)

class LlamaCppGLM:
    def __init__(self, gguf_path):
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf_path, n_ctx=32768, n_gpu_layers=-1)
    def generate(self, prompt, max_new_tokens=512):
        out = self.llm(prompt, max_tokens=max_new_tokens, temperature=0.0, stop=["</|assistant|>"])
        return LLMResponse(text=out["choices"][0]["text"])

class OllamaGLM:
    def __init__(self, model_tag):
        self.model = model_tag
    def generate(self, prompt, max_new_tokens=512):
        import requests, json
        r = requests.post("http://127.0.0.1:11434/api/generate",
                          json={"model": self.model, "prompt": prompt, "options":{"num_predict": max_new_tokens, "temperature": 0}})
        r.raise_for_status()
        text = ""
        for line in r.iter_lines():
            if not line: continue
            obj = json.loads(line.decode("utf-8"))
            text += obj.get("response","")
        return LLMResponse(text=text)

# Choose backend
BACKEND = os.environ.get("BACKEND", "ollama")  # transformers | llama.cpp | ollama
if BACKEND == "transformers":
    MODEL_DIR = os.environ.get("MODEL_DIR", "./models/glm4_32b")
    llm = TransformersGLM(MODEL_DIR)
elif BACKEND == "llama.cpp":
    GGUF = os.environ.get("GGUF", "./models/GLM-4-32B-0414-Q4_K_M.gguf")
    llm = LlamaCppGLM(GGUF)
elif BACKEND == "ollama":
    OLLAMA_TAG = os.environ.get("OLLAMA_TAG", "JollyLlama/GLM-4-32B-0414-Q4_K_M:latest")
    llm = OllamaGLM(OLLAMA_TAG)
else:
    raise SystemExit("Unknown BACKEND")

# -------------------- 6) ASK (CLI) --------------------
def ask():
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
    for cid, _ in passages:
        print("-", format_citation(cid))

if __name__ == "__main__":
    ask()

# export BACKEND=ollama
# export OLLAMA_TAG="JollyLlama/GLM-4-32B-0414-Q4_K_M:latest"
# python example.py "What is cemilac ?"