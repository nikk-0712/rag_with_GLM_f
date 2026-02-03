# read + chunk PDFs/DOCX/


import os, glob
from pathlib import Path
from typing import List, Tuple
from config import DOC_DIR, CHARS_PER_CHUNK, CHUNK_OVERLAP, SUPPORTED_EXTS, _whitespace

def warn(msg: str): print(f"[WARN] {msg}")

def clean_text(t: str) -> str:
    """Clean text: remove noise, normalize whitespace, filter low-quality content"""
    if not t:
        return ""
    
    # Remove excessive whitespace
    t = _whitespace.sub(" ", t).strip()
    
    # Remove common PDF noise patterns
    noise_patterns = [
        r'^\d+\s*$',  # Lines with only numbers
        r'^[^\w\s]+$',  # Lines with only punctuation
        r'^\s*[•·▪▫]\s*$',  # Bullet points alone
        r'Page \d+',  # Page numbers
        r'^\d+/\d+$',  # Fraction-only lines
    ]
    import re
    lines = t.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Skip noise patterns
        is_noise = any(re.match(pattern, line) for pattern in noise_patterns)
        if not is_noise and len(line) > 3:  # Minimum meaningful length
            cleaned_lines.append(line)
    
    return ' '.join(cleaned_lines)

def chunk_text(text: str, max_len: int, overlap: int) -> List[str]:
    text = clean_text(text)
    if not text: return []
    out, n, start = [], len(text), 0
    while start < n:
        end = min(n, start + max_len)
        out.append(text[start:end])
        if end == n: break
        start = max(0, end - overlap)
    return out

def extract_pdf(path: str) -> List[Tuple[str,str]]:
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        warn(f"PyMuPDF not installed, skipping {path}: {e}"); return []
    items=[]
    with fitz.open(path) as doc:
        for pageno, page in enumerate(doc, 1):
            # Try multiple extraction methods for better quality
            text = ""
            # Method 1: Standard text extraction
            text1 = page.get_text("text") or ""
            # Method 2: Blocks extraction (better for structured content)
            try:
                blocks = page.get_text("blocks")
                text2 = " ".join([block[4] for block in blocks if len(block) > 4])
            except:
                text2 = ""
            # Method 3: Rawdict extraction (preserves formatting)
            try:
                text_dict = page.get_text("dict")
                text3 = " ".join([item.get("text", "") for item in text_dict.get("blocks", [])])
            except:
                text3 = ""
            
            # Use the longest/most complete extraction
            text = max([text1, text2, text3], key=len)
            
            # Clean text: remove excessive whitespace, normalize
            text = clean_text(text)
            
            # Skip pages with too little content (likely noise)
            if len(text.strip()) < 50:
                continue
                
            for ci, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP)):
                # Skip very short chunks (noise)
                if len(ch.strip()) < 20:
                    continue
                cid = f"{path}#p{pageno}#c{ci}"
                items.append((cid, ch))
    return items

def extract_txt_like(path: str) -> List[Tuple[str,str]]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        warn(f"read_text failed {path}: {e}"); return []
    return [(f"{path}#c{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_docx(path: str) -> List[Tuple[str,str]]:
    try:
        import docx
    except Exception as e:
        warn(f"python-docx missing, skipping {path}: {e}"); return []
    try:
        d = docx.Document(path)
        text = "\n".join(p.text for p in d.paragraphs)
    except Exception as e:
        warn(f"docx parse failed {path}: {e}"); return []
    return [(f"{path}#c{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_pptx(path: str) -> List[Tuple[str,str]]:
    try:
        from pptx import Presentation
    except Exception as e:
        warn(f"python-pptx missing, skipping {path}: {e}"); return []
    try:
        prs = Presentation(path)
        slides=[]
        for s in prs.slides:
            buf=[]
            for shp in s.shapes:
                if hasattr(shp, "text"): buf.append(shp.text)
            slides.append("\n".join(buf))
        text = "\n\n".join(slides)
    except Exception as e:
        warn(f"pptx parse failed {path}: {e}"); return []
    return [(f"{path}#s{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_html(path: str) -> List[Tuple[str,str]]:
    try:
        from bs4 import BeautifulSoup
    except Exception as e:
        warn(f"bs4 missing, skipping {path}: {e}"); return []
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script","style","noscript"]): tag.extract()
        text = soup.get_text(separator=" ")
    except Exception as e:
        warn(f"html parse failed {path}: {e}"); return []
    return [(f"{path}#c{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_csv_tsv(path: str) -> List[Tuple[str,str]]:
    try:
        import pandas as pd
    except Exception as e:
        warn(f"pandas missing, skipping {path}: {e}"); return []
    try:
        sep = "\t" if path.lower().endswith(".tsv") else ","
        df = pd.read_csv(path, sep=sep)
        text = df.to_csv(index=False)
    except Exception as e:
        warn(f"csv/tsv parse failed {path}: {e}"); return []
    return [(f"{path}#c{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_xlsx(path: str) -> List[Tuple[str,str]]:
    try:
        import pandas as pd
    except Exception as e:
        warn(f"pandas missing, skipping {path}: {e}"); return []
    try:
        xls = pd.ExcelFile(path)
        frames = [xls.parse(s) for s in xls.sheet_names]
        import pandas as pd
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        text = df.to_csv(index=False)
    except Exception as e:
        warn(f"xlsx parse failed {path}: {e}"); return []
    return [(f"{path}#c{i}", ch) for i, ch in enumerate(chunk_text(text, CHARS_PER_CHUNK, CHUNK_OVERLAP))]

def extract_any(path: str) -> List[Tuple[str,str]]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf": return extract_pdf(path)
    if ext in {".txt",".md",".rtf"}: return extract_txt_like(path)
    if ext == ".docx": return extract_docx(path)
    if ext == ".pptx": return extract_pptx(path)
    if ext in {".html",".htm"}: return extract_html(path)
    if ext in {".csv",".tsv"}: return extract_csv_tsv(path)
    if ext == ".xlsx": return extract_xlsx(path)
    warn(f"Unsupported ext {ext}: {path}"); return []

def load_mixed_chunks(folder: str) -> List[Tuple[str,str]]:
    items=[]
    for ext in SUPPORTED_EXTS:
        for path in glob.glob(os.path.join(folder, f"**/*{ext}"), recursive=True):
            try:
                items.extend(extract_any(path))
            except Exception as e:
                warn(f"Extractor failed {path}: {e}")
    return items
