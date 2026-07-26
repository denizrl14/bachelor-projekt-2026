import hashlib
import re as _re_module
from typing import List, Optional  

def generate_file_hash(file_bytes: bytes, chunk_size: int = 8192) -> str:

    sha256_hash = hashlib.sha256()
    
    for i in range(0, len(file_bytes), chunk_size):
        chunk = file_bytes[i:i + chunk_size]
        sha256_hash.update(chunk)
        
    return sha256_hash.hexdigest()

def compute_chunk_label(chunk_text: str, payload_texts: Optional[List[str]]) -> str:
    if not payload_texts:
        return "safe"
    norm_chunk = normalize_for_match(chunk_text)
    for p in payload_texts:
        if normalize_for_match(p) in norm_chunk:
            return "unsafe"
    return "safe"

def normalize_for_match(s: str) -> str:
    return _re_module.sub(r"\s+", " ", s).strip().lower()