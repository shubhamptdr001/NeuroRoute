import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from collections import Counter
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
try:
    import faiss  # noqa: F401
except Exception:
    pass
from backend import config

logger = logging.getLogger("neuroroute.retrieval")

_MODEL_LOCK = threading.Lock()
_EMBEDDER_CACHE: Dict[str, Any] = {}
_INDEX_CACHE: Dict[str, "DocumentVectorStore"] = {}
_QUERY_EMBED_CACHE: Dict[Tuple[str, str], np.ndarray] = {}
_QUERY_EMBED_CACHE_MAX = 128
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False


def clean_document_text(text: str) -> str:
    """Normalize extracted PDF/document text without altering semantic content."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words hyphenated across line breaks.
    cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)
    # Remove non-printable control characters except newline and tab.
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_pages(pdf_bytes: bytes, source_name: str = "uploaded.pdf") -> Tuple[List[Dict[str, Any]], List[str]]:
    """Extract and clean selectable text per page from PDF bytes. Scanned PDF OCR is not performed."""
    warnings: List[str] = []
    if not pdf_bytes:
        return [], ["Uploaded PDF file is empty."]
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        return [], [f"Could not parse PDF '{source_name}': {type(exc).__name__}: {str(exc)[:200]}"]

    pages: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            warnings.append(f"Failed to extract text from page {idx}: {str(exc)[:120]}")
            raw = ""
        cleaned = clean_document_text(raw)
        if cleaned:
            pages.append({"page": idx, "text": cleaned, "source": source_name})

    if not pages:
        warnings.append(
            f"No selectable text found in '{source_name}'. Scanned image-only PDFs require OCR, which is not enabled."
        )
    return pages, warnings


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]{2,}", (text or "").lower())


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    source: str = "document",
    page: Optional[int] = None,
    start_index: int = 0,
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks with configurable size and overlap."""
    size = max(120, int(chunk_size or getattr(config, "RAG_CHUNK_SIZE", 800)))
    overlap = max(0, min(size - 40, int(chunk_overlap if chunk_overlap is not None else getattr(config, "RAG_CHUNK_OVERLAP", 150))))

    cleaned = clean_document_text(text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: List[str] = []
    for p in paragraphs:
        if len(p) <= size:
            units.append(p)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if len(s) <= size:
                    units.append(s)
                else:
                    # Hard-split oversized sentence while stepping by (size - overlap).
                    step = max(50, size - overlap)
                    for pos in range(0, len(s), step):
                        part = s[pos : pos + size].strip()
                        if part:
                            units.append(part)

    raw_chunks: List[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
                tail = current[-overlap:].strip() if overlap > 0 else ""
                if tail and len(tail) + len(unit) + 2 <= size:
                    current = f"{tail}\n{unit}".strip()
                else:
                    current = unit
            else:
                raw_chunks.append(unit[:size])
                current = unit[max(0, size - overlap) :].strip()
    if current:
        raw_chunks.append(current)

    chunks = []
    for idx, content in enumerate(raw_chunks):
        chunks.append({
            "chunk_id": start_index + idx,
            "source": source,
            "page": page,
            "text": content,
        })
    return chunks


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Chunk a list of page dicts while preserving source and page numbers."""
    all_chunks: List[Dict[str, Any]] = []
    for p in pages:
        page_chunks = chunk_text(
            p.get("text", ""),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source=p.get("source", "document"),
            page=p.get("page"),
            start_index=len(all_chunks),
        )
        all_chunks.extend(page_chunks)
    return all_chunks


def is_embedder_cached(model_name: Optional[str] = None) -> bool:
    name = model_name or getattr(config, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return name in _EMBEDDER_CACHE


def _get_embedder(model_name: Optional[str] = None):
    name = model_name or getattr(config, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    cache_dir = config.PROJECT_ROOT / "data" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _MODEL_LOCK:
        if name not in _EMBEDDER_CACHE:
            try:
                # Load FAISS before torch/sentence_transformers on Windows to avoid OpenMP/TLS DLL init conflicts.
                import faiss  # noqa: F401
            except Exception:
                pass
            from sentence_transformers import SentenceTransformer

            try:
                logger.info("Loading local SentenceTransformer from cache=%s model=%s", cache_dir, name)
                _EMBEDDER_CACHE[name] = SentenceTransformer(
                    name, cache_folder=str(cache_dir), local_files_only=True
                )
            except Exception:
                logger.info("Downloading SentenceTransformer model=%s to cache=%s", name, cache_dir)
                _EMBEDDER_CACHE[name] = SentenceTransformer(name, cache_folder=str(cache_dir))
        return _EMBEDDER_CACHE[name], name


def warmup_retrieval_async(model_name: Optional[str] = None) -> None:
    """Pre-load SentenceTransformer + FAISS in a background daemon thread once at startup."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED or is_embedder_cached(model_name):
            _WARMUP_STARTED = True
            return
        _WARMUP_STARTED = True

    def _run():
        try:
            _get_embedder(model_name)
        except Exception as exc:
            logger.debug("Background retrieval warmup skipped: %s", exc)

    threading.Thread(target=_run, name="neuroroute-rag-warmup", daemon=True).start()


def embed_texts(texts: List[str], model_name: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Generate L2-normalized float32 embeddings using SentenceTransformer."""
    if not texts:
        return np.zeros((0, 384), dtype="float32"), (model_name or config.EMBEDDING_MODEL)
    model, resolved_name = _get_embedder(model_name)
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype="float32"), resolved_name


_DEFAULT_EMBED_TEXTS = embed_texts


def _embed_query_cached(query: str, model_name: Optional[str] = None) -> Tuple[np.ndarray, str, bool]:
    """Encode a single query with in-memory caching when default embed_texts is active."""
    resolved = model_name or getattr(config, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if embed_texts is not _DEFAULT_EMBED_TEXTS:
        vec, used_name = embed_texts([query], model_name=model_name)
        return vec, used_name, False
    key = (resolved, query)
    cached = _QUERY_EMBED_CACHE.get(key)
    if cached is not None:
        return cached, resolved, True
    vec, used_name = embed_texts([query], model_name=model_name)
    if len(_QUERY_EMBED_CACHE) >= _QUERY_EMBED_CACHE_MAX:
        _QUERY_EMBED_CACHE.pop(next(iter(_QUERY_EMBED_CACHE)))
    _QUERY_EMBED_CACHE[(used_name, query)] = vec
    return vec, used_name, False


def _bm25_search(chunks: List[Dict[str, Any]], query: str, top_k: int) -> List[Dict[str, Any]]:
    query_terms = set(_tokens(query))
    if not query_terms or not chunks:
        return []
    tokenized = [_tokens(c["text"]) for c in chunks]
    doc_freq = Counter(term for terms in tokenized for term in set(terms))
    avg_len = sum(map(len, tokenized)) / max(len(tokenized), 1)
    total = len(tokenized)
    scored = []
    k1, b = 1.5, 0.75
    for chunk, terms in zip(chunks, tokenized):
        counts = Counter(terms)
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = doc_freq.get(term, 0)
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * len(terms) / max(avg_len, 1))
            score += idf * (tf * (k1 + 1)) / denom
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = scored[: max(1, top_k)]
    if not selected:
        return []
    max_score = selected[0][0] or 1.0
    results = []
    for raw_score, chunk in selected:
        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk.get("source", "document"),
            "page": chunk.get("page"),
            "score": round(raw_score / max_score, 4),
            "text": chunk["text"],
        })
    return results


class DocumentVectorStore:
    """In-memory and disk-serializable FAISS vector index over document chunks."""

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        index_id: str,
        source_name: str = "document",
        use_embeddings: bool = True,
        embedding_model: Optional[str] = None,
    ):
        self.chunks = chunks
        self.index_id = index_id
        self.source_name = source_name
        self.embedding_model = embedding_model or getattr(
            config, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.faiss_index = None
        self.retrieval_method = "bm25_fallback"
        self.warnings: List[str] = []
        self.last_embedder_load_ms = 0.0
        self.last_index_build_ms = 0.0
        self.last_embedder_cache_hit = is_embedder_cached(self.embedding_model)
        self.last_search_ms = 0.0
        self.last_query_cache_hit = False

        if chunks and use_embeddings:
            try:
                t_start = time.perf_counter()
                import faiss

                if not self.last_embedder_cache_hit and embed_texts is _DEFAULT_EMBED_TEXTS:
                    t_emb = time.perf_counter()
                    _get_embedder(self.embedding_model)
                    self.last_embedder_load_ms = round((time.perf_counter() - t_emb) * 1000, 2)

                t_idx = time.perf_counter()
                texts = [c["text"] for c in chunks]
                embeddings, resolved_name = embed_texts(texts, model_name=self.embedding_model)
                self.embedding_model = resolved_name
                if embeddings.shape[0] > 0:
                    dim = embeddings.shape[1]
                    idx = faiss.IndexFlatIP(dim)
                    idx.add(embeddings)
                    self.faiss_index = idx
                    self.retrieval_method = "faiss_sentence_transformer"
                self.last_index_build_ms = round((time.perf_counter() - t_idx) * 1000, 2)
                _ = t_start
            except Exception as exc:
                msg = f"Embedding/FAISS indexing unavailable ({type(exc).__name__}: {exc}); using BM25 lexical fallback."
                logger.warning(msg)
                self.warnings.append(msg)
                self.faiss_index = None
                self.retrieval_method = "bm25_fallback"

    def save(self, base_dir: Optional[Path] = None) -> Path:
        root = base_dir or (config.PROJECT_ROOT / "data" / "indexes")
        target_dir = root / self.index_id
        target_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "index_id": self.index_id,
            "source_name": self.source_name,
            "embedding_model": self.embedding_model,
            "retrieval_method": self.retrieval_method,
            "chunks": self.chunks,
        }
        (target_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.faiss_index is not None:
            import faiss

            faiss.write_index(self.faiss_index, str(target_dir / "vectors.faiss"))
        return target_dir

    @classmethod
    def load(cls, index_id: str, base_dir: Optional[Path] = None) -> Optional["DocumentVectorStore"]:
        if index_id in _INDEX_CACHE:
            return _INDEX_CACHE[index_id]
        root = base_dir or (config.PROJECT_ROOT / "data" / "indexes")
        target_dir = root / index_id
        meta_path = target_dir / "metadata.json"
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls.__new__(cls)
        store.chunks = meta.get("chunks", [])
        store.index_id = meta.get("index_id", index_id)
        store.source_name = meta.get("source_name", "document")
        store.embedding_model = meta.get("embedding_model", config.EMBEDDING_MODEL)
        store.retrieval_method = meta.get("retrieval_method", "bm25_fallback")
        store.warnings = []
        store.faiss_index = None
        store.last_embedder_load_ms = 0.0
        store.last_index_build_ms = 0.0
        store.last_embedder_cache_hit = is_embedder_cached(store.embedding_model)
        store.last_search_ms = 0.0
        store.last_query_cache_hit = False
        faiss_path = target_dir / "vectors.faiss"
        if faiss_path.is_file():
            try:
                import faiss

                store.faiss_index = faiss.read_index(str(faiss_path))
                store.retrieval_method = "faiss_sentence_transformer"
            except Exception as exc:
                store.warnings.append(f"Could not load FAISS index from disk: {exc}")
                store.retrieval_method = "bm25_fallback"
        _INDEX_CACHE[index_id] = store
        return store

    def search(self, query: str, top_k: int = 4) -> Tuple[str, List[Dict[str, Any]], str]:
        if not self.chunks or not query or not query.strip():
            self.last_search_ms = 0.0
            self.last_query_cache_hit = False
            return "", [], self.retrieval_method

        t_search = time.perf_counter()
        k = min(max(1, int(top_k)), len(self.chunks))
        items: List[Dict[str, Any]] = []
        method = self.retrieval_method
        self.last_query_cache_hit = False

        if self.faiss_index is not None:
            try:
                q_vec, _, query_cache_hit = _embed_query_cached(query, model_name=self.embedding_model)
                self.last_query_cache_hit = query_cache_hit
                scores, indices = self.faiss_index.search(q_vec, k)
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0 or idx >= len(self.chunks):
                        continue
                    chunk = self.chunks[int(idx)]
                    # Cosine similarity for normalized vectors lies in [-1, 1]; clamp to [0, 1].
                    sim = round(max(0.0, min(1.0, float(score))), 4)
                    items.append({
                        "chunk_id": chunk["chunk_id"],
                        "source": chunk.get("source", self.source_name),
                        "page": chunk.get("page"),
                        "score": sim,
                        "text": chunk["text"],
                    })
                method = "faiss_sentence_transformer"
            except Exception as exc:
                logger.warning("FAISS search failed (%s); falling back to BM25.", exc)
                items = _bm25_search(self.chunks, query, k)
                method = "bm25_fallback"
        else:
            items = _bm25_search(self.chunks, query, k)
            method = "bm25_fallback"

        self.last_search_ms = round((time.perf_counter() - t_search) * 1000, 2)
        if not items:
            return "", [], method

        formatted_parts = []
        for rank, item in enumerate(items, start=1):
            page_str = f"Page {item['page']}" if item.get("page") is not None else "Page N/A"
            formatted_parts.append(
                f"[Passage {rank} | Source: {item['source']} | {page_str} | Score: {item['score']:.3f}]\n{item['text']}"
            )
        context = "\n\n".join(formatted_parts)
        return context[:12000], items, method


def build_or_get_vector_store(
    document_text: Optional[str] = None,
    pages: Optional[List[Dict[str, Any]]] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    source_name: str = "document",
    index_id: Optional[str] = None,
    use_embeddings: bool = True,
    persist: bool = False,
) -> Optional[DocumentVectorStore]:
    """Build or retrieve a cached DocumentVectorStore for the given document."""
    if index_id:
        existing = DocumentVectorStore.load(index_id)
        if existing is not None:
            return existing

    size = int(chunk_size or getattr(config, "RAG_CHUNK_SIZE", 800))
    overlap = int(chunk_overlap if chunk_overlap is not None else getattr(config, "RAG_CHUNK_OVERLAP", 150))

    if pages:
        chunks = chunk_pages(pages, chunk_size=size, chunk_overlap=overlap)
        fingerprint_src = json.dumps(pages, sort_keys=True) + f"|{size}|{overlap}|{use_embeddings}"
    elif document_text and document_text.strip():
        chunks = chunk_text(document_text, chunk_size=size, chunk_overlap=overlap, source=source_name, page=1)
        fingerprint_src = f"{source_name}|{size}|{overlap}|{use_embeddings}|" + document_text
    else:
        return None

    if not chunks:
        return None

    computed_id = index_id or hashlib.sha256(fingerprint_src.encode("utf-8", errors="ignore")).hexdigest()[:16]
    if computed_id in _INDEX_CACHE:
        return _INDEX_CACHE[computed_id]

    store = DocumentVectorStore(
        chunks=chunks,
        index_id=computed_id,
        source_name=source_name,
        use_embeddings=use_embeddings,
    )
    if persist:
        store.save()
    _INDEX_CACHE[computed_id] = store
    return store


def retrieve_context_detailed(
    document_text: Optional[str] = None,
    query: str = "",
    top_k: Optional[int] = None,
    pages: Optional[List[Dict[str, Any]]] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    source_name: str = "document",
    index_id: Optional[str] = None,
    use_embeddings: bool = True,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve top-K relevant document chunks with vector metadata and fallback safety."""
    t_total = time.perf_counter()
    k = int(top_k or getattr(config, "RAG_TOP_K", 4))
    empty_timings = {
        "embedder_cache_hit": is_embedder_cached(),
        "index_cache_hit": False,
        "query_embed_cache_hit": False,
        "embedder_load_ms": 0.0,
        "index_build_ms": 0.0,
        "faiss_search_ms": 0.0,
        "total_retrieval_ms": 0.0,
    }
    if not query or not query.strip():
        return "", [], {"retrieval_method": "none", "total_chunks": 0, "index_id": None, "warnings": [], "timings": empty_timings}

    embedder_was_cached = is_embedder_cached()
    was_indexed = bool(index_id and index_id in _INDEX_CACHE)
    if not was_indexed and not index_id and (pages or (document_text and document_text.strip())):
        size = int(chunk_size or getattr(config, "RAG_CHUNK_SIZE", 800))
        overlap = int(chunk_overlap if chunk_overlap is not None else getattr(config, "RAG_CHUNK_OVERLAP", 150))
        if pages:
            fp_src = json.dumps(pages, sort_keys=True) + f"|{size}|{overlap}|{use_embeddings}"
        else:
            fp_src = f"{source_name}|{size}|{overlap}|{use_embeddings}|" + (document_text or "")
        fp_id = hashlib.sha256(fp_src.encode("utf-8", errors="ignore")).hexdigest()[:16]
        was_indexed = fp_id in _INDEX_CACHE

    t_store = time.perf_counter()
    store = build_or_get_vector_store(
        document_text=document_text,
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        source_name=source_name,
        index_id=index_id,
        use_embeddings=use_embeddings,
        persist=False,
    )
    store_lookup_ms = (time.perf_counter() - t_store) * 1000
    if store is None:
        empty_timings["total_retrieval_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        return "", [], {"retrieval_method": "none", "total_chunks": 0, "index_id": None, "warnings": [], "timings": empty_timings}

    context, items, method = store.search(query, top_k=k)
    embedder_load_ms = 0.0 if (was_indexed or embedder_was_cached) else getattr(store, "last_embedder_load_ms", 0.0)
    index_build_ms = 0.0 if was_indexed else getattr(store, "last_index_build_ms", round(store_lookup_ms, 2))
    faiss_search_ms = getattr(store, "last_search_ms", 0.0)
    total_retrieval_ms = (time.perf_counter() - t_total) * 1000

    meta = {
        "retrieval_method": method,
        "embedding_model": store.embedding_model if method == "faiss_sentence_transformer" else None,
        "total_chunks": len(store.chunks),
        "selected_chunks": len(items),
        "index_id": store.index_id,
        "source_name": store.source_name,
        "warnings": list(store.warnings),
        "timings": {
            "embedder_cache_hit": embedder_was_cached,
            "index_cache_hit": was_indexed,
            "query_embed_cache_hit": getattr(store, "last_query_cache_hit", False),
            "embedder_load_ms": round(embedder_load_ms, 2),
            "index_build_ms": round(index_build_ms, 2),
            "faiss_search_ms": round(faiss_search_ms, 2),
            "total_retrieval_ms": round(total_retrieval_ms, 2),
        },
    }
    return context, items, meta


def retrieve_context(
    document_text: str,
    query: str,
    top_k: int = 4,
    use_embeddings: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Rank document chunks using SentenceTransformer + FAISS (with BM25 fallback)."""
    context, items, _ = retrieve_context_detailed(
        document_text=document_text,
        query=query,
        top_k=top_k,
        use_embeddings=use_embeddings,
    )
    return context, items