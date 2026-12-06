from contextlib import asynccontextmanager
import logging
import os
from typing import Optional
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from backend import config
from backend.schemas import BenchmarkRequest, InferenceRequest
from backend.service import run_benchmark, run_inference
from modules.llm_engine import ConfigurationError, LLMProviderError
from modules.retrieval import build_or_get_vector_store, extract_pdf_pages, warmup_retrieval_async

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.getenv("PYTEST_CURRENT_TEST"):
        warmup_retrieval_async()
    yield


app = FastAPI(
    title="NeuroRoute API",
    description="Adaptive AI inference orchestration API",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    config.refresh_if_env_changed()
    return {
        "status": "ok",
        "service": "NeuroRoute",
        "build_id": config.APP_BUILD_ID,
        "provider_configured": config.is_configured_api_key(config.GROQ_API_KEY),
        "app_mode": config.APP_MODE,
        "env_file_found": config.ENV_PATH.is_file(),
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "auto_escalate": config.AUTO_ESCALATE,
        "routing_thresholds": {
            "simple_max_score": config.ROUTING_SIMPLE_MAX_SCORE,
            "complex_min_score": config.ROUTING_COMPLEX_MIN_SCORE,
        },
        "rag": {
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.RAG_CHUNK_SIZE,
            "chunk_overlap": config.RAG_CHUNK_OVERLAP,
            "top_k": config.RAG_TOP_K,
        },
        "models": {
            "small": config.SMALL_MODEL,
            "advanced": config.ADVANCED_MODEL,
            "vision": config.VISION_MODEL,
        },
    }


@app.post("/api/upload_pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=config.RAG_CHUNK_SIZE),
    chunk_overlap: int = Form(default=config.RAG_CHUNK_OVERLAP),
):
    raw = await file.read()
    filename = file.filename or "uploaded.pdf"
    pages, warnings = extract_pdf_pages(raw, source_name=filename)
    if not pages:
        return {
            "ok": False,
            "index_id": None,
            "source_name": filename,
            "page_count": 0,
            "chunk_count": 0,
            "retrieval_method": "none",
            "warnings": warnings,
        }
    store = build_or_get_vector_store(
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        source_name=filename,
        persist=True,
    )
    if store is None:
        return {
            "ok": False,
            "index_id": None,
            "source_name": filename,
            "page_count": len(pages),
            "chunk_count": 0,
            "retrieval_method": "none",
            "warnings": warnings + ["Document produced zero searchable chunks."],
        }
    return {
        "ok": True,
        "index_id": store.index_id,
        "source_name": filename,
        "page_count": len(pages),
        "chunk_count": len(store.chunks),
        "retrieval_method": store.retrieval_method,
        "embedding_model": store.embedding_model if store.retrieval_method == "faiss_sentence_transformer" else None,
        "warnings": warnings + store.warnings,
    }


@app.post("/api/infer")
def infer(request: InferenceRequest):
    try:
        return run_inference(
            request.query,
            document_text=request.document_text,
            document_pages=request.document_pages,
            source_name=request.source_name,
            index_id=request.index_id,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            top_k=request.top_k,
            image_data_url=request.image_data_url,
            force_demo=request.force_demo,
            use_verification=request.use_verification,
            auto_escalate=request.auto_escalate,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {str(exc)[:300]}")


@app.post("/api/benchmark")
def benchmark(request: Optional[BenchmarkRequest] = Body(default=None)):
    config.refresh_if_env_changed()
    force_demo = (
        request.force_demo
        if request is not None and request.force_demo is not None
        else (config.APP_MODE == "demo")
    )
    limit = request.limit if request is not None else None
    use_verification = request.use_verification if request is not None else True
    try:
        return run_benchmark(force_demo=force_demo, limit=limit, use_verification=use_verification)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)[:300])
