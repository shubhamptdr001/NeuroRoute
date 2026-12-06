from types import SimpleNamespace
from unittest.mock import patch
import groq
import httpx
import numpy as np

from backend import config, service
from backend.benchmark import BENCHMARK_DATASET, evaluate_answer_quality, summarize_benchmark
from backend.complexity import estimate_complexity
from backend.confidence import evaluate_confidence
from backend.planner import build_execution_graph, generate_plan, select_model_tier
from modules.llm_engine import ConfigurationError, LLMEngine, LLMProviderError
from modules.retrieval import (
    DocumentVectorStore,
    chunk_pages,
    chunk_text,
    clean_document_text,
    extract_pdf_pages,
)
from modules.tool_engine import run_safe_tool


def _restore_config():
    config.load_config(config.ENV_PATH, override=True)


def test_env_loading_independent_of_cwd(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=gsk_test_example_key_123456\n"
        "SMALL_MODEL=openai/gpt-oss-20b\n"
        "ADVANCED_MODEL=openai/gpt-oss-120b\n"
        "CONFIDENCE_THRESHOLD=0.75\n",
        encoding="utf-8",
    )
    other_dir = tmp_path / "subdir"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)
    try:
        loaded = config.load_config(env_file, override=True)
        assert loaded["provider_configured"] is True
        assert config.SMALL_MODEL == "openai/gpt-oss-20b"
        assert config.ADVANCED_MODEL == "openai/gpt-oss-120b"
        assert config.CONFIDENCE_THRESHOLD == 0.75
    finally:
        _restore_config()


def test_api_key_validation_never_exposes_key():
    assert config.is_configured_api_key("") is False
    assert config.is_configured_api_key("your_actual_groq_api_key") is False
    assert config.is_configured_api_key("gsk_valid_format_key_123456") is True


def test_complexity_and_four_computational_paths():
    c_simple = estimate_complexity("What is FedAvg?")
    p_simple = generate_plan(c_simple)
    assert p_simple["path_id"] == "PATH_A_SIMPLE"
    assert p_simple["tier"] == "small"
    assert not c_simple.needs_rag and not c_simple.needs_tool

    c_rag = estimate_complexity("Summarize this uploaded document", has_document=True)
    p_rag = generate_plan(c_rag)
    assert p_rag["path_id"] == "PATH_B_KNOWLEDGE"
    assert not c_rag.needs_tool
    assert p_rag["tier"] == "small"

    c_complex = estimate_complexity("Analyze and compare FedAvg vs FedProx step by step")
    p_complex = generate_plan(c_complex)
    assert p_complex["path_id"] == "PATH_C_COMPLEX"
    assert p_complex["tier"] == "advanced"

    c_tool = estimate_complexity("Calculate the average of 10, 20, and 30.")
    p_tool = generate_plan(c_tool)
    assert p_tool["path_id"] == "PATH_D_TOOL"
    assert p_tool["tier"] == "small"

    meaning = estimate_complexity("What is the meaning of FedAvg?")
    assert not meaning.needs_tool
    assert select_model_tier(meaning) == "small"


def test_rag_cleaning_chunking_and_overlap():
    dirty = "Federated-\nlearning enables\t\tdecentralized training.\n\n\n\nClients average weights."
    cleaned = clean_document_text(dirty)
    assert "Federatedlearning" in cleaned or "Federated" in cleaned
    assert "\t\t" not in cleaned

    long_text = ("Sentence one explains FedAvg aggregation. " * 25).strip()
    chunks = chunk_text(long_text, chunk_size=260, chunk_overlap=60, source="paper.pdf", page=2)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 260 for c in chunks)
    assert all(c["source"] == "paper.pdf" and c["page"] == 2 for c in chunks)

    page_chunks = chunk_pages(
        [{"page": 1, "text": "Page one text.", "source": "a.pdf"}, {"page": 2, "text": "Page two text.", "source": "a.pdf"}],
        chunk_size=200,
        chunk_overlap=20,
    )
    assert [c["page"] for c in page_chunks] == [1, 2]


def test_empty_pdf_extraction_handled_safely():
    pages, warnings = extract_pdf_pages(b"", source_name="empty.pdf")
    assert pages == []
    assert warnings

    bad_pages, bad_warnings = extract_pdf_pages(b"not a real pdf", source_name="broken.pdf")
    assert bad_pages == []
    assert bad_warnings


def test_faiss_vector_store_indexing_and_search(monkeypatch):
    import modules.retrieval as ret

    def fake_embed(texts, model_name=None):
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array([
                1.0 if ("fedprox" in tl or "proximal" in tl) else 0.1,
                1.0 if ("cache" in tl or "redis" in tl) else 0.1,
                1.0 if ("faiss" in tl or "vector" in tl) else 0.1,
            ], dtype="float32")
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs), "mock-minilm"

    monkeypatch.setattr(ret, "embed_texts", fake_embed)
    chunks = [
        {"chunk_id": 0, "source": "doc.pdf", "page": 1, "text": "Redis caching reduces API latency."},
        {"chunk_id": 1, "source": "doc.pdf", "page": 2, "text": "FedProx adds a proximal term for non-IID stability."},
        {"chunk_id": 2, "source": "doc.pdf", "page": 3, "text": "FAISS indexes dense vectors for similarity search."},
    ]
    store = DocumentVectorStore(chunks, index_id="test_idx", source_name="doc.pdf", use_embeddings=True)
    assert store.retrieval_method == "faiss_sentence_transformer"
    ctx, items, method = store.search("How does FedProx handle non-IID data?", top_k=2)
    assert method == "faiss_sentence_transformer"
    assert items[0]["page"] == 2
    assert "FedProx" in items[0]["text"]
    assert "Page 2" in ctx


def test_tool_execution():
    res = run_safe_tool("Calculate the average of 12, 18, 25 and 30.")
    assert res["ok"] and res["result"] == 21.25


def test_confidence_signals_and_escalation(monkeypatch):
    eval_low = evaluate_confidence(
        answer="I don't know.",
        query="Analyze FedAvg",
        live=True,
        verification_status="flagged",
        tier="small",
    )
    assert eval_low["score"] < 0.72
    assert eval_low["below_threshold"] is True

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(config, "ADVANCED_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.75)

    calls = []

    class EscalationCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            if len(calls) == 1:
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Short reply."))],
                    usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
                )
            if len(calls) == 2:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(
                                content="Detailed architectural explanation covering FedAvg, non-IID client drift, "
                                "and FedProx proximal regularization with step-by-step convergence trade-offs."
                            ),
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=40, completion_tokens=90),
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="PASS\nAnswer is complete."))],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=12),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=EscalationCompletions()))
    with patch("modules.llm_engine.Groq", return_value=fake_client):
        res = service.run_inference("What is FedAvg?", force_demo=False, use_verification=True)

    assert res["initial_model"] == "openai/gpt-oss-20b"
    assert res["escalated"] is True
    assert res["escalation_reason"] is not None
    assert res["model_used"] == "openai/gpt-oss-120b"
    assert res["final_verification_status"] == "passed"
    assert res["confidence"] > res["initial_confidence"]


def test_execution_graph_records_completed_and_skipped_nodes():
    c = estimate_complexity("What is Python?")
    plan = generate_plan(c, use_verification=False)
    graph = build_execution_graph(
        plan,
        {
            "input": {"status": "completed", "duration_ms": 0.0, "detail": "ok"},
            "complexity_estimator": {"status": "completed", "duration_ms": 1.2, "detail": "LOW"},
            "adaptive_router": {"status": "completed", "duration_ms": 0.4, "detail": "PATH_A_SIMPLE"},
            "llm_executor": {"status": "completed", "duration_ms": 120.0, "detail": "gpt-oss-20b"},
            "confidence_evaluator": {"status": "completed", "duration_ms": 0.3, "detail": "0.68"},
            "final_response": {"status": "completed", "duration_ms": 0.0, "detail": "done"},
        },
        escalated=False,
    )
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["rag_retriever"]["status"] == "skipped"
    assert by_id["safe_tool"]["status"] == "skipped"
    assert by_id["llm_executor"]["status"] == "completed"
    assert "flowchart LR" in graph["mermaid"]


def test_benchmark_dataset_quality_and_summary():
    assert len(BENCHMARK_DATASET) == 20
    q_math = evaluate_answer_quality(
        {"category": "math_calculation", "expected_number": 21.25},
        "The average is 21.25.",
        "live",
    )
    assert q_math == 1.0

    rows = [
        {
            "query_id": "Q01",
            "adaptive_latency_ms": 150.0,
            "fixed_latency_ms": 300.0,
            "adaptive_total_tokens": 100,
            "fixed_total_tokens": 200,
            "adaptive_cost_usd": 0.00001,
            "fixed_cost_usd": 0.00010,
            "adaptive_quality": 0.9,
            "fixed_quality": 0.9,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q02",
            "adaptive_latency_ms": 250.0,
            "fixed_latency_ms": 500.0,
            "adaptive_total_tokens": 150,
            "fixed_total_tokens": 250,
            "adaptive_cost_usd": 0.00002,
            "fixed_cost_usd": 0.00015,
            "adaptive_quality": 0.85,
            "fixed_quality": 0.9,
            "adaptive_escalated": True,
            "adaptive_error": None,
            "fixed_error": None,
        },
    ]
    summary = summarize_benchmark(rows, use_verification=True, force_demo=False)
    assert summary["comparison"]["latency_improvement_pct"] == 50.0
    assert summary["comparison"]["cost_reduction_pct"] == 88.0
    assert summary["adaptive"]["escalation_rate_pct"] == 50.0


def test_missing_api_key_and_groq_error_handling(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    engine = LLMEngine(force_demo=False)
    try:
        engine.generate("What is FedAvg?", tier="small")
        assert False, "Expected ConfigurationError"
    except ConfigurationError as exc:
        assert "GROQ_API_KEY" in str(exc)

    res = service.run_inference("What is FedAvg?", force_demo=False)
    assert res["mode"] == "error"
    assert "LOCAL DEMO" not in res["answer"]

    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)

    class RateLimitedCompletions:
        def create(self, **kwargs):
            raise groq.RateLimitError("rate limited", response=resp, body=None)

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=RateLimitedCompletions()))):
        try:
            LLMEngine(force_demo=False).generate("Hi", tier="small")
            assert False, "Expected LLMProviderError"
        except LLMProviderError as exc:
            assert "rate limit" in str(exc).lower()
