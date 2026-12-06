from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend import config
from backend.main import app

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def test_fastapi_health_infer_upload_and_benchmark(monkeypatch):
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "NeuroRoute"
    assert "rag" in body and "routing_thresholds" in body

    # Empty PDF upload should return ok=False with warning, not crash
    empty_up = client.post(
        "/api/upload_pdf",
        files={"file": ("empty.pdf", b"", "application/pdf")},
        data={"chunk_size": "500", "chunk_overlap": "100"},
    )
    assert empty_up.status_code == 200
    assert empty_up.json()["ok"] is False

    # Missing key in live mode must return mode="error" on /api/infer and 400 on /api/benchmark
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    infer_resp = client.post("/api/infer", json={"query": "What is FedAvg?", "force_demo": False})
    assert infer_resp.status_code == 200
    assert infer_resp.json()["mode"] == "error"

    bench_resp = client.post("/api/benchmark", json={"force_demo": False, "limit": 2})
    assert bench_resp.status_code == 400
    assert "GROQ_API_KEY" in bench_resp.json()["detail"]

    # Explicit demo benchmark runs cleanly
    demo_bench = client.post("/api/benchmark", json={"force_demo": True, "limit": 3})
    assert demo_bench.status_code == 200
    bdata = demo_bench.json()
    assert len(bdata["results"]) == 3
    assert bdata["summary"]["total_queries"] == 3


def test_model_selection_integration_mocked_groq(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(config, "ADVANCED_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.60)

    called_models = []

    class FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="PASS\nClear, detailed response with supporting analysis and reasoning." * 2),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=25, completion_tokens=55),
            )

    client = TestClient(app)
    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        r_small = client.post("/api/infer", json={"query": "What is FedAvg?", "force_demo": False}).json()
        r_adv = client.post(
            "/api/infer",
            json={"query": "Analyze and compare FedAvg and FedProx architectures step by step", "force_demo": False},
        ).json()

    assert r_small["path_id"] == "PATH_A_SIMPLE"
    assert r_small["model_used"] == "openai/gpt-oss-20b"
    assert r_adv["path_id"] == "PATH_C_COMPLEX"
    assert r_adv["model_used"] == "openai/gpt-oss-120b"
    assert called_models[0] == "openai/gpt-oss-20b"
    assert "openai/gpt-oss-120b" in called_models[1:]


def test_streamlit_apptest_live_and_error_flows():
    health_payload = {
        "status": "ok",
        "service": "NeuroRoute",
        "provider_configured": True,
        "app_mode": "auto",
        "rag": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "chunk_size": 800, "chunk_overlap": 150, "top_k": 4},
        "models": {"small": "openai/gpt-oss-20b", "advanced": "openai/gpt-oss-120b", "vision": "qwen/qwen3.8-27b"},
    }
    infer_payload = {
        "answer": "FedAvg aggregates local client weights proportionally.",
        "route": ["small_llm", "confidence_and_termination"],
        "path_id": "PATH_A_SIMPLE",
        "path_name": "PATH A — Simple",
        "routing_reason": "Low complexity routed to small model.",
        "model_tier": "small",
        "complexity_score": 0,
        "complexity_level": "LOW",
        "task_type": "general",
        "complexity_signals": ["No high-complexity signals detected"],
        "confidence": 0.76,
        "confidence_reasons": ["Live model inference used"],
        "confidence_signals": {"answer_completeness": 0.7, "mode": "live"},
        "confidence_threshold": 0.72,
        "initial_route": ["small_llm", "confidence_and_termination"],
        "initial_model": "openai/gpt-oss-20b",
        "initial_confidence": 0.76,
        "initial_confidence_signals": {"answer_completeness": 0.7},
        "escalated": False,
        "escalation_reason": None,
        "final_verification_status": "not_run",
        "mode": "live",
        "model_used": "openai/gpt-oss-20b",
        "latency_ms": 140.0,
        "estimated_cost_usd": 0.00001,
        "input_tokens": 40,
        "output_tokens": 30,
        "steps": [{"name": "Model Inference", "status": "completed", "latency_ms": 135.0, "detail": "openai/gpt-oss-20b · live"}],
        "execution_graph": {
            "nodes": [{"id": "llm_executor", "label": "LLM Executor", "status": "completed", "duration_ms": 135.0, "detail": "ok"}],
            "edges": [],
            "execution_order": ["llm_executor"],
            "mermaid": 'flowchart LR\n    llm_executor["LLM Executor"]',
        },
        "retrieved_context": "",
        "retrieved_chunks": [],
        "retrieval_meta": {"retrieval_method": "none"},
        "warnings": [],
        "error": None,
    }

    mock_health = MagicMock(ok=True, status_code=200)
    mock_health.json.return_value = health_payload
    mock_infer = MagicMock(ok=True, status_code=200)
    mock_infer.json.return_value = infer_payload

    with patch("requests.get", return_value=mock_health), patch("requests.post", return_value=mock_infer) as post_mock:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        assert at.session_state["force_demo"] is False
        at.chat_input[0].set_value("What is FedAvg?").run()
        assert not at.exception
        assert post_mock.called
        assert any("FedAvg aggregates local client weights" in m.value for m in at.markdown)

    error_payload = dict(infer_payload, mode="error", error="No valid GROQ_API_KEY is configured.", answer="No valid GROQ_API_KEY is configured.")
    mock_err = MagicMock(ok=True, status_code=200)
    mock_err.json.return_value = error_payload
    with patch("requests.get", return_value=mock_health), patch("requests.post", return_value=mock_err):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.chat_input[0].set_value("What is FedAvg?").run()
        assert not at.exception
        assert any("No valid GROQ_API_KEY" in e.value for e in at.error)
