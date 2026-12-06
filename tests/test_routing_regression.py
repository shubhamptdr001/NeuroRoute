from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from streamlit.testing.v1 import AppTest

from backend import config, service
from modules.llm_engine import LLMProviderError

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def _patch_live_config(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(config, "ADVANCED_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.72)
    monkeypatch.setattr(config, "MAX_ESCALATIONS", 1)


def test_a_simple_one_sentence_query_no_unnecessary_escalation(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        # 96 chars (< 150 chars, similar to the exact user repro with heuristic score ~0.64)
                        message=SimpleNamespace(
                            content="Artificial Intelligence is the capability of machines to perform tasks that mimic human cognition."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=18),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        res = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=True,
        )

    assert res["initial_path"] == "PATH_A_SIMPLE"
    assert res["final_path"] == "PATH_A_SIMPLE"
    assert res["complexity_level"] == "LOW"
    assert res["initial_model"] == "openai/gpt-oss-20b"
    assert res["final_model"] == "openai/gpt-oss-20b"
    assert res["model_used"] == "openai/gpt-oss-20b"
    assert res["escalation_triggered"] is False
    assert res["escalated"] is False
    assert called_models == ["openai/gpt-oss-20b"]
    assert res["models_actually_called"] == ["openai/gpt-oss-20b"]


def test_b_simple_query_verification_off_makes_no_verification_call(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="AI enables machines to learn and reason."))],
                usage=SimpleNamespace(prompt_tokens=15, completion_tokens=10),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        res = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=True,
        )

    assert res["verification_enabled"] is False
    assert res["verification_executed"] is False
    assert res["final_verification_status"] == "not_run"
    assert called_models == ["openai/gpt-oss-20b"]


def test_c_simple_query_verification_on_records_policy_result(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Artificial Intelligence is the simulation of human intelligence by computer systems."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=18, completion_tokens=15),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        res = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=True,
            auto_escalate=True,
        )

    assert res["verification_enabled"] is True
    assert res["verification_executed"] is True
    assert res["final_verification_status"] == "passed"
    # Lightweight structural verification on PATH_A_SIMPLE does not waste an extra LLM call
    assert called_models == ["openai/gpt-oss-20b"]
    assert res["final_model"] == "openai/gpt-oss-20b"


def test_d_complex_query_routes_to_advanced_model(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if len(called_models) == 1:
                text = (
                    "FedAvg averages client updates proportionally, whereas FedProx adds a proximal term "
                    "mu/2 ||w - w_t||^2 to stabilize convergence under non-IID heterogeneity."
                )
            else:
                text = "PASS\nAddresses mathematical differences, convergence, and trade-offs."
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=60),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        res = service.run_inference(
            "Compare FedAvg and FedProx in federated learning, explain their mathematical differences, "
            "convergence behaviour, and practical trade-offs.",
            force_demo=False,
            use_verification=True,
        )

    assert res["initial_path"] == "PATH_C_COMPLEX"
    assert res["final_path"] == "PATH_C_COMPLEX"
    assert res["initial_model"] == "openai/gpt-oss-120b"
    assert res["final_model"] == "openai/gpt-oss-120b"
    assert called_models[0] == "openai/gpt-oss-120b"
    assert res["verification_executed"] is True


def test_e_failed_or_empty_small_model_response_handling_and_escalation(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class EmptyThenAdvancedCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-20b":
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=""))],
                    usage=SimpleNamespace(prompt_tokens=15, completion_tokens=0),
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Recovered answer from advanced model: AI refers to intelligent machine behavior."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=20),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=EmptyThenAdvancedCompletions()))):
        # With auto_escalate=True, empty small response escalates once to advanced model with recorded reason
        res_esc = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=True,
        )
        assert res_esc["escalation_triggered"] is True
        assert res_esc["initial_model"] == "openai/gpt-oss-20b"
        assert res_esc["final_model"] == "openai/gpt-oss-120b"
        assert "failed" in res_esc["escalation_reason"].lower()
        assert res_esc["models_actually_called"] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

        # With auto_escalate=False, empty small response returns clean error without invoking 120B
        called_models.clear()
        res_err = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=False,
        )
        assert res_err["mode"] == "error"
        assert res_err["escalation_triggered"] is False
        assert called_models == ["openai/gpt-oss-20b"]


def test_f_explicit_uncertainty_triggers_escalation_only_when_policy_enabled(monkeypatch):
    _patch_live_config(monkeypatch)
    called_models = []

    class UncertainCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-20b":
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content="I don't know and cannot verify this claim."),
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=15, completion_tokens=12),
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Artificial Intelligence refers to systems designed to perform tasks requiring human-like intelligence."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=UncertainCompletions()))):
        res_yes = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=True,
        )
        assert res_yes["escalation_triggered"] is True
        assert "uncertainty" in res_yes["escalation_reason"].lower()
        assert res_yes["final_model"] == "openai/gpt-oss-120b"

        called_models.clear()
        res_no = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=False,
        )
        assert res_no["escalation_triggered"] is False
        assert res_no["final_model"] == "openai/gpt-oss-20b"
        assert called_models == ["openai/gpt-oss-20b"]


def test_g_metadata_consistency_across_backend_dashboard_and_history(monkeypatch):
    _patch_live_config(monkeypatch)

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Artificial Intelligence is the simulation of human intelligence processes by machines."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=18, completion_tokens=14),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))):
        backend_res = service.run_inference(
            "Define Artificial Intelligence in one simple sentence.",
            force_demo=False,
            use_verification=False,
            auto_escalate=True,
        )

    assert backend_res["initial_model"] == backend_res["final_model"] == backend_res["model_used"] == "openai/gpt-oss-20b"
    assert backend_res["initial_confidence"] == backend_res["final_confidence"] == backend_res["confidence"]
    assert backend_res["actual_execution_steps"] == backend_res["steps"]
    assert backend_res["models_actually_called"] == ["openai/gpt-oss-20b"]

    health_payload = {
        "status": "ok",
        "service": "NeuroRoute",
        "build_id": config.APP_BUILD_ID,
        "provider_configured": True,
        "app_mode": "auto",
        "auto_escalate": True,
        "rag": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "chunk_size": 800, "chunk_overlap": 150, "top_k": 4},
        "models": {"small": "openai/gpt-oss-20b", "advanced": "openai/gpt-oss-120b", "vision": "qwen/qwen3.8-27b"},
    }
    mock_health = MagicMock(ok=True, status_code=200)
    mock_health.json.return_value = health_payload
    mock_infer = MagicMock(ok=True, status_code=200)
    mock_infer.json.return_value = backend_res

    with patch("requests.get", return_value=mock_health), patch("requests.post", return_value=mock_infer):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.chat_input[0].set_value("Define Artificial Intelligence in one simple sentence.").run()
        assert not at.exception
        hist_item = at.session_state["history"][-1]["result"]
        assert hist_item["final_model"] == "openai/gpt-oss-20b"
        assert at.session_state["last_result"]["final_model"] == hist_item["final_model"]
        assert any("Final Model: `openai/gpt-oss-20b`" in m.value for m in at.markdown)
