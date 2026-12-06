from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from streamlit.testing.v1 import AppTest

from backend import config, service
from backend.complexity import estimate_complexity
from backend.confidence import verify_rag_grounding
from backend.planner import generate_plan

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"

SAMPLE_RESUME = (
    "Project 1: AI Interview Preparation Assistant (FastAPI, React, Groq API). "
    "Built an adaptive interview coaching tool with question bank retrieval.\n\n"
    "Project 2: JobTrack (Django, PostgreSQL, Docker). "
    "Built an application tracking dashboard with status pipelines."
)


def _patch_live(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(config, "ADVANCED_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.72)
    monkeypatch.setattr(config, "MAX_ESCALATIONS", 1)


def test_unsupported_technology_attribution_detected_and_repaired(monkeypatch):
    items = [
        {"chunk_id": 0, "source": "resume.pdf", "page": 1, "score": 0.85, "text": "AI Interview Preparation Assistant uses FastAPI and React."},
        {"chunk_id": 1, "source": "resume.pdf", "page": 1, "score": 0.80, "text": "JobTrack uses Django and PostgreSQL."},
    ]

    bad_answer = (
        "Both AI Interview Preparation Assistant and JobTrack use Alembic and GitHub Actions CI "
        "[Passage 1 | Page 1]."
    )
    check = verify_rag_grounding(bad_answer, items)
    assert check["passed"] is False
    assert "alembic" in check["unsupported_terms"]
    assert "github actions" in check["unsupported_terms"]

    # Hypothetical question section mentioning conceptual topics must not fail documented-experience check
    good_interview_answer = (
        "**Documented Experience Questions (Grounded in Retrieved Passages):**\n"
        "- How did you structure FastAPI endpoints in AI Interview Preparation Assistant? [Passage 1 | Page 1]\n"
        "- How did you design PostgreSQL schemas in JobTrack? [Passage 2 | Page 1]\n\n"
        "**Hypothetical / General Knowledge Questions (Not Claimed as Resume Facts):**\n"
        "- Hypothetically, how would you add Alembic migrations or GitHub Actions CI if scaling these apps?"
    )
    good_check = verify_rag_grounding(good_interview_answer, items)
    assert good_check["passed"] is True
    assert good_check["cited_passages"] == [1, 2]

    # End-to-end service repair: initial small model outputs unsupported Alembic/GitHub Actions -> verification flags -> escalates & repairs
    _patch_live(monkeypatch)
    calls = []

    class GroundingRepairCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            if len(calls) == 1:
                content = bad_answer
            elif len(calls) == 2:
                content = "FLAG\nAlembic and GitHub Actions CI are not supported by the retrieved passages."
            else:
                content = good_interview_answer
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=40),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=GroundingRepairCompletions()))):
        res = service.run_inference(
            "Generate interview questions for AI Interview Preparation Assistant and JobTrack from my uploaded resume.",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            chunk_size=160,
            chunk_overlap=20,
            force_demo=False,
            use_verification=True,
            auto_escalate=True,
        )

    assert res["initial_path"] == "PATH_B_KNOWLEDGE"
    assert res["escalation_triggered"] is True
    assert res["final_verification_status"] == "passed"
    assert res["confidence_signals"]["rag_grounding"]["passed"] is True


def test_missing_information_in_pdf_returns_explicit_not_mentioned(monkeypatch):
    _patch_live(monkeypatch)
    items = [
        {"chunk_id": 0, "source": "resume.pdf", "page": 1, "score": 0.45, "text": SAMPLE_RESUME},
    ]
    g = verify_rag_grounding("Not mentioned in the uploaded resume.", items)
    assert g["passed"] is True
    assert g["explicit_not_mentioned"] is True

    class MissingInfoCompletions:
        def create(self, **kwargs):
            if "audit" in kwargs["messages"][0]["content"].lower():
                text = "PASS\nCorrectly reported missing info."
            else:
                text = "Not mentioned in the uploaded resume."
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=MissingInfoCompletions()))):
        res = service.run_inference(
            "What is the candidate's Olympic swimming record in my uploaded resume?",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
            auto_escalate=True,
        )

    assert res["initial_path"] == "PATH_B_KNOWLEDGE"
    assert "Not mentioned in the uploaded resume." in res["answer"]
    assert res["escalation_triggered"] is False
    assert res["final_verification_status"] == "passed"


def test_passage_citations_validation():
    items = [
        {"chunk_id": 0, "source": "resume.pdf", "page": 1, "score": 0.9, "text": "Built JobTrack using Django."},
        {"chunk_id": 1, "source": "resume.pdf", "page": 2, "score": 0.8, "text": "Used PostgreSQL for persistence."},
    ]
    valid = verify_rag_grounding(
        "JobTrack uses Django [Passage 1 | Page 1] and PostgreSQL [Passage 2 | Page 2].",
        items,
    )
    assert valid["passed"] is True
    assert valid["cited_passages"] == [1, 2]

    invalid_idx = verify_rag_grounding(
        "JobTrack uses Django [Passage 5 | Page 1].",
        items,
    )
    assert invalid_idx["passed"] is False
    assert invalid_idx["invalid_citations"] == [5]

    missing_cit = verify_rag_grounding("JobTrack uses Django and PostgreSQL.", items)
    assert missing_cit["passed"] is False
    assert missing_cit["missing_citations"] is True


def test_arithmetic_query_routes_to_path_d_even_with_pdf_attached(monkeypatch):
    _patch_live(monkeypatch)
    c = estimate_complexity("Calculate the average of 12, 18, 25 and 30", has_document=True)
    plan = generate_plan(c)
    assert c.needs_tool is True
    assert c.needs_rag is False
    assert plan["path_id"] == "PATH_D_TOOL"

    class ToolAnswerCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="The average of 12, 18, 25, and 30 is 21.25."))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=16),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=ToolAnswerCompletions()))):
        res = service.run_inference(
            "Calculate the average of 12, 18, 25 and 30",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
        )

    assert res["request_id"].startswith("req_")
    assert res["initial_path"] == "PATH_D_TOOL"
    assert res["final_path"] == "PATH_D_TOOL"
    assert "safe_python_tool" in res["route"]
    assert "document_retrieval" not in res["route"]
    assert res["retrieved_chunks"] == []


def test_resume_question_routes_to_path_b_and_history_records_distinct_routes(monkeypatch):
    _patch_live(monkeypatch)

    class ResumeAndMathCompletions:
        def create(self, **kwargs):
            prompt = kwargs["messages"][-1]["content"]
            if "audit" in kwargs["messages"][0]["content"].lower():
                text = "PASS\nGrounded with citations."
            elif "21.25" in prompt:
                text = "The average is 21.25."
            else:
                text = "JobTrack uses Django, PostgreSQL, and Docker [Passage 1 | Page 1]."
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(prompt_tokens=25, completion_tokens=20),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=ResumeAndMathCompletions()))):
        r_resume = service.run_inference(
            "Which technologies does JobTrack use in my uploaded resume?",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
        )
        r_math = service.run_inference(
            "Calculate the average of 12, 18, 25 and 30",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
        )

    assert r_resume["final_path"] == "PATH_B_KNOWLEDGE"
    assert r_math["final_path"] == "PATH_D_TOOL"
    assert r_resume["request_id"] != r_math["request_id"]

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

    responses = [MagicMock(ok=True, status_code=200), MagicMock(ok=True, status_code=200)]
    responses[0].json.return_value = r_resume
    responses[1].json.return_value = r_math

    with patch("requests.get", return_value=mock_health), patch("requests.post", side_effect=responses):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.chat_input[0].set_value("Which technologies does JobTrack use in my uploaded resume?").run()
        at.chat_input[0].set_value("Calculate the average of 12, 18, 25 and 30").run()
        assert not at.exception
        hist = at.session_state["history"]
        assert len(hist) == 2
        assert hist[0]["selected_path"] == "PATH_B_KNOWLEDGE"
        assert hist[0]["request_id"] == r_resume["request_id"]
        assert hist[1]["selected_path"] == "PATH_D_TOOL"
        assert hist[1]["request_id"] == r_math["request_id"]


def test_pdf_attached_with_explicit_exclusion_and_complex_reasoning_routes_path_c(monkeypatch):
    _patch_live(monkeypatch)
    prompts_sent = []

    class CaptureCompletions:
        def create(self, **kwargs):
            prompts_sent.append(kwargs["messages"][-1]["content"])
            if "strict answer reviewer" in kwargs["messages"][0]["content"].lower():
                content = "PASS\nComplete technical design and mathematical comparison."
            else:
                content = (
                    "Federated learning across five hospitals uses FedAvg local SGD aggregation and "
                    "FedProx proximal regularization mu/2 ||w - w_t||^2 to mitigate non-IID client drift."
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=60),
            )

    # Case 1: Explicit exclusion ("Do not refer to or retrieve my uploaded resume") + complex reasoning
    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=CaptureCompletions()))):
        res_excluded = service.run_inference(
            "Do not refer to or retrieve my uploaded resume. Design a federated learning system across "
            "five hospitals with mathematical FedAvg and FedProx comparison, non-IID challenges and solutions.",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
        )

    assert res_excluded["initial_path"] == "PATH_C_COMPLEX"
    assert res_excluded["final_path"] == "PATH_C_COMPLEX"
    assert res_excluded["final_model"] == "openai/gpt-oss-120b"
    assert "document_retrieval" not in res_excluded["route"]
    assert res_excluded["retrieved_chunks"] == []
    assert res_excluded["retrieved_context"] == ""
    assert all("JobTrack" not in p and "AI Interview Preparation Assistant" not in p for p in prompts_sent)

    # Case 2: Uploaded document alone (without document intent) + complex reasoning -> PATH C, NO RAG
    prompts_sent.clear()
    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=CaptureCompletions()))):
        res_general_complex = service.run_inference(
            "Design a federated learning architecture across five hospitals, provide a mathematical "
            "FedAvg/FedProx comparison, non-IID challenges and solutions.",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=True,
        )

    assert res_general_complex["initial_path"] == "PATH_C_COMPLEX"
    assert res_general_complex["final_path"] == "PATH_C_COMPLEX"
    assert res_general_complex["final_model"] == "openai/gpt-oss-120b"
    assert res_general_complex["retrieved_chunks"] == []
    assert res_general_complex["retrieved_context"] == ""
    assert all("JobTrack" not in p for p in prompts_sent)


def test_pdf_attached_with_explicit_exclusion_and_simple_question_routes_path_a(monkeypatch):
    _patch_live(monkeypatch)
    prompts_sent = []

    class SimpleCaptureCompletions:
        def create(self, **kwargs):
            prompts_sent.append(kwargs["messages"][-1]["content"])
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Artificial Intelligence is the simulation of human intelligence in machines."
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15),
            )

    for q in (
        "Do not use my uploaded document. Define Artificial Intelligence in one simple sentence.",
        "Ignore the uploaded resume and answer from general knowledge: What is FedAvg?",
        "Do not retrieve my PDF. What is Python?",
    ):
        prompts_sent.clear()
        with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleCaptureCompletions()))):
            res = service.run_inference(
                q,
                document_text=SAMPLE_RESUME,
                source_name="resume.pdf",
                force_demo=False,
                use_verification=False,
            )
        assert res["initial_path"] == "PATH_A_SIMPLE"
        assert res["final_path"] == "PATH_A_SIMPLE"
        assert res["final_model"] == "openai/gpt-oss-20b"
        assert res["retrieved_chunks"] == []
        assert res["retrieved_context"] == ""
        assert "document_retrieval" not in res["route"]
        assert all("JobTrack" not in p for p in prompts_sent)


def test_history_records_path_c_path_b_path_d_and_path_a_accurately(monkeypatch):
    _patch_live(monkeypatch)

    class MultiCompletions:
        def create(self, **kwargs):
            prompt = kwargs["messages"][-1]["content"]
            text = (
                "The average is 21.25."
                if "21.25" in prompt
                else "Valid answer covering the requested topic [Passage 1 | Page 1]."
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15),
            )

    with patch("modules.llm_engine.Groq", return_value=SimpleNamespace(chat=SimpleNamespace(completions=MultiCompletions()))):
        r_c = service.run_inference(
            "Do not refer to my uploaded resume. Design a federated learning system across five hospitals and compare FedAvg vs FedProx.",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=False,
        )
        r_b = service.run_inference(
            "Based on my uploaded resume, what technologies does JobTrack use?",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=False,
        )
        r_d = service.run_inference(
            "Calculate the average of 12, 18, 25 and 30.",
            document_text=SAMPLE_RESUME,
            source_name="resume.pdf",
            force_demo=False,
            use_verification=False,
        )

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
    resps = [MagicMock(ok=True, status_code=200) for _ in range(3)]
    resps[0].json.return_value = r_c
    resps[1].json.return_value = r_b
    resps[2].json.return_value = r_d

    with patch("requests.get", return_value=mock_health), patch("requests.post", side_effect=resps):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.chat_input[0].set_value("Do not refer to my uploaded resume. Design FL.").run()
        at.chat_input[0].set_value("Based on my uploaded resume, what technologies does JobTrack use?").run()
        at.chat_input[0].set_value("Calculate the average of 12, 18, 25 and 30.").run()
        assert not at.exception
        hist = at.session_state["history"]
        assert [(h["selected_path"], h["request_id"]) for h in hist] == [
            ("PATH_C_COMPLEX", r_c["request_id"]),
            ("PATH_B_KNOWLEDGE", r_b["request_id"]),
            ("PATH_D_TOOL", r_d["request_id"]),
        ]
        assert hist[0]["route"] == r_c["route"]
        assert "document_retrieval" not in hist[0]["route"]
