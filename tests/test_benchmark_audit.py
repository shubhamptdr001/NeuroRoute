from backend import config, service
from backend.benchmark import (
    BENCHMARK_DATASET,
    QUALITY_METHODOLOGY,
    benchmark_to_csv,
    evaluate_answer_quality,
    inspect_answer_quality,
    run_benchmark_suite,
    run_fixed_baseline_case,
    summarize_benchmark,
)
from modules.llm_engine import ConfigurationError, LLMEngine, LLMProviderError


def test_summarize_benchmark_latency_direction_cost_tokens_and_quality():
    # Reproduces the exact 6-query LIVE CSV aggregate numbers:
    # Adaptive avg latency = 2833.50 ms, Fixed avg latency = 3323.21 ms -> 14.74% faster
    # Adaptive cost = $0.00445402, Fixed cost = $0.00447953 -> 0.57% lower
    # Adaptive quality = 0.9125, Fixed quality = 0.9125
    # Adaptive tokens = 7999, Fixed tokens = 5867 (+36.34% tokens)
    rows = [
        {
            "query_id": "Q01",
            "adaptive_model": config.SMALL_MODEL,
            "adaptive_latency_ms": 1800.0,
            "fixed_latency_ms": 2200.0,
            "adaptive_total_tokens": 900,
            "fixed_total_tokens": 700,
            "adaptive_cost_usd": 0.00010000,
            "fixed_cost_usd": 0.00045000,
            "adaptive_quality": 1.0,
            "fixed_quality": 1.0,
            "adaptive_confidence": 0.85,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q02",
            "adaptive_model": config.SMALL_MODEL,
            "adaptive_latency_ms": 2100.0,
            "fixed_latency_ms": 2500.0,
            "adaptive_total_tokens": 1100,
            "fixed_total_tokens": 800,
            "adaptive_cost_usd": 0.00012000,
            "fixed_cost_usd": 0.00050000,
            "adaptive_quality": 1.0,
            "fixed_quality": 1.0,
            "adaptive_confidence": 0.90,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q03",
            "adaptive_model": config.SMALL_MODEL,
            "adaptive_latency_ms": 1900.0,
            "fixed_latency_ms": 2400.0,
            "adaptive_total_tokens": 1000,
            "fixed_total_tokens": 850,
            "adaptive_cost_usd": 0.00011000,
            "fixed_cost_usd": 0.00052000,
            "adaptive_quality": 0.825,
            "fixed_quality": 0.825,
            "adaptive_confidence": 0.88,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q04",
            "adaptive_model": config.SMALL_MODEL,
            "adaptive_latency_ms": 3900.0,
            "fixed_latency_ms": 3400.0,
            "adaptive_total_tokens": 1800,
            "fixed_total_tokens": 1100,
            "adaptive_cost_usd": 0.00025000,
            "fixed_cost_usd": 0.00075000,
            "adaptive_quality": 1.0,
            "fixed_quality": 1.0,
            "adaptive_confidence": 0.90,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q05",
            "adaptive_model": config.ADVANCED_MODEL,
            "adaptive_latency_ms": 3600.0,
            "fixed_latency_ms": 4600.0,
            "adaptive_total_tokens": 1600,
            "fixed_total_tokens": 1200,
            "adaptive_cost_usd": 0.00195000,
            "fixed_cost_usd": 0.00115000,
            "adaptive_quality": 0.825,
            "fixed_quality": 0.825,
            "adaptive_confidence": 0.88,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
        {
            "query_id": "Q06",
            "adaptive_model": config.ADVANCED_MODEL,
            "adaptive_latency_ms": 3701.0,
            "fixed_latency_ms": 4839.26,
            "adaptive_total_tokens": 1599,
            "fixed_total_tokens": 1217,
            "adaptive_cost_usd": 0.00192402,
            "fixed_cost_usd": 0.00110953,
            "adaptive_quality": 0.825,
            "fixed_quality": 0.825,
            "adaptive_confidence": 0.68,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        },
    ]

    summary = summarize_benchmark(rows, use_verification=True, force_demo=False)
    comp = summary["comparison"]

    assert summary["adaptive"]["avg_latency_ms"] == 2833.5
    assert summary["fixed"]["avg_latency_ms"] == 3323.21
    assert comp["latency_improvement_pct"] == 14.74
    assert comp["latency_direction"] == "faster"
    assert comp["latency_summary"] == "14.74% faster than fixed"

    assert summary["adaptive"]["total_estimated_cost_usd"] == 0.00445402
    assert summary["fixed"]["total_estimated_cost_usd"] == 0.00447953
    assert comp["cost_reduction_pct"] == 0.57
    assert comp["cost_direction"] == "lower"
    assert comp["cost_summary"] == "0.57% lower than fixed"

    assert summary["adaptive"]["total_tokens"] == 7999
    assert summary["fixed"]["total_tokens"] == 5867
    assert comp["token_diff"] == 2132
    assert comp["token_delta_pct"] == 36.34

    assert summary["adaptive"]["avg_quality"] == 0.9125
    assert summary["fixed"]["avg_quality"] == 0.9125
    assert comp["quality_delta_pct"] == 0.0

    assert summary["adaptive"]["escalation_count"] == 0
    assert summary["adaptive"]["escalation_rate_pct"] == 0.0
    assert comp["low_conf_advanced_no_escalation_count"] == 1


def test_summarize_benchmark_slower_direction_label():
    rows = [
        {
            "query_id": "Q01",
            "adaptive_latency_ms": 4000.0,
            "fixed_latency_ms": 3000.0,
            "adaptive_total_tokens": 500,
            "fixed_total_tokens": 500,
            "adaptive_cost_usd": 0.0005,
            "fixed_cost_usd": 0.0004,
            "adaptive_quality": 0.9,
            "fixed_quality": 0.9,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        }
    ]
    summary = summarize_benchmark(rows, use_verification=True, force_demo=False)
    comp = summary["comparison"]
    assert comp["latency_improvement_pct"] == -33.33
    assert comp["latency_direction"] == "slower"
    assert comp["latency_summary"] == "33.33% slower than fixed"
    assert comp["cost_direction"] == "higher"
    assert comp["cost_summary"] == "25.00% higher than fixed"


def test_quality_rubric_is_symmetric_and_explicitly_labeled():
    assert "not human" in QUALITY_METHODOLOGY.lower()
    assert "automated" in QUALITY_METHODOLOGY.lower()

    for item in BENCHMARK_DATASET[:6]:
        sample_answer = (
            "The final value is 875. "
            if item["category"] == "math_calculation"
            else "Detailed answer covering " + ", ".join(item.get("expected_terms") or ["concepts"]) + " in full depth " * 4
        )
        score_a = evaluate_answer_quality(item, sample_answer, "live")
        score_b = evaluate_answer_quality(item, sample_answer, "live")
        assert score_a == score_b
        assert 0.0 < score_a <= 1.0


def test_q06_low_confidence_on_advanced_model_does_not_escalate(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    calls = []

    class FakeEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, **kwargs):
            calls.append(tier)
            if tier == "small":
                # Simulate lightweight verification call returning FLAG -> confidence flagged (-0.10)
                return "FLAG\nNeeds deeper edge-case failure analysis.", {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            # Simulate Q06 PATH_C_COMPLEX advanced response (>150 chars -> 0.42+0.22+0.10+0.04-0.10 = 0.68)
            return (
                "A fault-tolerant distributed rate limiter uses Redis Lua token buckets or sliding windows across shards, "
                "partitioned consistent hashing, local in-memory fallback with circuit breakers, and asynchronous replication.",
                {
                    "input_tokens": 120,
                    "output_tokens": 300,
                    "model": config.ADVANCED_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", FakeEngine)

    q06 = BENCHMARK_DATASET[5]
    res = service.run_inference(q06["query"], force_demo=False, use_verification=True)

    assert res["path_id"] == "PATH_C_COMPLEX"
    assert res["model_used"] == config.ADVANCED_MODEL
    assert res["final_verification_status"] == "flagged"
    assert res["confidence"] == 0.68
    assert res["confidence"] < config.CONFIDENCE_THRESHOLD
    assert res["escalated"] is False
    assert res["escalation_triggered"] is False
    assert res["models_actually_called"] == [config.ADVANCED_MODEL, config.SMALL_MODEL]
    assert res["model_call_roles"] == [
        {"role": "answer", "model": config.ADVANCED_MODEL},
        {"role": "verification", "model": config.SMALL_MODEL},
    ]
    assert "advanced model" in (res["escalation_reason"] or "").lower()
    assert "redundant" in (res["termination_reason"] or "").lower()
    assert calls.count("advanced") == 1


def test_benchmark_error_handling_and_request_ids(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    # Missing key must fail fast instead of falling back to demo
    try:
        run_benchmark_suite(force_demo=False, limit=1)
        assert False, "Expected ConfigurationError when GROQ_API_KEY is missing"
    except ConfigurationError:
        pass

    try:
        run_fixed_baseline_case(BENCHMARK_DATASET[0], force_demo=False)
        assert False, "Expected ConfigurationError in fixed baseline when GROQ_API_KEY is missing"
    except ConfigurationError:
        pass

    # Simulate per-query provider error on fixed call while adaptive call succeeds
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")

    class FlakyEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, **kwargs):
            if tier == "advanced":
                raise LLMProviderError("Transient 503 from Groq")
            return (
                "Python is an interpreted high-level programming language used for general-purpose software.",
                {
                    "input_tokens": 40,
                    "output_tokens": 30,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", FlakyEngine)
    import backend.benchmark as bench_mod

    monkeypatch.setattr(bench_mod, "LLMEngine", FlakyEngine)

    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=False)
    row = suite["results"][0]
    summary = suite["summary"]

    assert row["adaptive_request_id"].startswith("req_")
    assert row["fixed_request_id"].startswith("fix_")
    assert row["adaptive_error"] is None
    assert "Transient 503" in row["fixed_error"]
    assert row["fixed_quality"] == 0.0
    assert row["mode"] == "error"
    assert "LOCAL DEMO" not in row["fixed_error"]
    assert summary["comparison"]["failure_count"] == 1
    assert summary["comparison"]["adaptive_failures"] == 0
    assert summary["comparison"]["fixed_failures"] == 1


def test_quality_rubric_065_vs_0825_vs_100_diagnostics():
    q01 = BENCHMARK_DATASET[0]
    q06 = BENCHMARK_DATASET[5]

    # Q01 accurate answer using "high level" (space) and omitting "interpreted" hits 2/4 -> 0.650
    q01_two_hits = (
        "Python is a general-purpose high level programming language widely used for web backends, "
        "automation, data analysis, and machine learning."
    )
    q01_three_hits = (
        "Python is an interpreted, general-purpose programming language prized for readable syntax "
        "across web services, automation, and machine learning."
    )
    assert len(q01_two_hits) >= 120 and len(q01_three_hits) >= 120
    info_q01_a = inspect_answer_quality(q01, q01_two_hits, "live")
    info_q01_f = inspect_answer_quality(q01, q01_three_hits, "live")
    assert info_q01_a["score"] == 0.65
    assert info_q01_a["term_hits"] == 2
    assert info_q01_a["missed_terms"] == ["interpreted", "high-level"]
    assert info_q01_f["score"] == 0.825
    assert info_q01_f["term_hits"] == 3

    # Q06 valid leaky-bucket/Envoy architecture missing "redis" and "sliding" hits 2/4 -> 0.650 vs 4/4 -> 1.000
    q06_two_hits = (
        "A fault-tolerant distributed rate limiter uses a token bucket cluster behind consistent hashing "
        "with local circuit breakers to keep check latency low under regional partition failures."
    )
    q06_four_hits = (
        "A fault-tolerant distributed rate limiter combines Redis Lua scripts with token bucket and "
        "sliding window counters, replication, and local caching to minimize tail latency at scale."
    )
    info_q06_a = inspect_answer_quality(q06, q06_two_hits, "live")
    info_q06_f = inspect_answer_quality(q06, q06_four_hits, "live")
    assert info_q06_a["score"] == 0.65
    assert info_q06_a["missed_terms"] == ["redis", "sliding"]
    assert info_q06_f["score"] == 1.0
    assert info_q06_f["term_hits"] == 4


def test_q04_rag_benchmark_exports_actual_retrieval_method_and_chunks(monkeypatch):
    import numpy as np
    import modules.retrieval as retrieval_mod
    import backend.benchmark as bench_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    def fake_embed(texts, model_name=None):
        vecs = np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))
        return vecs, "sentence-transformers/all-MiniLM-L6-v2"

    monkeypatch.setattr(retrieval_mod, "embed_texts", fake_embed)
    retrieval_mod._INDEX_CACHE.clear()

    class RagFakeEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, **kwargs):
            if system and "grounding auditor" in system.lower():
                return "PASS\nGrounded in Passage 1.", {
                    "input_tokens": 120,
                    "output_tokens": 12,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            if tier == "advanced":
                return (
                    "FedAvg performs local SGD on clients and computes a weighted average of client weights "
                    "proportional to dataset size.",
                    {
                        "input_tokens": 267,
                        "output_tokens": 60,
                        "model": config.ADVANCED_MODEL,
                        "mode": "live",
                    },
                )
            return (
                "According to the document, FedAvg runs multiple local SGD epochs on sampled clients and "
                "aggregates client weights via a weighted average proportional to each client's dataset size "
                "[Passage 1 | Page 1].",
                {
                    "input_tokens": 850,
                    "output_tokens": 90,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", RagFakeEngine)
    monkeypatch.setattr(bench_mod, "LLMEngine", RagFakeEngine)

    q04_only = [BENCHMARK_DATASET[3]]
    monkeypatch.setattr(bench_mod, "BENCHMARK_DATASET", q04_only)

    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=True)
    row = suite["results"][0]

    assert row["query_id"] == "Q04"
    assert row["adaptive_path"] == "PATH_B_KNOWLEDGE"
    assert "document_retrieval" in row["adaptive_route"]
    assert row["adaptive_retrieval_method"] == "faiss_sentence_transformer"
    assert row["adaptive_retrieved_chunks"] >= 1
    assert row["adaptive_total_chunks"] >= 1
    assert row["adaptive_retrieval_source"] == "federated_learning_notes.pdf"
    assert row["adaptive_retrieval_index_id"] != ""
    assert row["adaptive_embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"

    csv_text = benchmark_to_csv(suite["results"])
    assert "faiss_sentence_transformer" in csv_text
    assert "adaptive_retrieved_chunks" in csv_text


def test_q06_benchmark_row_exports_verification_role_and_termination_reason(monkeypatch):
    import backend.benchmark as bench_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    class Q06BenchEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, **kwargs):
            if tier == "small":
                return "FLAG\nMissing edge-case detail.", {
                    "input_tokens": 60,
                    "output_tokens": 12,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            return (
                "A fault-tolerant distributed rate limiter uses Redis Lua token bucket and sliding window "
                "counters with consistent hashing, circuit breakers, and replication for low latency at scale.",
                {
                    "input_tokens": 110,
                    "output_tokens": 220,
                    "model": config.ADVANCED_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", Q06BenchEngine)
    monkeypatch.setattr(bench_mod, "LLMEngine", Q06BenchEngine)
    monkeypatch.setattr(bench_mod, "BENCHMARK_DATASET", [BENCHMARK_DATASET[5]])

    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=True)
    row = suite["results"][0]

    assert row["query_id"] == "Q06"
    assert row["adaptive_model"] == config.ADVANCED_MODEL
    assert row["adaptive_confidence"] == 0.68
    assert row["adaptive_verification_status"] == "flagged"
    assert row["adaptive_escalated"] is False
    assert f"answer:{config.ADVANCED_MODEL}" in row["adaptive_model_call_roles"]
    assert f"verification:{config.SMALL_MODEL}" in row["adaptive_model_call_roles"]
    assert "redundant advanced-to-advanced escalation skipped" in row["adaptive_escalation_reason"]
    assert row["adaptive_termination_reason"] == row["adaptive_escalation_reason"]
    assert row["adaptive_term_coverage"] == "4/4"
    assert row["fixed_term_coverage"] == "4/4"


def test_path_aware_conciseness_and_detail_prompt_policy(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    recorded = []

    class CapturePromptEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            recorded.append({
                "tier": tier,
                "system": system or "",
                "prompt": prompt,
                "reasoning_effort": reasoning_effort,
            })
            if system and ("answer reviewer" in system.lower() or "grounding auditor" in system.lower()):
                return "PASS\nConcise check passed.", {
                    "input_tokens": 50,
                    "output_tokens": 8,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            if "42.5" in prompt or "21.25" in prompt:
                return "Average = (12 + 18 + 25 + 30) / 4 = 21.25.", {
                    "input_tokens": 45,
                    "output_tokens": 18,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            if "Retrieved document passages" in prompt:
                return (
                    "FedAvg computes a weighted average proportional to client dataset size after local SGD [Passage 1 | Page 1].",
                    {
                        "input_tokens": 220,
                        "output_tokens": 35,
                        "model": config.SMALL_MODEL,
                        "mode": "live",
                    },
                )
            if tier == "advanced":
                return (
                    "Distributed rate limiting balances shared state via Redis Lua token buckets against per-node cache latency.",
                    {
                        "input_tokens": 80,
                        "output_tokens": 110,
                        "model": config.ADVANCED_MODEL,
                        "mode": "live",
                    },
                )
            return (
                "Python is an interpreted, high-level programming language built for readability and general-purpose software.",
                {
                    "input_tokens": 45,
                    "output_tokens": 28,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", CapturePromptEngine)

    # 1. PATH_A_SIMPLE default: concise 2-4 sentence policy, 1 LLM call, small tier
    recorded.clear()
    res_a = service.run_inference("What is Python?", force_demo=False, use_verification=True)
    assert res_a["path_id"] == "PATH_A_SIMPLE"
    assert len(recorded) == 1
    assert "2-4 concise sentences" in recorded[0]["system"]
    assert "avoid multi-section headings" in recorded[0]["system"].lower()

    # 2. PATH_A_SIMPLE with explicit detail request: does not restrict to 2-4 sentences
    recorded.clear()
    res_a_detail = service.run_inference("Explain what Python is in detail.", force_demo=False, use_verification=False)
    assert res_a_detail["path_id"] == "PATH_A_SIMPLE"
    assert "2-4 concise sentences" not in recorded[0]["system"]

    # 3. PATH_B_KNOWLEDGE (non-resume Q04): preserves strict grounding & citations without interview-question boilerplate
    recorded.clear()
    res_b = service.run_inference(
        BENCHMARK_DATASET[3]["query"],
        document_text=BENCHMARK_DATASET[3]["document_text"],
        source_name="federated_learning_notes.pdf",
        force_demo=False,
        use_verification=True,
    )
    assert res_b["path_id"] == "PATH_B_KNOWLEDGE"
    assert "[Passage N | Page P]" in recorded[0]["system"]
    assert "exact technical terminology" in recorded[0]["system"]
    assert "Documented Experience Questions" not in recorded[0]["system"]
    assert len(recorded) == 2
    assert "be direct and brief" in recorded[1]["system"].lower()
    assert recorded[1]["reasoning_effort"] == "low"
    assert "Documented Experience Questions" not in recorded[1]["prompt"]

    # 4. PATH_C_COMPLEX: compact structured guidance without filler; verifier uses reasoning_effort="low"
    recorded.clear()
    res_c = service.run_inference(BENCHMARK_DATASET[5]["query"], force_demo=False, use_verification=True)
    assert res_c["path_id"] == "PATH_C_COMPLEX"
    assert "structured, compact explanations" in recorded[0]["system"]
    assert "avoid exhaustive textbook essays" in recorded[0]["system"].lower()
    assert "2-4 concise sentences" not in recorded[0]["system"]
    assert recorded[0]["reasoning_effort"] is None
    assert len(recorded) == 2
    assert "be direct and brief" in recorded[1]["system"].lower()
    assert recorded[1]["reasoning_effort"] == "low"

    # 5. PATH_D_TOOL: concise calculation steps + final answer without invented numbers
    recorded.clear()
    res_d = service.run_inference(BENCHMARK_DATASET[2]["query"], force_demo=False, use_verification=True)
    assert res_d["path_id"] == "PATH_D_TOOL"
    assert "concise calculation steps" in recorded[0]["system"]
    assert "do not invent numbers" in recorded[0]["system"].lower()


def test_long_answer_verification_preview_and_per_call_cost_accounting(monkeypatch):
    from backend.metrics import estimate_cost

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    long_opening = "HEAD_ARCHITECTURE_SECTION: " + ("Token bucket with Redis. " * 90)
    long_closing = "TAIL_BOTTLENECKS_SECTION: Latency bottlenecks include cross-region sync and key hot-spotting."
    long_answer = long_opening + "\n\n" + ("Middle detail. " * 200) + "\n\n" + long_closing

    preview = service._preview_for_verification(long_answer, max_chars=2500)
    assert len(preview) <= 2500
    assert "HEAD_ARCHITECTURE_SECTION:" in preview
    assert "TAIL_BOTTLENECKS_SECTION:" in preview

    verifier_prompts = []

    class CostAuditEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            if tier == "small":
                verifier_prompts.append((prompt, reasoning_effort))
                return "PASS\nCovers both architecture and bottlenecks.", {
                    "input_tokens": 1000,
                    "output_tokens": 500,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            return long_answer, {
                "input_tokens": 100,
                "output_tokens": 2000,
                "model": config.ADVANCED_MODEL,
                "mode": "live",
            }

    monkeypatch.setattr(service, "LLMEngine", CostAuditEngine)

    res = service.run_inference(BENCHMARK_DATASET[5]["query"], force_demo=False, use_verification=True)
    assert res["final_verification_status"] == "passed"
    assert len(verifier_prompts) == 1
    assert "TAIL_BOTTLENECKS_SECTION:" in verifier_prompts[0][0]
    assert verifier_prompts[0][1] == "low"

    # Per-call tier billing: 100/2000 billed as advanced + 1000/500 billed as small (NOT all 1100/2500 as advanced)
    expected_cost = estimate_cost("advanced", 100, 2000) + estimate_cost("small", 1000, 500)
    assert abs(res["estimated_cost_usd"] - round(expected_cost, 8)) <= 1e-8
    overbilled_cost = estimate_cost("advanced", 1100, 2500)
    assert res["estimated_cost_usd"] < overbilled_cost


def test_benchmark_summary_documents_prompt_and_verification_policies():
    rows = [
        {
            "query_id": "Q04",
            "adaptive_latency_ms": 2000.0,
            "fixed_latency_ms": 2000.0,
            "adaptive_total_tokens": 800,
            "fixed_total_tokens": 400,
            "adaptive_cost_usd": 0.0001,
            "fixed_cost_usd": 0.0003,
            "adaptive_quality": 0.825,
            "fixed_quality": 0.825,
            "adaptive_escalated": False,
            "adaptive_error": None,
            "fixed_error": None,
        }
    ]
    summary = summarize_benchmark(rows, use_verification=True, force_demo=False)
    notes = summary["notes"]
    assert "fixed_vs_adaptive_prompt_policy" in notes
    assert "verification_overhead_policy" in notes
    assert "PATH_C_COMPLEX" in notes["verification_overhead_policy"]


def test_path_b_stage_timings_cache_hits_and_query_embed_cache(monkeypatch):
    import numpy as np
    import modules.retrieval as retrieval_mod
    import backend.benchmark as bench_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    encode_calls = []

    class FakeEmbedModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
            encode_calls.append(list(texts))
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))

    retrieval_mod._INDEX_CACHE.clear()
    retrieval_mod._QUERY_EMBED_CACHE.clear()
    monkeypatch.setitem(retrieval_mod._EMBEDDER_CACHE, config.EMBEDDING_MODEL, FakeEmbedModel())

    class TimedRagEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            if system and "grounding auditor" in system.lower():
                return "PASS\nGrounded in Passage 1.", {
                    "input_tokens": 180,
                    "output_tokens": 10,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            return (
                "FedAvg aggregates client weights proportionally to dataset size after local SGD [Passage 1 | Page 1].",
                {
                    "input_tokens": 250,
                    "output_tokens": 45,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", TimedRagEngine)
    monkeypatch.setattr(bench_mod, "LLMEngine", TimedRagEngine)

    q04 = BENCHMARK_DATASET[3]
    res1 = service.run_inference(
        q04["query"],
        document_text=q04["document_text"],
        source_name=q04["source_name"],
        force_demo=False,
        use_verification=True,
    )
    t1 = res1["stage_timings"]
    assert res1["retrieval_meta"]["retrieval_method"] == "faiss_sentence_transformer"
    assert t1["embedder_cache_hit"] is True
    assert t1["index_cache_hit"] is False
    assert t1["query_embed_cache_hit"] is False
    assert t1["retrieval_ms"] >= 0.0
    assert t1["primary_llm_ms"] >= 0.0
    assert t1["verification_ms"] >= 0.0
    assert t1["total_latency_ms"] >= t1["retrieval_ms"]
    assert len(encode_calls) == 2  # 1 chunk encode + 1 query encode

    # Second run on same document + query reuses both _INDEX_CACHE and _QUERY_EMBED_CACHE while running real FAISS search
    res2 = service.run_inference(
        q04["query"],
        document_text=q04["document_text"],
        source_name=q04["source_name"],
        force_demo=False,
        use_verification=True,
    )
    t2 = res2["stage_timings"]
    assert res2["retrieval_meta"]["retrieval_method"] == "faiss_sentence_transformer"
    assert t2["index_cache_hit"] is True
    assert t2["query_embed_cache_hit"] is True
    assert t2["index_build_ms"] == 0.0
    assert len(encode_calls) == 2

    # Benchmark suite exports the stage timings cleanly into CSV rows
    monkeypatch.setattr(bench_mod, "BENCHMARK_DATASET", [q04])
    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=True)
    row = suite["results"][0]
    for col in (
        "adaptive_retrieval_ms",
        "adaptive_embedder_load_ms",
        "adaptive_index_build_ms",
        "adaptive_faiss_search_ms",
        "adaptive_primary_llm_ms",
        "adaptive_verification_ms",
        "adaptive_other_ms",
        "adaptive_embedder_cache_hit",
        "adaptive_index_cache_hit",
        "adaptive_query_embed_cache_hit",
    ):
        assert col in row
    assert row["adaptive_index_cache_hit"] is True
    assert row["adaptive_query_embed_cache_hit"] is True


def test_non_resume_rag_grounding_audit_prompt_compact_without_weakening_checks(monkeypatch):
    import numpy as np
    import modules.retrieval as retrieval_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    class FakeEmbedModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))

    retrieval_mod._INDEX_CACHE.clear()
    retrieval_mod._QUERY_EMBED_CACHE.clear()
    monkeypatch.setitem(retrieval_mod._EMBEDDER_CACHE, config.EMBEDDING_MODEL, FakeEmbedModel())

    audit_calls = []

    class InspectAuditEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            if system and "grounding auditor" in system.lower():
                audit_calls.append({"prompt": prompt, "system": system, "reasoning_effort": reasoning_effort})
                return "PASS\nGrounded in Passage 1.", {
                    "input_tokens": 150,
                    "output_tokens": 8,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                }
            return (
                "FedAvg aggregates client updates using weighted averaging [Passage 1 | Page 1].",
                {
                    "input_tokens": 200,
                    "output_tokens": 40,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", InspectAuditEngine)

    q04 = BENCHMARK_DATASET[3]
    res = service.run_inference(
        q04["query"],
        document_text=q04["document_text"],
        source_name=q04["source_name"],
        force_demo=False,
        use_verification=True,
    )
    assert res["final_verification_status"] == "passed"
    assert len(audit_calls) == 1
    audit_prompt = audit_calls[0]["prompt"]
    assert audit_calls[0]["reasoning_effort"] == "low"
    assert "audit" in audit_prompt.lower()
    assert "[Passage N | Page P]" in audit_prompt
    assert "Not mentioned in the uploaded document." in audit_prompt
    assert "Documented Experience Questions" not in audit_prompt
    assert "Alembic" not in audit_prompt


def test_q02_and_simple_queries_preserve_conciseness_and_essential_concept_guidance(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    q02 = BENCHMARK_DATASET[1]
    assert q02["query_id"] == "Q02"

    # Confirm unchanged rubric math for 2/4 ("fast, memory" missed) vs 4/4
    concise_missing_terms = (
        "A cache stores copies of data closer to an application so frequently requested lookups complete "
        "with lower latency instead of fetching from slower origins."
    )
    concise_complete_terms = (
        "A cache stores frequently accessed data in fast temporary memory to reduce retrieval latency. "
        "By serving repeat requests from memory, it avoids slower disk or network lookups."
    )
    assert len(concise_missing_terms) >= 120 and len(concise_complete_terms) >= 120
    info_missed = inspect_answer_quality(q02, concise_missing_terms, "live")
    info_full = inspect_answer_quality(q02, concise_complete_terms, "live")
    assert info_missed["score"] == 0.65
    assert info_missed["missed_terms"] == ["fast", "memory"]
    assert info_full["score"] == 1.0
    assert info_full["term_hits"] == 4

    captured_systems = []

    class SimplePathEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            captured_systems.append({"prompt": prompt, "tier": tier, "system": system or ""})
            return (
                "A concise standard answer covering the concept, mechanism, and benefit clearly across two sentences.",
                {
                    "input_tokens": 90,
                    "output_tokens": 30,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", SimplePathEngine)

    # Test Q02 and other representative PATH_A_SIMPLE factual / summarization queries (Q01, Q07, Q09, Q10)
    simple_queries = [
        BENCHMARK_DATASET[0]["query"],  # Q01: What is Python?
        BENCHMARK_DATASET[1]["query"],  # Q02: Summarize the purpose of a cache in two sentences.
        BENCHMARK_DATASET[6]["query"],  # Q07: What is FedAvg in machine learning?
        BENCHMARK_DATASET[8]["query"],  # Q09: What is FAISS used for?
        BENCHMARK_DATASET[9]["query"],  # Q10: Summarize what an API gateway does in simple terms.
    ]

    for query in simple_queries:
        captured_systems.clear()
        res = service.run_inference(query, force_demo=False, use_verification=True)
        assert res["path_id"] == "PATH_A_SIMPLE"
        assert res["model_used"] == config.SMALL_MODEL
        assert res["escalated"] is False
        assert len(captured_systems) == 1
        sys_prompt = captured_systems[0]["system"]
        assert "2-4 concise sentences" in sys_prompt
        assert "without omitting essential concepts" in sys_prompt
        assert "core mechanism or medium" in sys_prompt
        assert "honoring any sentence limit in the question" in sys_prompt
        # Must stay completely general — never hardcode Q02 rubric terms
        assert "fast" not in sys_prompt.lower()
        assert "memory" not in sys_prompt.lower()

    # Preserve detail-request behavior when user explicitly asks for detail
    captured_systems.clear()
    res_detail = service.run_inference(
        "Summarize the purpose of a cache in detail with examples.",
        force_demo=False,
        use_verification=False,
    )
    assert res_detail["path_id"] == "PATH_A_SIMPLE"
    assert "2-4 concise sentences" not in captured_systems[0]["system"]


def test_benchmark_captures_answers_and_respects_csv_opt_in(monkeypatch):
    import backend.benchmark as bench_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    class AnswerCaptureEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            if tier == "advanced":
                return (
                    "FIXED_ANSWER_TEXT: A cache stores frequently accessed data in fast memory to lower latency.",
                    {
                        "input_tokens": 50,
                        "output_tokens": 25,
                        "model": config.ADVANCED_MODEL,
                        "mode": "live",
                    },
                )
            return (
                "ADAPTIVE_ANSWER_TEXT: A cache stores hot items closer to compute so lookups finish with low latency.",
                {
                    "input_tokens": 60,
                    "output_tokens": 28,
                    "model": config.SMALL_MODEL,
                    "mode": "live",
                },
            )

    monkeypatch.setattr(service, "LLMEngine", AnswerCaptureEngine)
    monkeypatch.setattr(bench_mod, "LLMEngine", AnswerCaptureEngine)
    monkeypatch.setattr(bench_mod, "BENCHMARK_DATASET", [BENCHMARK_DATASET[1]])

    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=False)
    row = suite["results"][0]

    assert row["adaptive_answer"].startswith("ADAPTIVE_ANSWER_TEXT:")
    assert row["fixed_answer"].startswith("FIXED_ANSWER_TEXT:")
    assert "gsk_test_fake_key_1234567890" not in row["adaptive_answer"]
    assert "gsk_test_fake_key_1234567890" not in row["fixed_answer"]

    # Default CSV export MUST NOT include answer columns or generated answer bodies
    csv_default = benchmark_to_csv(suite["results"])
    assert "adaptive_answer_chars" in csv_default
    assert ",adaptive_answer," not in csv_default
    assert ",fixed_answer," not in csv_default
    assert "ADAPTIVE_ANSWER_TEXT:" not in csv_default
    assert "FIXED_ANSWER_TEXT:" not in csv_default

    # Opt-in CSV export includes full captured answer columns
    csv_with_answers = benchmark_to_csv(suite["results"], include_answers=True)
    assert "adaptive_answer" in csv_with_answers
    assert "fixed_answer" in csv_with_answers
    assert "ADAPTIVE_ANSWER_TEXT:" in csv_with_answers
    assert "FIXED_ANSWER_TEXT:" in csv_with_answers


def test_benchmark_answer_details_ui_visibility_and_csv_checkbox_defaults():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    rows = [
        {
            "query_id": "Q05",
            "category": "multi_step_reasoning",
            "query": "Analyze why caching improves system performance and compare its memory vs consistency trade-offs.",
            "adaptive_model": "openai/gpt-oss-120b",
            "adaptive_path": "PATH_C_COMPLEX",
            "adaptive_route": "advanced_llm → answer_verification → confidence_and_termination",
            "adaptive_latency_ms": 4100.0,
            "adaptive_input_tokens": 800,
            "adaptive_output_tokens": 900,
            "adaptive_total_tokens": 1700,
            "adaptive_cost_usd": 0.0008,
            "adaptive_confidence": 0.88,
            "adaptive_escalated": False,
            "adaptive_quality": 0.825,
            "adaptive_term_coverage": "3/4",
            "adaptive_missed_terms": "invalidation",
            "adaptive_answer_chars": 64,
            "adaptive_answer": "UI_ADAPTIVE_Q05_BODY: Caching improves latency via fast memory.",
            "adaptive_error": None,
            "fixed_model": "openai/gpt-oss-120b",
            "fixed_path": "FIXED_ADVANCED",
            "fixed_latency_ms": 5000.0,
            "fixed_input_tokens": 100,
            "fixed_output_tokens": 1200,
            "fixed_total_tokens": 1300,
            "fixed_cost_usd": 0.0012,
            "fixed_quality": 1.0,
            "fixed_term_coverage": "4/4",
            "fixed_missed_terms": "",
            "fixed_answer_chars": 70,
            "fixed_answer": "UI_FIXED_Q05_BODY: Caching reduces latency, balances stale data, invalidation, and memory.",
            "fixed_error": None,
            "mode": "live",
        }
    ]

    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.session_state["benchmark_data"] = {
        "results": rows,
        "summary": summarize_benchmark(rows, use_verification=True, force_demo=False),
    }
    at.run()
    assert not at.exception, at.exception

    # Both checkboxes default to OFF, and answer details are hidden initially
    show_cb = at.checkbox(key="show_benchmark_answer_details")
    csv_cb = at.checkbox(key="export_csv_include_answers")
    assert show_cb.value is False
    assert csv_cb.value is False
    all_md_before = "\n".join(el.value for el in at.markdown)
    assert "UI_ADAPTIVE_Q05_BODY:" not in all_md_before
    assert "UI_FIXED_Q05_BODY:" not in all_md_before

    # Toggle Show Benchmark Answer Details ON -> displays query, both answers, route/model, quality/coverage, missed terms
    show_cb.check().run()
    assert not at.exception, at.exception
    rendered_text = "\n".join(
        [el.value for el in at.markdown]
        + [el.value for el in at.caption]
        + [el.value for el in at.subheader]
    )
    assert "Analyze why caching improves system performance" in rendered_text
    assert "UI_ADAPTIVE_Q05_BODY:" in rendered_text
    assert "UI_FIXED_Q05_BODY:" in rendered_text
    assert "PATH_C_COMPLEX" in rendered_text
    assert "openai/gpt-oss-120b" in rendered_text
    assert "3/4" in rendered_text
    assert "invalidation" in rendered_text


def test_pooled_groq_client_reuse_and_key_rotation_invalidation(monkeypatch):
    import modules.llm_engine as llm_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "APP_MODE", "auto")
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_pool_key_alpha_1234567890")
    llm_mod._CLIENT_CACHE.clear()

    created = []

    class FakeGroqClient:
        def __init__(self, **kwargs):
            created.append(kwargs["api_key"])

    monkeypatch.setattr(llm_mod, "Groq", FakeGroqClient)

    e1 = LLMEngine(force_demo=False)
    e2 = LLMEngine(force_demo=False)
    assert e1.client_cache_hit is False
    assert e2.client_cache_hit is True
    assert e1.client is e2.client
    assert len(created) == 1

    # Rotating API key must invalidate and construct a new client cleanly
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_pool_key_beta_0987654321")
    e3 = LLMEngine(force_demo=False)
    assert e3.client_cache_hit is False
    assert e3.client is not e1.client
    assert len(created) == 2


def test_low_effort_applied_to_path_a_d_only_and_compact_audit_headers(monkeypatch):
    import numpy as np
    import modules.retrieval as retrieval_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    class FakeEmbedModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))

    retrieval_mod._INDEX_CACHE.clear()
    retrieval_mod._QUERY_EMBED_CACHE.clear()
    monkeypatch.setitem(retrieval_mod._EMBEDDER_CACHE, config.EMBEDDING_MODEL, FakeEmbedModel())

    efforts = []
    prompts_seen = []

    class EffortCaptureEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            efforts.append((tier, reasoning_effort, system or ""))
            prompts_seen.append(prompt)
            if system and "grounding auditor" in system.lower():
                return "PASS\nGrounded.", {"input_tokens": 100, "output_tokens": 8, "model": config.SMALL_MODEL, "mode": "live"}
            if system and "answer reviewer" in system.lower():
                return "PASS\nComplete.", {"input_tokens": 100, "output_tokens": 8, "model": config.SMALL_MODEL, "mode": "live"}
            if "21.25" in prompt:
                return "The average is 21.25.", {"input_tokens": 40, "output_tokens": 10, "model": config.SMALL_MODEL, "mode": "live"}
            if "Retrieved document passages" in prompt:
                return "FedAvg averages client weights [Passage 1 | Page 1].", {"input_tokens": 120, "output_tokens": 20, "model": config.SMALL_MODEL, "mode": "live"}
            return "Detailed explanation covering core mechanisms, trade-offs, and standard components.", {
                "input_tokens": 50,
                "output_tokens": 30,
                "model": config.ADVANCED_MODEL if tier == "advanced" else config.SMALL_MODEL,
                "mode": "live",
            }

    monkeypatch.setattr(service, "LLMEngine", EffortCaptureEngine)

    # PATH_A simple -> reasoning_effort="low"
    efforts.clear()
    service.run_inference("What is Python?", force_demo=False, use_verification=False)
    assert efforts[0][1] == "low"

    # PATH_A detail request -> reasoning_effort=None
    efforts.clear()
    service.run_inference("Explain what Python is in detail.", force_demo=False, use_verification=False)
    assert efforts[0][1] is None

    # PATH_D tool calculation -> reasoning_effort="low"
    efforts.clear()
    service.run_inference(BENCHMARK_DATASET[2]["query"], force_demo=False, use_verification=False)
    assert efforts[0][1] == "low"

    # PATH_C complex -> primary reasoning_effort=None + structured compact guide, verifier="low"
    efforts.clear()
    service.run_inference(BENCHMARK_DATASET[5]["query"], force_demo=False, use_verification=True)
    assert efforts[0][1] is None
    assert "4-6 short, high-signal sections" in efforts[0][2]
    assert efforts[1][1] == "low"

    # PATH_B non-resume audit strips redundant Score/Source metadata while keeping [Passage 1 | Page 1]
    efforts.clear()
    prompts_seen.clear()
    service.run_inference(
        BENCHMARK_DATASET[3]["query"],
        document_text=BENCHMARK_DATASET[3]["document_text"],
        source_name=BENCHMARK_DATASET[3]["source_name"],
        force_demo=False,
        use_verification=True,
    )
    assert "[Passage 1 | Page 1]" in prompts_seen[1]
    assert "Score:" not in prompts_seen[1]


def test_benchmark_exports_client_cache_and_fixed_stage_timings(monkeypatch):
    import backend.benchmark as bench_mod

    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    class QuickEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            return "Python is an interpreted high-level programming language.", {
                "input_tokens": 50,
                "output_tokens": 20,
                "model": config.ADVANCED_MODEL if tier == "advanced" else config.SMALL_MODEL,
                "mode": "live",
            }

    monkeypatch.setattr(service, "LLMEngine", QuickEngine)
    monkeypatch.setattr(bench_mod, "LLMEngine", QuickEngine)
    monkeypatch.setattr(bench_mod, "BENCHMARK_DATASET", [BENCHMARK_DATASET[0]])

    suite = run_benchmark_suite(force_demo=False, limit=1, use_verification=False)
    row = suite["results"][0]
    assert "adaptive_engine_init_ms" in row
    assert "adaptive_client_cache_hit" in row
    assert "fixed_primary_llm_ms" in row
    assert "fixed_other_ms" in row


def test_path_b_grounding_and_variant_matching_and_path_c_technical_rigor(monkeypatch):
    from backend.benchmark import _expected_term_matched

    # Safe singular/plural/possessive boundary matching without altering unrelated words or proper nouns
    assert _expected_term_matched("clients", "weighted average of client-side model weights") is True
    assert _expected_term_matched("clients", "each client's contribution is proportional") is True
    assert _expected_term_matched("clients", "clientele growth metric") is False
    assert _expected_term_matched("redis", "rely on redi cache") is False

    # Actual Q04 Adaptive-style answer with "client-side" and "each client's" scores 3/4 cleanly (only "sgd" missed)
    q04 = BENCHMARK_DATASET[3]
    q04_adaptive_like = (
        "FedAvg aggregates updates by computing a weighted average of the client-side model weights, "
        "where each client's contribution is weighted proportionally to the size of its local dataset "
        "[Passage 1 | Page 1]."
    )
    info_q04 = inspect_answer_quality(q04, q04_adaptive_like, "live")
    assert info_q04["score"] == 0.825
    assert info_q04["term_hits"] == 3
    assert info_q04["missed_terms"] == ["sgd"]

    # Verify PATH_B and PATH_C prompts stay general (no hardcoded benchmark terms) while enforcing technical rigor
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    import numpy as np
    import modules.retrieval as retrieval_mod

    class FakeEmbedModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))

    retrieval_mod._INDEX_CACHE.clear()
    retrieval_mod._QUERY_EMBED_CACHE.clear()
    monkeypatch.setitem(retrieval_mod._EMBEDDER_CACHE, config.EMBEDDING_MODEL, FakeEmbedModel())

    seen_systems = {}

    class InspectSystemEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            if system and ("grounding auditor" in system.lower() or "answer reviewer" in system.lower()):
                return "PASS\nVerified.", {"input_tokens": 80, "output_tokens": 8, "model": config.SMALL_MODEL, "mode": "live"}
            seen_systems[tier] = system or ""
            if "Retrieved document passages" in prompt:
                return (
                    "FedAvg runs local SGD epochs on sampled clients and aggregates weights via a weighted average "
                    "proportional to dataset size [Passage 1 | Page 1].",
                    {"input_tokens": 180, "output_tokens": 35, "model": config.SMALL_MODEL, "mode": "live"},
                )
            return (
                "Architecture comparing discrete windows, rolling-boundary windows, and token-based smoothing with "
                "atomic execution, strict vs eventual CRDT trade-offs, hot-key sharding, clock drift, and outage fallbacks.",
                {"input_tokens": 120, "output_tokens": 160, "model": config.ADVANCED_MODEL, "mode": "live"},
            )

    monkeypatch.setattr(service, "LLMEngine", InspectSystemEngine)

    res_b = service.run_inference(
        q04["query"],
        document_text=q04["document_text"],
        source_name=q04["source_name"],
        force_demo=False,
        use_verification=True,
    )
    assert res_b["path_id"] == "PATH_B_KNOWLEDGE"
    b_sys = seen_systems["small"].lower()
    assert "prerequisite local step" in b_sys
    assert "[passage n | page p]" in b_sys
    assert "sgd" not in b_sys
    assert "fedavg" not in b_sys

    q06 = BENCHMARK_DATASET[5]
    res_c = service.run_inference(q06["query"], force_demo=False, use_verification=True)
    assert res_c["path_id"] == "PATH_C_COMPLEX"
    c_sys = seen_systems["advanced"].lower()
    assert "when each is appropriate" in c_sys
    assert "never claiming arbitrary crdt merges guarantee strict global bounds" in c_sys
    assert "hot-key/partition skew" in c_sys
    assert "clock drift" in c_sys
    assert "replication latency" in c_sys
    assert "sliding" not in c_sys
    assert "redis" not in c_sys


def test_path_c_flagged_recovery_policy_bounded_and_evidence_gated(monkeypatch):
    monkeypatch.setattr(config, "refresh_if_env_changed", lambda: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test_fake_key_1234567890")
    monkeypatch.setattr(config, "APP_MODE", "auto")

    assert service._parse_verifier_verdict("PASS (no red flags)\nComplete and coherent.") == "passed"
    assert service._parse_verifier_verdict("**FLAG**\nOmits consistency comparison.") == "flagged"

    # Case 1: Actionable omission triggers 1 bounded small-tier repair + evidence-gated re-verification (never calls advanced twice)
    q05 = BENCHMARK_DATASET[4]
    call_log = []
    initial_draft = (
        "Caching improves system performance by serving repeated reads from fast memory instead of slow backing storage, "
        "which reduces end-to-end read latency and offloads origin databases under heavy read traffic. "
        "Larger caches increase hit rates at higher memory footprint."
    )
    repaired_draft = (
        initial_draft
        + " However, larger or longer-lived caches raise the risk of stale reads, requiring explicit cache invalidation, "
        "write-through updates, or bounded TTL expiration to balance memory usage against strong consistency."
    )

    class RecoveringEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            call_log.append((tier, system or "", prompt))
            if tier == "advanced":
                return initial_draft, {"input_tokens": 120, "output_tokens": 90, "model": config.ADVANCED_MODEL, "mode": "live"}
            if "strict answer reviewer" in (system or "").lower():
                if len(call_log) == 2:
                    return "FLAG\nOmits cache invalidation and memory-vs-consistency staleness trade-offs.", {
                        "input_tokens": 80, "output_tokens": 16, "model": config.SMALL_MODEL, "mode": "live",
                    }
                return "PASS\nNow explains cache invalidation, TTL staleness, and memory vs consistency trade-offs.", {
                    "input_tokens": 100, "output_tokens": 15, "model": config.SMALL_MODEL, "mode": "live",
                }
            # Targeted correction on small tier
            return repaired_draft, {"input_tokens": 110, "output_tokens": 60, "model": config.SMALL_MODEL, "mode": "live"}

    monkeypatch.setattr(service, "LLMEngine", RecoveringEngine)
    res_ok = service.run_inference(q05["query"], force_demo=False, use_verification=True)

    assert [t for t, _, _ in call_log] == ["advanced", "small", "small", "small"]
    assert res_ok["final_verification_status"] == "passed"
    assert res_ok["confidence"] == 0.88
    assert res_ok["escalated"] is False
    assert "invalidation" in res_ok["answer"].lower()
    assert res_ok["model_call_roles"] == [
        {"role": "answer", "model": config.ADVANCED_MODEL},
        {"role": "verification", "model": config.SMALL_MODEL},
        {"role": "targeted_correction", "model": config.SMALL_MODEL},
        {"role": "re_verification", "model": config.SMALL_MODEL},
    ]

    # Case 2: If re-verification still flags (or repair fails verification), status MUST stay flagged without evidence
    call_log.clear()

    class StillFlaggedEngine(LLMEngine):
        def generate(self, prompt, tier="small", system=None, image_data_url=None, reasoning_effort=None, **kwargs):
            call_log.append((tier, system or ""))
            if tier == "advanced":
                return initial_draft, {"input_tokens": 120, "output_tokens": 90, "model": config.ADVANCED_MODEL, "mode": "live"}
            if "strict answer reviewer" in (system or "").lower():
                return "FLAG\nContradiction remains unresolved in write-behind section.", {
                    "input_tokens": 80, "output_tokens": 14, "model": config.SMALL_MODEL, "mode": "live",
                }
            return repaired_draft, {"input_tokens": 110, "output_tokens": 60, "model": config.SMALL_MODEL, "mode": "live"}

    monkeypatch.setattr(service, "LLMEngine", StillFlaggedEngine)
    res_flagged = service.run_inference(q05["query"], force_demo=False, use_verification=True)

    assert [t for t, _ in call_log].count("advanced") == 1
    assert len(call_log) == 4  # Bounded to 1 correction + 1 re-verification
    assert res_flagged["final_verification_status"] == "flagged"
    assert res_flagged["confidence"] == 0.68
    assert res_flagged["escalated"] is False
    assert res_flagged["answer"] == initial_draft
    assert res_flagged["warnings"]


def test_csv_export_and_dashboard_summary_aggregation_consistency():
    import csv
    import io
    from backend.benchmark import benchmark_to_csv

    # Reproduce the exact 6 quality values from the reported run ([0.825, 1.0, 1.0, 1.0, 0.825, 1.0])
    # whose arithmetic mean is 5.65 / 6 = 0.941666... -> 0.9417 (vs fixed 5.30 / 6 = 0.8833).
    a_quals = [0.825, 1.0, 1.0, 1.0, 0.825, 1.0]
    f_quals = [0.825, 0.825, 1.0, 0.825, 1.0, 0.825]
    a_lats = [1376.81, 616.44, 717.86, 1640.89, 3686.23, 5528.11]
    f_lats = [798.46, 815.53, 818.91, 611.02, 3378.36, 9628.08]
    a_toks = [276, 242, 253, 1118, 2285, 3246]
    f_toks = [258, 193, 203, 430, 1546, 2995]
    a_costs = [0.00001674, 0.00001378, 0.00001628, 0.00006382, 0.00122113, 0.00200494]
    f_costs = [0.00018522, 0.00013227, 0.00013937, 0.00028630, 0.00120054, 0.00234465]

    rows = []
    for i in range(6):
        rows.append({
            "query_id": f"Q0{i + 1}",
            "adaptive_latency_ms": a_lats[i],
            "fixed_latency_ms": f_lats[i],
            "adaptive_total_tokens": a_toks[i],
            "fixed_total_tokens": f_toks[i],
            "adaptive_cost_usd": a_costs[i],
            "fixed_cost_usd": f_costs[i],
            "adaptive_quality": a_quals[i],
            "fixed_quality": f_quals[i],
            "adaptive_escalated": False,
            "adaptive_verification_status": "flagged" if i == 4 else "passed",
            "adaptive_verification_note": "Verified.",
            "adaptive_error": None,
            "fixed_error": None,
        })

    summary = summarize_benchmark(rows, use_verification=True, force_demo=False)
    csv_text = benchmark_to_csv(rows, include_answers=False)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))

    assert len(parsed) == 6
    assert summary["total_queries"] == len(parsed) == 6

    csv_avg_a_q = round(sum(float(r["adaptive_quality"]) for r in parsed) / len(parsed), 4)
    csv_avg_f_q = round(sum(float(r["fixed_quality"]) for r in parsed) / len(parsed), 4)
    csv_avg_a_lat = round(sum(float(r["adaptive_latency_ms"]) for r in parsed) / len(parsed), 2)
    csv_a_tok = sum(int(r["adaptive_total_tokens"]) for r in parsed)
    csv_f_tok = sum(int(r["fixed_total_tokens"]) for r in parsed)
    csv_a_cost = round(sum(float(r["adaptive_cost_usd"]) for r in parsed), 8)

    assert summary["adaptive"]["avg_quality"] == csv_avg_a_q == 0.9417
    assert summary["fixed"]["avg_quality"] == csv_avg_f_q == 0.8833
    assert summary["adaptive"]["avg_latency_ms"] == csv_avg_a_lat == 2261.06
    assert summary["adaptive"]["total_tokens"] == csv_a_tok == 7420
    assert summary["fixed"]["total_tokens"] == csv_f_tok == 5625
    assert summary["adaptive"]["total_estimated_cost_usd"] == csv_a_cost == 0.00333669


def test_path_c_stale_state_handling_prompt_and_q05_scoring_invariance():
    q05 = BENCHMARK_DATASET[4]
    q06 = BENCHMARK_DATASET[5]

    prompt_q05 = service._build_system_prompt(
        path_id="PATH_C_COMPLEX",
        query=q05["query"],
        source_name="",
        retrieved_context="",
        tool_result=None,
    ).lower()
    assert "passive expiration/eviction versus active write-driven updates or purging where relevant" in prompt_q05
    # Must not hardcode benchmark-specific terms for Q05/Q06
    assert "invalidation" not in prompt_q05
    assert "redis" not in prompt_q05
    assert "sliding" not in prompt_q05
    assert "token bucket" not in prompt_q05

    # Existing Q06 distributed rate-limiter requirements stay intact
    prompt_q06 = service._build_system_prompt(
        path_id="PATH_C_COMPLEX",
        query=q06["query"],
        source_name="",
        retrieved_context="",
        tool_result=None,
    ).lower()
    assert "when each is appropriate" in prompt_q06
    assert "never claiming arbitrary crdt merges guarantee strict global bounds" in prompt_q06
    assert "hot-key/partition skew" in prompt_q06
    assert "clock drift" in prompt_q06
    assert "replication latency" in prompt_q06

    # Q05 expected_terms and scoring formula remain unchanged (0.825 without 'invalidation', 1.0 with all 4)
    assert q05["expected_terms"] == ["latency", "stale", "invalidation", "memory"]

    ans_without_invalidation = (
        "Caching improves read latency by serving hot entries from memory, while larger resident sets increase stale read risk "
        "until TTL expiration or write-through eviction refreshes consistency guarantees."
    )
    info_partial = inspect_answer_quality(q05, ans_without_invalidation, "live")
    assert info_partial["score"] == 0.825
    assert info_partial["term_hits"] == 3
    assert info_partial["missed_terms"] == ["invalidation"]

    ans_complete = ans_without_invalidation + " Active cache invalidation clears stale keys on mutation."
    info_full = inspect_answer_quality(q05, ans_complete, "live")
    assert info_full["score"] == 1.0
    assert info_full["term_hits"] == 4
    assert info_full["missed_terms"] == []










