import csv
import io
import json
import math
import re
import statistics
import time
import uuid
from typing import Any, Dict, List, Optional
from backend import config
from backend.metrics import estimate_cost
from modules.llm_engine import ConfigurationError, LLMEngine, LLMProviderError

REFERENCE_FEDERATED_DOC = (
    "[Page 1] Federated Learning (FL) enables decentralized devices to collaboratively train a shared "
    "machine learning model while keeping raw training data local. FedAvg (McMahan et al., 2017) "
    "performs multiple local SGD epochs on sampled clients and aggregates client weights via a weighted "
    "average proportional to each client's dataset size.\n\n"
    "[Page 2] On non-IID (heterogeneous) client data, FedAvg suffers from client drift, slowing "
    "convergence. FedProx adds a proximal regularization term (mu/2)||w - w_t||^2 to each client's "
    "local objective to stabilize updates under statistical and systems heterogeneity.\n\n"
    "[Page 3] Communication bottlenecks in FL are commonly mitigated through client subsampling, "
    "gradient compression, quantization, and periodic averaging rather than per-step synchronization."
)

BENCHMARK_DATASET: List[Dict[str, Any]] = [
    # First 6 queries cover all 6 benchmark categories (for quick 6-query stratified runs)
    {
        "query_id": "Q01",
        "category": "simple_factual",
        "query": "What is Python?",
        "expected_terms": ["programming", "language", "interpreted", "high-level"],
    },
    {
        "query_id": "Q02",
        "category": "summarization",
        "query": "Summarize the purpose of a cache in two sentences.",
        "expected_terms": ["fast", "memory", "latency", "frequently"],
    },
    {
        "query_id": "Q03",
        "category": "math_calculation",
        "query": "Calculate the average of 12, 18, 25 and 30.",
        "expected_number": 21.25,
        "expected_terms": ["21.25"],
    },
    {
        "query_id": "Q04",
        "category": "document_qa",
        "query": "According to the document, how does FedAvg aggregate client updates?",
        "document_text": REFERENCE_FEDERATED_DOC,
        "source_name": "federated_learning_notes.pdf",
        "expected_terms": ["weighted average", "dataset", "sgd", "clients"],
    },
    {
        "query_id": "Q05",
        "category": "multi_step_reasoning",
        "query": "Analyze why caching improves system performance and compare its memory vs consistency trade-offs.",
        "expected_terms": ["latency", "stale", "invalidation", "memory"],
    },
    {
        "query_id": "Q06",
        "category": "complex_technical",
        "query": "Design a fault-tolerant distributed rate limiter architecture and analyze its scalability bottlenecks.",
        "expected_terms": ["redis", "token bucket", "sliding", "latency"],
    },
    # Remaining 14 queries across all 6 categories (20 total)
    {
        "query_id": "Q07",
        "category": "simple_factual",
        "query": "What is FedAvg in machine learning?",
        "expected_terms": ["federated", "averaging", "clients", "weights"],
    },
    {
        "query_id": "Q08",
        "category": "simple_factual",
        "query": "What does HTTP status code 404 mean?",
        "expected_terms": ["not found", "server", "resource"],
    },
    {
        "query_id": "Q09",
        "category": "simple_factual",
        "query": "What is FAISS used for?",
        "expected_terms": ["similarity", "vector", "search", "nearest"],
    },
    {
        "query_id": "Q10",
        "category": "summarization",
        "query": "Summarize what an API gateway does in simple terms.",
        "expected_terms": ["request", "routing", "clients", "backend"],
    },
    {
        "query_id": "Q11",
        "category": "summarization",
        "query": "Summarize the difference between supervised and unsupervised learning briefly.",
        "expected_terms": ["labeled", "unlabeled", "patterns", "training"],
    },
    {
        "query_id": "Q12",
        "category": "math_calculation",
        "query": "Compute the sum of 145, 255, and 600.",
        "expected_number": 1000,
        "expected_terms": ["1000", "1,000"],
    },
    {
        "query_id": "Q13",
        "category": "math_calculation",
        "query": "Calculate the median of 4, 9, 15, 22, and 35.",
        "expected_number": 15,
        "expected_terms": ["15"],
    },
    {
        "query_id": "Q14",
        "category": "math_calculation",
        "query": "What percentage is 45 out of 180? Calculate it.",
        "expected_number": 25,
        "expected_terms": ["25"],
    },
    {
        "query_id": "Q15",
        "category": "document_qa",
        "query": "Based on the uploaded document, how does FedProx address non-IID data?",
        "document_text": REFERENCE_FEDERATED_DOC,
        "source_name": "federated_learning_notes.pdf",
        "expected_terms": ["proximal", "drift", "heterogeneity", "objective"],
    },
    {
        "query_id": "Q16",
        "category": "document_qa",
        "query": "From the document, list methods used to reduce communication bottlenecks in FL.",
        "document_text": REFERENCE_FEDERATED_DOC,
        "source_name": "federated_learning_notes.pdf",
        "expected_terms": ["subsampling", "compression", "quantization", "periodic"],
    },
    {
        "query_id": "Q17",
        "category": "multi_step_reasoning",
        "query": "Compare adaptive LLM routing against always calling a large model step by step across cost, latency, and accuracy.",
        "expected_terms": ["cost", "latency", "accuracy", "escalation"],
    },
    {
        "query_id": "Q18",
        "category": "multi_step_reasoning",
        "query": "Evaluate when BM25 lexical search outperforms dense vector embeddings and why hybrid retrieval can help.",
        "expected_terms": ["exact", "keyword", "semantic", "hybrid"],
    },
    {
        "query_id": "Q19",
        "category": "complex_technical",
        "query": "Explain why gradient clipping stabilizes RNN training and contrast it with layer normalization.",
        "expected_terms": ["exploding", "norm", "normalization", "variance"],
    },
    {
        "query_id": "Q20",
        "category": "complex_technical",
        "query": "Analyze the architecture trade-offs between IVF-PQ and HNSW indexes in FAISS for million-scale vector search.",
        "expected_terms": ["memory", "recall", "latency", "graph"],
    },
]

QUALITY_METHODOLOGY = (
    "Automated Quality Rubric (0.0–1.0, heuristic — not human expert evaluation), applied identically "
    "to both Adaptive and Fixed answers: for math queries, awards 0.75 for exact numeric match plus "
    "0.25 for concise explanation; for non-math queries, combines expected-concept coverage (0.70) "
    "with non-empty substantive completeness (0.30). Limitation: exact expected-term substring checks "
    "can penalize valid synonyms, hyphenation variants (e.g., 'high level' vs 'high-level'), or "
    "valid alternative architectures that omit specific sample terms."
)


def _expected_term_matched(term: str, answer_lower: str) -> bool:
    """Match an expected concept literally or via safe plural/possessive singular boundary (e.g. clients <-> client/client-side)."""
    t = (term or "").lower().strip()
    if not t:
        return False
    if t in answer_lower:
        return True
    # Safe morphological inflection for regular plural alphabetic nouns (>= 6 chars, excluding -ss/-is/-us/-as/-os).
    if t.isalpha() and len(t) >= 6 and t.endswith("s") and not t.endswith(("ss", "is", "us", "as", "os")):
        stem = t[:-1]
        if re.search(rf"\b{re.escape(stem)}(?:'?s)?\b", answer_lower):
            return True
    return False


def inspect_answer_quality(item: Dict[str, Any], answer: str, mode: str) -> Dict[str, Any]:
    """Return the exact deterministic rubric score alongside matched/missed expected terms."""
    expected_terms = item.get("expected_terms") or []
    if mode == "error" or not answer or not answer.strip():
        return {
            "score": 0.0,
            "matched_terms": [],
            "missed_terms": list(expected_terms),
            "term_hits": 0,
            "term_total": len(expected_terms),
            "answer_chars": 0,
        }

    text = answer.strip()
    lower = text.lower()
    matched_terms = [t for t in expected_terms if _expected_term_matched(t, lower)]
    missed_terms = [t for t in expected_terms if not _expected_term_matched(t, lower)]

    if item.get("category") == "math_calculation" and "expected_number" in item:
        num = item["expected_number"]
        variants = [str(num), f"{num:g}"]
        if isinstance(num, int) and num >= 1000:
            variants.append(f"{num:,}")
        matched_num = any(v in text for v in variants)
        completeness = 0.25 if len(text) >= 12 else 0.1
        score = round((0.75 if matched_num else 0.15) + completeness, 3)
        return {
            "score": score,
            "matched_terms": matched_terms if matched_terms else ([str(num)] if matched_num else []),
            "missed_terms": missed_terms,
            "term_hits": 1 if matched_num else 0,
            "term_total": max(1, len(expected_terms)),
            "answer_chars": len(text),
        }

    if expected_terms:
        coverage = len(matched_terms) / len(expected_terms)
    else:
        coverage = 0.5

    refusal_markers = ("i don't know", "cannot verify", "no retrieved passages", "configuration error")
    if any(m in lower for m in refusal_markers):
        completeness = 0.05
    elif len(text) >= 120:
        completeness = 0.30
    elif len(text) >= 40:
        completeness = 0.20
    else:
        completeness = 0.10

    score = round(min(1.0, 0.70 * coverage + completeness), 3)
    return {
        "score": score,
        "matched_terms": matched_terms,
        "missed_terms": missed_terms,
        "term_hits": len(matched_terms),
        "term_total": len(expected_terms),
        "answer_chars": len(text),
    }


def evaluate_answer_quality(item: Dict[str, Any], answer: str, mode: str) -> float:
    """Transparent deterministic quality rubric (0.0-1.0) independent of latency."""
    return inspect_answer_quality(item, answer, mode)["score"]


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    if len(values) < 5:
        return round(max(values), 2)
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[int(idx)], 2)
    frac = idx - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 2)


def run_fixed_baseline_case(
    item: Dict[str, Any],
    force_demo: bool = False,
    engine: Optional[LLMEngine] = None,
) -> Dict[str, Any]:
    """Fixed baseline mode: every query executes directly on ADVANCED_MODEL (GPT-OSS 120B)."""
    start = time.perf_counter()
    request_id = f"fix_{uuid.uuid4().hex[:10]}"
    eng = engine if engine is not None else LLMEngine(force_demo=force_demo)
    eng.ensure_ready()

    query = item["query"]
    doc_text = item.get("document_text")
    prompt = query if not doc_text else f"{query}\n\nReference document:\n{doc_text}"
    error_msg = None

    t_llm = time.perf_counter()
    try:
        answer, usage = eng.generate(
            prompt,
            tier="advanced",
            system="You are a helpful, accurate assistant. Answer clearly and concisely.",
        )
    except ConfigurationError:
        raise
    except (LLMProviderError, Exception) as exc:
        error_msg = str(exc)
        answer = error_msg
        usage = {"input_tokens": 0, "output_tokens": 0, "model": "provider-error", "mode": "error"}
    primary_llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    other_ms = round(max(0.0, latency_ms - primary_llm_ms), 2)
    cost = round(estimate_cost("advanced", usage["input_tokens"], usage["output_tokens"]), 8)
    quality_info = inspect_answer_quality(item, answer, usage["mode"])

    return {
        "request_id": request_id,
        "query_id": item["query_id"],
        "category": item["category"],
        "query": query,
        "selected_model": usage["model"],
        "execution_path": "FIXED_ADVANCED",
        "latency_ms": latency_ms,
        "primary_llm_ms": primary_llm_ms,
        "other_ms": other_ms,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["input_tokens"] + usage["output_tokens"],
        "estimated_cost_usd": cost,
        "escalated": False,
        "quality_score": quality_info["score"],
        "quality_details": quality_info,
        "answer": answer,
        "mode": usage["mode"],
        "error": error_msg,
    }


def summarize_benchmark(rows: List[Dict[str, Any]], use_verification: bool = True, force_demo: bool = False) -> Dict[str, Any]:
    """Compute aggregate latency, token, cost, quality, and escalation metrics."""
    if not rows:
        return {}

    a_lat = [r["adaptive_latency_ms"] for r in rows]
    f_lat = [r["fixed_latency_ms"] for r in rows]
    a_tok = [r["adaptive_total_tokens"] for r in rows]
    f_tok = [r["fixed_total_tokens"] for r in rows]
    a_cost = sum(r["adaptive_cost_usd"] for r in rows)
    f_cost = sum(r["fixed_cost_usd"] for r in rows)
    a_qual = [r["adaptive_quality"] for r in rows]
    f_qual = [r["fixed_quality"] for r in rows]

    avg_a_lat = sum(a_lat) / len(a_lat)
    avg_f_lat = sum(f_lat) / len(f_lat)
    avg_lat_diff_ms = avg_f_lat - avg_a_lat
    lat_improvement_pct = (avg_lat_diff_ms / avg_f_lat * 100.0) if avg_f_lat > 0 else 0.0
    if abs(round(lat_improvement_pct, 2)) < 0.01:
        lat_direction = "equal"
        lat_summary = "0.00% difference vs fixed"
    elif lat_improvement_pct > 0:
        lat_direction = "faster"
        lat_summary = f"{abs(lat_improvement_pct):.2f}% faster than fixed"
    else:
        lat_direction = "slower"
        lat_summary = f"{abs(lat_improvement_pct):.2f}% slower than fixed"

    cost_reduction_pct = ((f_cost - a_cost) / f_cost * 100.0) if f_cost > 0 else 0.0
    if abs(round(cost_reduction_pct, 2)) < 0.01:
        cost_direction = "equal"
        cost_summary = "0.00% difference vs fixed"
    elif cost_reduction_pct > 0:
        cost_direction = "lower"
        cost_summary = f"{abs(cost_reduction_pct):.2f}% lower than fixed"
    else:
        cost_direction = "higher"
        cost_summary = f"{abs(cost_reduction_pct):.2f}% higher than fixed"

    a_total_tok = int(sum(a_tok))
    f_total_tok = int(sum(f_tok))
    token_diff = a_total_tok - f_total_tok
    token_delta_pct = ((token_diff / f_total_tok) * 100.0) if f_total_tok > 0 else 0.0

    avg_a_q = sum(a_qual) / len(a_qual)
    avg_f_q = sum(f_qual) / len(f_qual)
    qual_delta_pct = ((avg_a_q - avg_f_q) / avg_f_q * 100.0) if avg_f_q > 0 else 0.0

    escalations = sum(1 for r in rows if r["adaptive_escalated"])
    adaptive_failures = sum(1 for r in rows if r.get("adaptive_error"))
    fixed_failures = sum(1 for r in rows if r.get("fixed_error"))
    failures = sum(1 for r in rows if r.get("adaptive_error") or r.get("fixed_error"))
    low_conf_advanced_no_esc = sum(
        1
        for r in rows
        if not r["adaptive_escalated"]
        and r.get("adaptive_confidence") is not None
        and r["adaptive_confidence"] < config.CONFIDENCE_THRESHOLD
        and r.get("adaptive_model") == config.ADVANCED_MODEL
    )

    return {
        "total_queries": len(rows),
        "mode": "demo" if force_demo else "live",
        "adaptive": {
            "avg_latency_ms": round(avg_a_lat, 2),
            "median_latency_ms": round(statistics.median(a_lat), 2),
            "p95_latency_ms": _percentile(a_lat, 95),
            "total_tokens": a_total_tok,
            "avg_tokens": round(sum(a_tok) / len(a_tok), 1),
            "total_estimated_cost_usd": round(a_cost, 8),
            "avg_quality": round(avg_a_q, 4),
            "escalation_rate_pct": round(escalations / len(rows) * 100.0, 1),
            "escalation_count": escalations,
            "failure_count": adaptive_failures,
        },
        "fixed": {
            "avg_latency_ms": round(avg_f_lat, 2),
            "median_latency_ms": round(statistics.median(f_lat), 2),
            "p95_latency_ms": _percentile(f_lat, 95),
            "total_tokens": f_total_tok,
            "avg_tokens": round(sum(f_tok) / len(f_tok), 1),
            "total_estimated_cost_usd": round(f_cost, 8),
            "avg_quality": round(avg_f_q, 4),
            "escalation_rate_pct": 0.0,
            "failure_count": fixed_failures,
        },
        "comparison": {
            "latency_improvement_pct": round(lat_improvement_pct, 2),
            "latency_direction": lat_direction,
            "latency_summary": lat_summary,
            "avg_latency_diff_ms": round(avg_lat_diff_ms, 2),
            "cost_reduction_pct": round(cost_reduction_pct, 2),
            "cost_direction": cost_direction,
            "cost_summary": cost_summary,
            "token_diff": token_diff,
            "token_delta_pct": round(token_delta_pct, 2),
            "quality_delta_pct": round(qual_delta_pct, 2),
            "failure_count": failures,
            "adaptive_failures": adaptive_failures,
            "fixed_failures": fixed_failures,
            "low_conf_advanced_no_escalation_count": low_conf_advanced_no_esc,
        },
        "quality_methodology": QUALITY_METHODOLOGY,
        "cost_disclaimer": (
            "Estimated USD costs are calculated from configured per-token rates in backend/config.py "
            "(illustrative rates, not actual Groq billing statements). Adaptive routing can use more total "
            "tokens (reasoning tokens + verification + RAG grounding prompts) while keeping USD cost lower "
            "because the small model ($0.05/$0.08 per 1M) is ~10x cheaper than the advanced model ($0.59/$0.79 per 1M)."
        ),
        "notes": {
            "advanced_low_confidence_policy": (
                "Queries routed directly to ADVANCED_MODEL (GPT-OSS 120B) never escalate again when confidence "
                "drops below threshold because they already executed on the highest model tier."
            ),
            "fixed_vs_adaptive_prompt_policy": (
                "Fixed baseline executes a single ADVANCED_MODEL call with a uniform concise system prompt "
                "('You are a helpful, accurate assistant. Answer clearly and concisely.') and no RAG/tool/verification calls. "
                "Adaptive NeuroRoute uses path-specific system prompts (2-4 sentences for simple PATH_A_SIMPLE, "
                "evidence-and-citation grounding for PATH_B_KNOWLEDGE, structured concise analysis for PATH_C_COMPLEX, "
                "and deterministic tool reporting for PATH_D_TOOL)."
            ),
            "verification_overhead_policy": (
                "When use_verification=True, PATH_A_SIMPLE uses a zero-LLM structural check; PATH_D_TOOL uses deterministic "
                "tool matching; PATH_B_KNOWLEDGE runs deterministic grounding plus a low-effort small-tier audit; "
                "and PATH_C_COMPLEX runs a low-effort small-tier review using a head+tail answer preview."
            ),
        },
        "config_snapshot": {
            "small_model": config.SMALL_MODEL,
            "advanced_model": config.ADVANCED_MODEL,
            "confidence_threshold": config.CONFIDENCE_THRESHOLD,
            "use_verification": use_verification,
            "pricing_usd_per_1m": config.MODEL_PRICING,
        },
    }


def run_benchmark_suite(
    force_demo: bool = False,
    limit: Optional[int] = None,
    use_verification: bool = True,
) -> Dict[str, Any]:
    """Run the Fixed vs Adaptive benchmark across the evaluation dataset."""
    from backend.service import run_inference

    config.refresh_if_env_changed()
    engine = LLMEngine(force_demo=force_demo)
    engine.ensure_ready()

    items = BENCHMARK_DATASET[:limit] if limit else BENCHMARK_DATASET
    if any(it.get("document_text") for it in items):
        try:
            import modules.retrieval as retrieval_mod

            if retrieval_mod.embed_texts is retrieval_mod._DEFAULT_EMBED_TEXTS:
                retrieval_mod._get_embedder()
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []

    for item in items:
        adaptive = run_inference(
            item["query"],
            document_text=item.get("document_text"),
            source_name=item.get("source_name", "reference_doc.pdf"),
            force_demo=force_demo,
            use_verification=use_verification,
        )
        fixed = run_fixed_baseline_case(item, force_demo=force_demo, engine=engine)

        a_tokens = adaptive["input_tokens"] + adaptive["output_tokens"]
        a_q_info = inspect_answer_quality(item, adaptive["answer"], adaptive["mode"])
        f_q_info = fixed.get("quality_details") or inspect_answer_quality(item, "", fixed.get("mode", "live"))
        row_mode = "error" if (adaptive.get("mode") == "error" or fixed.get("mode") == "error") else adaptive["mode"]

        retrieval_meta = adaptive.get("retrieval_meta") or {}
        stage_timings = adaptive.get("stage_timings") or {}
        retrieved_chunks = adaptive.get("retrieved_chunks") or []
        retrieval_method = retrieval_meta.get("retrieval_method") or retrieval_meta.get("method") or "none"
        retrieved_chunk_count = int(retrieval_meta.get("selected_chunks") or len(retrieved_chunks))
        total_chunk_count = int(retrieval_meta.get("total_chunks") or 0)
        model_call_roles = "; ".join(
            f"{entry.get('role', 'call')}:{entry.get('model', '')}"
            for entry in (adaptive.get("model_call_roles") or [])
        )

        rows.append({
            "query_id": item["query_id"],
            "category": item["category"],
            "query": item["query"],
            "adaptive_request_id": adaptive.get("request_id"),
            "fixed_request_id": fixed.get("request_id"),
            "adaptive_model": adaptive["model_used"],
            "adaptive_models_called": ", ".join(adaptive.get("models_actually_called") or []),
            "adaptive_model_call_roles": model_call_roles,
            "adaptive_path": adaptive["path_id"],
            "adaptive_route": " → ".join(adaptive["route"]),
            "adaptive_retrieval_method": retrieval_method,
            "adaptive_retrieved_chunks": retrieved_chunk_count,
            "adaptive_total_chunks": total_chunk_count,
            "adaptive_embedding_model": retrieval_meta.get("embedding_model") or "",
            "adaptive_retrieval_index_id": retrieval_meta.get("index_id") or "",
            "adaptive_retrieval_source": retrieval_meta.get("source_name") or "",
            "adaptive_verification_status": adaptive.get("final_verification_status", "not_run"),
            "adaptive_verification_note": adaptive.get("verification_note") or "",
            "adaptive_latency_ms": adaptive["latency_ms"],
            "adaptive_engine_init_ms": stage_timings.get("engine_init_ms", 0.0),
            "adaptive_client_cache_hit": stage_timings.get("llm_client_cache_hit", False),
            "adaptive_retrieval_ms": stage_timings.get("retrieval_ms", 0.0),
            "adaptive_embedder_load_ms": stage_timings.get("embedder_load_ms", 0.0),
            "adaptive_index_build_ms": stage_timings.get("index_build_ms", 0.0),
            "adaptive_faiss_search_ms": stage_timings.get("faiss_search_ms", 0.0),
            "adaptive_primary_llm_ms": stage_timings.get("primary_llm_ms", 0.0),
            "adaptive_verification_ms": stage_timings.get("verification_ms", 0.0),
            "adaptive_other_ms": stage_timings.get("other_ms", 0.0),
            "adaptive_embedder_cache_hit": stage_timings.get("embedder_cache_hit", False),
            "adaptive_index_cache_hit": stage_timings.get("index_cache_hit", False),
            "adaptive_query_embed_cache_hit": stage_timings.get("query_embed_cache_hit", False),
            "adaptive_input_tokens": adaptive["input_tokens"],
            "adaptive_output_tokens": adaptive["output_tokens"],
            "adaptive_total_tokens": a_tokens,
            "adaptive_cost_usd": adaptive["estimated_cost_usd"],
            "adaptive_confidence": adaptive["confidence"],
            "adaptive_escalated": adaptive["escalated"],
            "adaptive_escalation_reason": adaptive.get("escalation_reason") or "",
            "adaptive_termination_reason": adaptive.get("termination_reason") or "",
            "adaptive_quality": a_q_info["score"],
            "adaptive_term_coverage": f"{a_q_info['term_hits']}/{a_q_info['term_total']}",
            "adaptive_missed_terms": ", ".join(a_q_info["missed_terms"]),
            "adaptive_answer_chars": a_q_info["answer_chars"],
            "adaptive_answer": adaptive.get("answer") or "",
            "adaptive_error": adaptive.get("error"),
            "fixed_model": fixed["selected_model"],
            "fixed_path": fixed["execution_path"],
            "fixed_latency_ms": fixed["latency_ms"],
            "fixed_primary_llm_ms": fixed.get("primary_llm_ms", 0.0),
            "fixed_other_ms": fixed.get("other_ms", 0.0),
            "fixed_input_tokens": fixed["input_tokens"],
            "fixed_output_tokens": fixed["output_tokens"],
            "fixed_total_tokens": fixed["total_tokens"],
            "fixed_cost_usd": fixed["estimated_cost_usd"],
            "fixed_quality": fixed["quality_score"],
            "fixed_term_coverage": f"{f_q_info['term_hits']}/{f_q_info['term_total']}",
            "fixed_missed_terms": ", ".join(f_q_info["missed_terms"]),
            "fixed_answer_chars": f_q_info["answer_chars"],
            "fixed_answer": fixed.get("answer") or "",
            "fixed_error": fixed.get("error"),
            "adaptive_latency_diff_ms": round(fixed["latency_ms"] - adaptive["latency_ms"], 2),
            "mode": row_mode,
        })

    summary = summarize_benchmark(rows, use_verification=use_verification, force_demo=force_demo)
    return {"results": rows, "summary": summary}


def benchmark_to_csv(rows: List[Dict[str, Any]], include_answers: bool = False) -> str:
    if not rows:
        return ""
    excluded = set() if include_answers else {"adaptive_answer", "fixed_answer"}
    fieldnames = [k for k in rows[0].keys() if k not in excluded]
    filtered_rows = [{k: row.get(k) for k in fieldnames} for row in rows]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(filtered_rows)
    return buf.getvalue()


def benchmark_to_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)