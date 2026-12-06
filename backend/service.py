import logging
import re
import time
from typing import Any, Dict, List, Optional
import uuid
from backend import config
from backend.benchmark import run_benchmark_suite, run_fixed_baseline_case
from backend.complexity import estimate_complexity
from backend.confidence import (
    UNCERTAINTY_MARKERS,
    evaluate_confidence,
    evaluate_escalation_policy,
    verify_rag_grounding,
)
from backend.metrics import estimate_cost
from backend.planner import build_execution_graph, generate_plan
from modules.llm_engine import ConfigurationError, LLMEngine, LLMProviderError
from modules.retrieval import retrieve_context_detailed
from modules.tool_engine import run_safe_tool

logger = logging.getLogger("neuroroute.service")


def _is_resume_context(query: str, source_name: str, retrieved_context: str = "") -> bool:
    combined = f"{source_name} {query} {retrieved_context[:600]}".lower()
    return any(
        kw in combined
        for kw in ("resume", "cv", "curriculum vitae", "candidate", "interview", "experience", "projects", "education")
    )


def _build_rag_system_prompt(query: str, source_name: str, retrieved_context: str) -> str:
    is_resume = _is_resume_context(query, source_name, retrieved_context)
    wants_interview = "interview" in (query or "").lower()
    missing_phrase = (
        "Not mentioned in the uploaded resume."
        if is_resume
        else "Not mentioned in the uploaded document."
    )
    rules = [
        "You are NeuroRoute, a strictly evidence-grounded assistant.",
        "Follow these grounding rules without exception:",
        "1. State ONLY facts explicitly supported by the supplied retrieved passages. Never guess or fill gaps from general knowledge.",
    ]
    if is_resume:
        rules.append(
            "2. Never transfer or attribute a technology, framework, or CI/database tool (such as Alembic, GitHub Actions CI, Docker, etc.) "
            "from one project or a general skills list to another project unless a retrieved passage explicitly states that specific project uses it."
        )
        rules.append("3. Add an exact inline citation [Passage N | Page P] after EVERY factual project or experience claim.")
        rules.append(f'4. If the retrieved passages do not contain the answer or requested detail, explicitly reply: "{missing_phrase}"')
        if wants_interview:
            rules.append(
                "5. Separate interview questions strictly under two headings:\n"
                "   - **Documented Experience Questions (Grounded in Retrieved Passages):** questions referencing only technologies/projects explicitly cited with [Passage N | Page P].\n"
                "   - **Hypothetical / General Knowledge Questions (Not Claimed as Resume Facts):** conceptual questions clearly marked as hypothetical, without claiming the candidate used unmentioned tools."
            )
        rules.append("6. Keep answers focused and proportionate without adding unsupported background essays.")
    else:
        rules.append("2. Never attribute concepts or tools across sections unless a retrieved passage explicitly supports it.")
        rules.append("3. Add an exact inline citation [Passage N | Page P] after EVERY factual claim.")
        rules.append(f'4. If the retrieved passages do not contain the answer, explicitly reply: "{missing_phrase}"')
        rules.append(
            "5. Preserve the source passages' exact technical terminology, entity names, and workflow sequence—"
            "clearly distinguishing any prerequisite local step from the main combination/aggregation step and "
            "using explicit noun forms directly from the passage rather than vague modifiers—while citing "
            "[Passage N | Page P] concisely without background filler."
        )
    return "\n".join(rules)


_DETAIL_REQUEST_MARKERS = (
    "in detail",
    "detailed",
    "comprehensive",
    "in-depth",
    "step by step",
    "step-by-step",
    "thorough",
    "examples",
    "elaborate",
    "deep dive",
)


def _build_system_prompt(
    *,
    path_id: str,
    query: str,
    source_name: str,
    retrieved_context: str,
    tool_result: Optional[Dict[str, Any]],
) -> str:
    """Select path-appropriate response-length and grounding instructions without truncating answers."""
    if retrieved_context:
        return _build_rag_system_prompt(query, source_name, retrieved_context)
    if tool_result and tool_result.get("ok"):
        return (
            "You are NeuroRoute, an accurate assistant. Present the verified deterministic tool result "
            "clearly with concise calculation steps and state the final answer directly. Do not invent numbers."
        )

    q_lower = (query or "").lower()
    wants_detail = any(marker in q_lower for marker in _DETAIL_REQUEST_MARKERS)

    if path_id == "PATH_A_SIMPLE" and not wants_detail:
        return (
            "You are NeuroRoute, a helpful and accurate AI assistant. This is a simple factual or summary query: "
            "answer directly in 2-4 concise sentences of plain prose (honoring any sentence limit in the question). "
            "Be brief without omitting essential concepts: clearly state what the concept is, its core mechanism "
            "or medium, and its main purpose or benefit using precise standard terminology. Avoid multi-section "
            "headings, exhaustive lists, or long preambles unless requested. State uncertainty when appropriate and "
            "do not fabricate citations."
        )

    if path_id == "PATH_C_COMPLEX":
        if wants_detail:
            return (
                "You are NeuroRoute, an analytical AI assistant handling a complex reasoning or system-design query. "
                "Provide detailed, structured coverage of alternative approaches (when each fits), core architecture "
                "and request flow, strict vs approximate consistency guarantees (never claiming CRDT/eventual merges "
                "provide strict global limits), and concrete bottleneck/failure mitigations. "
                "Avoid repetitive filler, state uncertainty when appropriate, and do not fabricate citations."
            )
        return (
            "You are NeuroRoute, an analytical AI assistant. Answer this complex technical or reasoning query "
            "clearly using structured, compact explanations (4-6 short, high-signal sections or bullet groups): "
            "(1) Design alternatives & selection criteria: compare canonical algorithmic/architectural families "
            "(including simple discrete, rolling/continuous-boundary, and burst-shaping vs smoothing approaches "
            "where relevant) and state concretely when each is appropriate; "
            "(2) Core architecture & request flow: state end-to-end read/write flow, atomic state updates, and "
            "how stale state is handled via passive expiration/eviction versus active write-driven updates or purging where relevant; "
            "(3) Consistency vs availability: explicitly distinguish strict global enforcement or strong coherence "
            "(linearizable/quorum, single-writer atomic execution, or synchronous updates) from approximate/eventual "
            "consistency (async replication, TTL staleness windows, local fallback, or CRDT/gossip merges—never "
            "claiming arbitrary CRDT merges guarantee strict global bounds); "
            "(4) Bottlenecks & concrete mitigations: address hot-key/partition skew, store or regional outages, "
            "clock drift, and replication latency. "
            "Avoid exhaustive textbook essays, ASCII diagrams, code boilerplate, and repetitive summaries; state "
            "uncertainty when appropriate and do not fabricate citations."
        )

    return (
        "You are NeuroRoute, a helpful and accurate AI assistant. Answer the user's question clearly "
        "and concisely using your knowledge. State uncertainty when appropriate and do not fabricate citations."
    )


def _preview_for_verification(answer: str, max_chars: int = 2500) -> str:
    """Keep verification bounded while preserving opening, midpoint core comparisons, and closing trade-offs."""
    text = (answer or "").strip()
    if len(text) <= max_chars:
        return text

    # For larger budgets (>= 2600 chars) on multi-part answers, keep head + midpoint + tail so middle comparisons stay visible.
    if max_chars >= 2600 and len(text) > max_chars + 400:
        head_target = int(max_chars * 0.36)
        mid_target = int(max_chars * 0.28)
        tail_target = max(400, max_chars - head_target - mid_target - 110)

        head_slice = text[:head_target].rstrip()
        last_break = max(head_slice.rfind("\n"), head_slice.rfind(". "))
        if last_break > int(head_target * 0.65):
            head_slice = head_slice[: last_break + 1].rstrip()

        mid_start = max(len(head_slice), (len(text) - mid_target) // 2)
        mid_slice = text[mid_start : mid_start + mid_target].strip()
        first_mid = mid_slice.find("\n")
        if 0 < first_mid < int(mid_target * 0.3):
            mid_slice = mid_slice[first_mid + 1 :].lstrip()

        tail_slice = text[-tail_target:].lstrip()
        first_tail = tail_slice.find("\n")
        if 0 < first_tail < int(tail_target * 0.3):
            tail_slice = tail_slice[first_tail + 1 :].lstrip()

        combined = (
            f"{head_slice}\n\n[...omitted for length...]\n\n"
            f"{mid_slice}\n\n[...omitted for length...]\n\n"
            f"{tail_slice}"
        )
        if len(combined) <= max_chars:
            return combined

    head_target = max(800, int(max_chars * 0.6))
    marker_budget = 64
    tail_target = max(400, max_chars - head_target - marker_budget)

    head_slice = text[:head_target]
    last_break = max(head_slice.rfind("\n"), head_slice.rfind(". "))
    if last_break > int(head_target * 0.7):
        head_slice = head_slice[: last_break + 1].rstrip()

    tail_slice = text[-tail_target:]
    first_break = tail_slice.find("\n")
    if 0 < first_break < int(tail_target * 0.3):
        tail_slice = tail_slice[first_break + 1 :].lstrip()

    omitted = max(0, len(text) - len(head_slice) - len(tail_slice))
    marker = f"\n\n[...{omitted} middle chars omitted for preview length...]\n\n"
    combined = head_slice + marker + tail_slice
    if len(combined) > max_chars:
        excess = len(combined) - max_chars
        head_slice = head_slice[: max(400, len(head_slice) - excess)].rstrip()
        omitted = max(0, len(text) - len(head_slice) - len(tail_slice))
        combined = head_slice + f"\n\n[...{omitted} middle chars omitted for preview length...]\n\n" + tail_slice
    return combined[:max_chars]


def _parse_verifier_verdict(v_text: str) -> str:
    """Parse line-1 PASS/FLAG verdicts safely without misclassifying phrases like 'no red flags'."""
    lines = [ln.strip() for ln in (v_text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return "passed"
    clean = re.sub(r"[*_`#>]+", "", lines[0]).strip().upper()
    explicit = re.match(r"^(?:VERDICT\s*:\s*)?(PASS|PASSED|FLAG|FLAGGED)\b", clean)
    if explicit:
        return "flagged" if explicit.group(1).startswith("FLAG") else "passed"
    if re.search(r"\b(?:NO|WITHOUT|ZERO)\s+(?:RED\s+)?FLAGS?\b", clean):
        return "passed"
    return "flagged" if re.search(r"\bFLAG(?:GED)?\b", clean) else "passed"


def _should_attempt_path_c_recovery(answer: str, v_res: Dict[str, Any]) -> bool:
    """Trigger bounded small-tier recovery on flagged PATH_C answers only when an actionable defect exists."""
    if (v_res or {}).get("status") != "flagged":
        return False
    text = (answer or "").strip()
    lower_ans = text.lower()
    if len(text) < 150 or any(m in lower_ans for m in UNCERTAINTY_MARKERS):
        return True
    # Detect truncated mid-sentence endings lacking terminal punctuation or markdown closing block.
    if text[-1] not in ".!?`|\")]*'":
        return True
    note = (v_res.get("note") or "").lower()
    # Ignore pure depth preferences ("needs deeper edge-case ...") unless factual defect/omission is named.
    if "edge-case" in note or "edge case" in note:
        has_core_defect = any(
            k in note
            for k in ("contradict", "inaccurat", "incorrect", "false", "wrong", "refus", "truncat", "incomplete")
        )
        return has_core_defect
    actionable_markers = (
        "omit",
        "missing",
        "contradict",
        "inconsisten",
        "inaccurat",
        "incorrect",
        "false",
        "wrong",
        "unaddressed",
        "incomplete",
        "truncat",
        "refus",
        "does not explain",
        "does not address",
        "does not compare",
        "fails to",
        "no mention",
        "lack",
    )
    return any(marker in note for marker in actionable_markers)


def _run_targeted_correction(
    engine: LLMEngine,
    query: str,
    answer: str,
    issue_note: str,
    context: str,
    tier: str = "small",
) -> Dict[str, Any]:
    """Perform a single bounded targeted correction without re-calling the advanced model tier."""
    if not engine.live:
        return {"text": "", "input_tokens": 0, "output_tokens": 0, "model": None, "error": "Not live"}
    correction_prompt = (
        "Revise the candidate answer ONLY to fix the specific issue noted by the reviewer below. "
        "Preserve all accurate architecture, analysis, equations, and comparisons from the candidate answer; "
        "add or clarify missing core concepts cleanly, resolve any contradiction or cutoff ending, and do not invent citations.\n\n"
        f"Question: {query}\n"
        f"Reviewer issue: {issue_note}\n"
        + (f"Supplied context:\n{context[:1500]}\n\n" if context else "")
        + f"Candidate answer:\n{_preview_for_verification(answer, max_chars=6500)}"
    )
    try:
        fixed_text, f_usage = engine.generate(
            correction_prompt,
            tier=tier,
            system=(
                "You are a precise technical editor performing a targeted repair on an existing answer. "
                "Keep valid content intact and resolve only the reviewer's flagged defect concisely."
            ),
            reasoning_effort="low",
        )
        return {
            "text": (fixed_text or "").strip(),
            "input_tokens": f_usage.get("input_tokens", 0),
            "output_tokens": f_usage.get("output_tokens", 0),
            "model": f_usage.get("model"),
            "error": None,
        }
    except Exception as exc:
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "model": None,
            "error": f"Targeted correction failed: {str(exc)[:140]}",
        }


def _run_rag_grounding_audit(
    engine: LLMEngine,
    query: str,
    answer: str,
    retrieved_context: str,
    tier: str = "small",
) -> Dict[str, Any]:
    """Audit a RAG answer against retrieved passages for cross-project bleed and citation accuracy."""
    if not engine.live:
        return {"status": "not_run", "note": "Skipped in non-live mode", "input_tokens": 0, "output_tokens": 0, "model": None}
    is_resume = _is_resume_context(query, "", retrieved_context)
    wants_interview = "interview" in (query or "").lower()
    if is_resume or wants_interview:
        checks = [
            "1. Attributing an unsupported claim, technology, or tool not explicitly present in the supporting passage.",
            "2. Factual claims missing an accurate [Passage N | Page P] citation.",
            "3. Interview questions mixing undocumented hypothetical topics into documented resume experience.",
            "4. Guessing instead of saying 'Not mentioned in the uploaded resume.' when information is absent.",
        ]
        audit_prompt = (
            "Audit the candidate RAG answer strictly against the retrieved passages.\n"
            "Check for ANY of these errors:\n"
            + "\n".join(checks)
            + "\n\nReply on line 1 with strictly PASS or FLAG, followed on line 2 with a one-sentence reason.\n\n"
            f"Question: {query}\n"
            f"Retrieved Passages:\n{retrieved_context[:3200]}\n\n"
            f"Candidate Answer:\n{_preview_for_verification(answer, max_chars=2400)}"
        )
    else:
        compact_passages = re.sub(
            r"\[Passage (\d+) \| [^|\]]+\| (Page [^|\]]+) \| Score: [^\]]+\]",
            r"[Passage \1 | \2]",
            retrieved_context,
        )
        audit_prompt = (
            "Audit the candidate RAG answer strictly against the passages for unsupported claims, "
            "missing [Passage N | Page P] citations, or guessing instead of 'Not mentioned in the uploaded document.'\n"
            "Reply on line 1: PASS or FLAG; line 2: one-sentence reason.\n\n"
            f"Q: {query}\nPassages:\n{compact_passages[:2500]}\n\nAnswer:\n{_preview_for_verification(answer, max_chars=2000)}"
        )
    try:
        v_text, v_usage = engine.generate(
            audit_prompt,
            tier=tier,
            system="You are a strict RAG grounding auditor. Be direct and brief; reply PASS or FLAG on line 1, then a one-sentence reason.",
            reasoning_effort="low",
        )
        status = _parse_verifier_verdict(v_text)
        return {
            "status": status,
            "note": v_text.strip()[:240],
            "input_tokens": v_usage.get("input_tokens", 0),
            "output_tokens": v_usage.get("output_tokens", 0),
            "model": v_usage.get("model"),
        }
    except Exception as exc:
        return {
            "status": "not_run",
            "note": f"RAG grounding audit skipped: {str(exc)[:120]}",
            "input_tokens": 0,
            "output_tokens": 0,
            "model": None,
        }


def _run_llm_verification(
    engine: LLMEngine,
    query: str,
    answer: str,
    context: str,
    tier: str,
) -> Dict[str, Any]:
    """Perform a structured lightweight verification check on complex live answers."""
    if not engine.live:
        return {
            "status": "not_run",
            "note": "Skipped in non-live mode",
            "input_tokens": 0,
            "output_tokens": 0,
            "model": None,
        }
    max_view_chars = 2800
    answer_view = _preview_for_verification(answer, max_chars=max_view_chars)
    is_excerpt = len((answer or "").strip()) > max_view_chars
    excerpt_note = (
        " Note: only the middle section of a long answer was omitted for preview length; "
        "do not flag solely due to the omission marker unless the visible text shows an actual defect, refusal, or omission."
        if is_excerpt
        else ""
    )
    if context:
        verify_prompt = (
            "Check whether the candidate answer accurately addresses the question using the supplied context "
            f"without fabricating unsupported claims.{excerpt_note} Reply on line 1 with strictly PASS or FLAG, "
            "followed on line 2 with a one-sentence explanation.\n\n"
            f"Question: {query}\n"
            f"Context: {context[:1500]}\n"
            f"Candidate answer: {answer_view}"
        )
    else:
        verify_prompt = (
            "Check whether the candidate answer directly, coherently, and completely addresses the general-knowledge "
            f"question without obvious contradictions, factual errors, or refusals.{excerpt_note} Reply on line 1 with strictly PASS or FLAG, "
            "followed on line 2 with a one-sentence explanation.\n\n"
            f"Question: {query}\n"
            f"Candidate answer: {answer_view}"
        )
    try:
        v_text, v_usage = engine.generate(
            verify_prompt,
            tier=tier,
            system="You are a strict answer reviewer. Be direct and brief; reply PASS or FLAG on line 1, then a one-sentence note.",
            reasoning_effort="low",
        )
        status = _parse_verifier_verdict(v_text)
        return {
            "status": status,
            "note": v_text.strip()[:240],
            "input_tokens": v_usage.get("input_tokens", 0),
            "output_tokens": v_usage.get("output_tokens", 0),
            "model": v_usage.get("model"),
        }
    except Exception as exc:
        return {
            "status": "not_run",
            "note": f"Verification skipped: {str(exc)[:120]}",
            "input_tokens": 0,
            "output_tokens": 0,
            "model": None,
        }


def run_inference(
    query: str,
    document_text: Optional[str] = None,
    document_pages: Optional[List[Dict[str, Any]]] = None,
    source_name: str = "uploaded_document",
    index_id: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    top_k: Optional[int] = None,
    image_data_url: Optional[str] = None,
    force_demo: bool = False,
    use_verification: bool = True,
    auto_escalate: Optional[bool] = None,
) -> Dict[str, Any]:
    config.refresh_if_env_changed()
    start = time.perf_counter()
    request_id = f"req_{uuid.uuid4().hex[:10]}"
    events: List[Dict[str, Any]] = []
    warnings: List[str] = []
    node_records: Dict[str, Dict[str, Any]] = {}
    models_actually_called: List[str] = []
    model_call_roles: List[Dict[str, str]] = []
    total_cost_usd: float = 0.0
    error_message: Optional[str] = None
    recoverable_error: Optional[str] = None

    effective_auto_escalate = config.AUTO_ESCALATE if auto_escalate is None else bool(auto_escalate)
    verification_enabled = bool(use_verification)
    verification_executed = False

    def event(name: str, status: str, t0: float, detail: str = "", node_id: Optional[str] = None) -> float:
        dur = round((time.perf_counter() - t0) * 1000, 2)
        events.append({"name": name, "status": status, "latency_ms": dur, "detail": detail})
        if node_id:
            node_records[node_id] = {"status": status, "duration_ms": dur, "detail": detail}
        return dur

    node_records["input"] = {
        "status": "completed",
        "duration_ms": 0.0,
        "detail": (
            f"Query ({len(query)} chars)"
            + (" + document" if (document_text or document_pages or index_id) else "")
            + (" + image" if image_data_url else "")
        ),
    }

    has_doc = bool((document_text and document_text.strip()) or document_pages or index_id)

    t = time.perf_counter()
    c = estimate_complexity(query, has_doc, bool(image_data_url))
    d_complexity = event(
        "Complexity Estimator",
        "completed",
        t,
        f"{c.level} · score {c.score}/10 · {c.task_type}",
        node_id="complexity_estimator",
    )

    t = time.perf_counter()
    plan = generate_plan(c, verification_enabled)
    tier = plan["tier"]
    initial_path = plan["path_id"]
    d_router = event(
        "Adaptive Router",
        "completed",
        t,
        f"{initial_path} · tier={tier} · " + " → ".join(plan["route"]),
        node_id="adaptive_router",
    )

    d_retrieval = 0.0
    d_tool = 0.0
    d_primary_llm = 0.0
    d_verification = 0.0
    d_confidence = 0.0
    d_escalation = 0.0

    t_eng = time.perf_counter()
    engine = LLMEngine(force_demo=force_demo)
    d_engine_init = round((time.perf_counter() - t_eng) * 1000, 2)
    planned_initial_model = (
        f"DEMO-{tier.upper()}"
        if engine.force_demo
        else engine._model_for_tier(tier)
    )
    retrieved_context = ""
    retrieval_items: List[Dict[str, Any]] = []
    retrieval_meta: Dict[str, Any] = {
        "retrieval_method": "none",
        "total_chunks": 0,
        "selected_chunks": 0,
        "index_id": index_id,
    }
    tool_result = None

    if c.needs_rag:
        t = time.perf_counter()
        retrieved_context, retrieval_items, retrieval_meta = retrieve_context_detailed(
            document_text=document_text,
            query=query,
            top_k=top_k,
            pages=document_pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_name=source_name,
            index_id=index_id,
        )
        warnings.extend(retrieval_meta.get("warnings", []))
        detail_msg = (
            f"{len(retrieval_items)}/{retrieval_meta.get('total_chunks', 0)} chunks via {retrieval_meta.get('retrieval_method')}"
            if retrieved_context
            else "No matching document text supplied"
        )
        d_retrieval = event(
            "Document Retrieval",
            "completed" if retrieved_context else "skipped",
            t,
            detail_msg,
            node_id="rag_retriever",
        )
    elif has_doc:
        skip_reason = (
            "Skipped: explicitly excluded by user instruction"
            if getattr(c, "exclude_rag", False)
            else "Skipped: query routed as general/reasoning/tool without document retrieval"
        )
        node_records["rag_retriever"] = {
            "status": "skipped",
            "duration_ms": 0.0,
            "detail": skip_reason,
        }

    if c.needs_tool:
        t = time.perf_counter()
        tool_result = run_safe_tool(query)
        d_tool = event(
            "Safe Python Tool",
            "completed" if tool_result["ok"] else "needs_clarification",
            t,
            tool_result["detail"],
            node_id="safe_tool",
        )

    if c.needs_vision and engine.force_demo:
        warnings.append(
            "Image was received, but vision inference requires live mode with a vision-capable model. Demo mode does not inspect image pixels."
        )

    context_parts = []
    if retrieved_context:
        context_parts.append("Retrieved document passages:\n" + retrieved_context)
    if tool_result and tool_result["ok"]:
        context_parts.append(f"Verified tool result: {tool_result['operation']} = {tool_result['result']}")
    if tool_result and not tool_result["ok"]:
        context_parts.append("Tool note: " + tool_result["detail"])
    context = "\n\n".join(context_parts)

    system = _build_system_prompt(
        path_id=initial_path,
        query=query,
        source_name=source_name,
        retrieved_context=retrieved_context,
        tool_result=tool_result,
    )

    prompt = query + (("\n\n" + context) if context else "")

    wants_detail = any(marker in (query or "").lower() for marker in _DETAIL_REQUEST_MARKERS)
    primary_effort = (
        "low"
        if (
            (initial_path == "PATH_A_SIMPLE" and not wants_detail)
            or (initial_path == "PATH_D_TOOL" and bool(tool_result and tool_result.get("ok")) and not wants_detail)
        )
        else None
    )

    t = time.perf_counter()
    try:
        answer, usage = engine.generate(
            prompt,
            tier=tier,
            system=system,
            image_data_url=image_data_url if c.needs_vision else None,
            reasoning_effort=primary_effort,
        )
        if usage.get("mode") == "live" and usage.get("model"):
            models_actually_called.append(usage["model"])
            model_call_roles.append({"role": "answer", "model": usage["model"]})
            total_cost_usd += estimate_cost(tier, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        d_primary_llm = event(
            "Model Inference",
            "completed",
            t,
            f"{usage['model']} · {usage['mode']}",
            node_id="llm_executor",
        )
    except ConfigurationError as exc:
        error_message = str(exc)
        warnings.append(error_message)
        logger.warning("Configuration error on tier=%s: %s", tier, error_message)
        answer = error_message
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "model": "configuration-error",
            "mode": "error",
        }
        d_primary_llm = event("Model Inference", "failed", t, error_message[:200], node_id="llm_executor")
    except LLMProviderError as exc:
        error_message = str(exc)
        warnings.append(error_message)
        logger.warning("Provider error on tier=%s: %s", tier, error_message)
        if engine.live and tier != "advanced":
            recoverable_error = error_message
            models_actually_called.append(planned_initial_model)
            model_call_roles.append({"role": "answer_failed", "model": planned_initial_model})
        answer = error_message
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "model": "provider-error",
            "mode": "error",
        }
        d_primary_llm = event("Model Inference", "failed", t, error_message[:200], node_id="llm_executor")
    except Exception as exc:
        error_message = f"Unexpected inference failure ({type(exc).__name__}): {str(exc)[:250]}"
        warnings.append(error_message)
        logger.exception("Unexpected inference failure on tier=%s", tier)
        answer = error_message
        usage = {"input_tokens": 0, "output_tokens": 0, "model": "provider-error", "mode": "error"}
        d_primary_llm = event("Model Inference", "failed", t, error_message[:200], node_id="llm_executor")

    is_error = usage["mode"] == "error"
    is_live = usage["mode"] == "live"
    verified_tool = bool(tool_result and tool_result.get("ok"))
    verification_status = "not_run"
    verification_note = ""

    if not is_error and verification_enabled:
        t = time.perf_counter()
        verification_executed = True
        if verified_tool:
            verification_status = "passed"
            verification_note = f"Deterministic tool verification passed ({tool_result['operation']}={tool_result['result']})"
            d_verification = event(
                "Answer Verification",
                "completed",
                t,
                verification_note,
                node_id="answer_verifier",
            )
        elif is_live and (initial_path == "PATH_C_COMPLEX" or c.needs_verification or c.level == "HIGH"):
            # Lightweight reviewer model on small tier for complex/high-stakes answers.
            v_res = _run_llm_verification(engine, query, answer, context, tier="small")
            verification_status = v_res["status"]
            verification_note = v_res.get("note") or ""
            usage["input_tokens"] += v_res["input_tokens"]
            usage["output_tokens"] += v_res["output_tokens"]
            if v_res.get("model"):
                models_actually_called.append(v_res["model"])
                model_call_roles.append({"role": "verification", "model": v_res["model"]})
                total_cost_usd += estimate_cost("small", v_res.get("input_tokens", 0), v_res.get("output_tokens", 0))

            # Bounded small-tier recovery for already-advanced PATH_C_COMPLEX responses when justified;
            # never re-calls the advanced tier and never marks passed without post-repair evidence.
            if tier == "advanced" and _should_attempt_path_c_recovery(answer, v_res):
                fix_res = _run_targeted_correction(
                    engine,
                    query=query,
                    answer=answer,
                    issue_note=verification_note,
                    context=context,
                    tier="small",
                )
                usage["input_tokens"] += fix_res["input_tokens"]
                usage["output_tokens"] += fix_res["output_tokens"]
                if fix_res.get("model"):
                    models_actually_called.append(fix_res["model"])
                    model_call_roles.append({"role": "targeted_correction", "model": fix_res["model"]})
                    total_cost_usd += estimate_cost("small", fix_res.get("input_tokens", 0), fix_res.get("output_tokens", 0))
                candidate = (fix_res.get("text") or "").strip()
                min_acceptable_len = max(120, int(len((answer or "").strip()) * 0.5))
                candidate_ok = (
                    not fix_res.get("error")
                    and len(candidate) >= min_acceptable_len
                    and not any(m in candidate.lower() for m in UNCERTAINTY_MARKERS)
                )
                if candidate_ok:
                    v_retry = _run_llm_verification(engine, query, candidate, context, tier="small")
                    usage["input_tokens"] += v_retry["input_tokens"]
                    usage["output_tokens"] += v_retry["output_tokens"]
                    if v_retry.get("model"):
                        models_actually_called.append(v_retry["model"])
                        model_call_roles.append({"role": "re_verification", "model": v_retry["model"]})
                        total_cost_usd += estimate_cost("small", v_retry.get("input_tokens", 0), v_retry.get("output_tokens", 0))
                    if v_retry["status"] == "passed":
                        answer = candidate
                        verification_status = "passed"
                        verification_note = f"Recovered via bounded small-tier correction: {v_retry.get('note', '')}"[:240]
                    else:
                        verification_status = "flagged"
                        verification_note = (
                            f"Initial flag: {verification_note}; bounded repair remained flagged: {v_retry.get('note', '')}"
                        )[:240]
                        warnings.append("PATH_C_COMPLEX targeted correction did not pass re-verification; kept flagged status.")
                else:
                    verification_status = "flagged"
                    verification_note = (
                        f"Initial flag: {verification_note}; bounded repair rejected as incomplete or refused."
                    )[:240]
                    warnings.append("PATH_C_COMPLEX targeted correction rejected; kept original answer and flagged status.")

            d_verification = event(
                "Answer Verification",
                "completed",
                t,
                f"LLM verification={verification_status}: {verification_note[:140]}",
                node_id="answer_verifier",
            )
        elif c.needs_rag:
            grounding = verify_rag_grounding(answer, retrieval_items)
            if is_live and retrieved_context:
                audit = _run_rag_grounding_audit(engine, query, answer, retrieved_context, tier="small")
                usage["input_tokens"] += audit["input_tokens"]
                usage["output_tokens"] += audit["output_tokens"]
                if audit.get("model"):
                    models_actually_called.append(audit["model"])
                    model_call_roles.append({"role": "rag_grounding_audit", "model": audit["model"]})
                    total_cost_usd += estimate_cost("small", audit.get("input_tokens", 0), audit.get("output_tokens", 0))
                audit_ok = audit["status"] != "flagged"
                verification_status = "passed" if (grounding["passed"] and audit_ok) else "flagged"
                detail_txt = (
                    f"RAG grounding={verification_status}: {grounding['reason']}; audit: {audit['note'][:100]}"
                )
            else:
                verification_status = "passed" if (retrieval_items and grounding["passed"]) else "flagged"
                detail_txt = f"RAG grounding check={verification_status}: {grounding['reason']}"
            verification_note = detail_txt[:240]
            d_verification = event(
                "Answer Verification",
                "completed",
                t,
                detail_txt[:180],
                node_id="answer_verifier",
            )
        else:
            # Structural check for PATH_A_SIMPLE without making an extra LLM call.
            lower_ans = (answer or "").strip().lower()
            has_unc = any(m in lower_ans for m in UNCERTAINTY_MARKERS)
            verification_status = "passed" if (len(lower_ans) >= 20 and not has_unc) else "flagged"
            verification_note = f"Lightweight structural check (no extra LLM call): {verification_status}"
            d_verification = event(
                "Answer Verification",
                "completed",
                t,
                verification_note,
                node_id="answer_verifier",
            )

    t = time.perf_counter()
    initial_eval = evaluate_confidence(
        answer=answer,
        query=query,
        retrieval_items=retrieval_items,
        tool_result=tool_result,
        live=is_live,
        verified=verified_tool or (verification_status == "passed"),
        verification_status=verification_status,
        error=is_error,
        tier=tier,
    )
    d_confidence = event(
        "Confidence Evaluation",
        "completed" if not is_error else "failed",
        t,
        f"score={initial_eval['score']:.2f} (threshold={initial_eval['threshold']:.2f})",
        node_id="confidence_evaluator",
    )

    initial_route = list(plan["route"])
    initial_model = planned_initial_model if recoverable_error else usage["model"]
    initial_confidence = initial_eval["score"]
    initial_signals = initial_eval["signals"]

    confidence = initial_eval["score"]
    reasons = initial_eval["reasons"]
    confidence_signals = initial_eval["signals"]

    escalation_triggered = False
    escalation_reason: Optional[str] = None
    threshold = initial_eval["threshold"]
    final_path = initial_path
    final_tier = tier

    should_escalate, policy_reason = evaluate_escalation_policy(
        auto_escalate=effective_auto_escalate,
        max_escalations=config.MAX_ESCALATIONS,
        tier=tier,
        path_id=initial_path,
        complexity_level=c.level,
        answer=answer,
        confidence_eval=initial_eval,
        is_live=is_live,
        recoverable_error=recoverable_error,
        needs_rag=c.needs_rag,
        retrieval_items=retrieval_items,
        verification_enabled=verification_enabled,
        verification_status=verification_status,
    )

    if should_escalate:
        escalation_triggered = True
        escalation_reason = policy_reason
        t = time.perf_counter()
        try:
            if recoverable_error:
                escalation_prompt = prompt
            elif c.needs_rag:
                rag_issue = (confidence_signals.get("rag_grounding") or {}).get("reason", "citation or grounding gap")
                escalation_prompt = (
                    "Rewrite the answer strictly using ONLY the retrieved passages below. "
                    f"Fix this grounding issue: {rag_issue}. "
                    "Do NOT attribute any technology to a project unless that project's passage explicitly states it. "
                    "Cite [Passage N | Page P] after every factual claim. If missing, write 'Not mentioned in the uploaded resume.' "
                    "(or 'Not mentioned in the uploaded document.' for non-resume documents). "
                    "If generating interview questions, separate Documented Experience Questions from Hypothetical / General Knowledge Questions.\n\n"
                    f"Question: {query}\nPrevious draft: {answer}\n\n{context}"
                )
            else:
                escalation_prompt = (
                    "Review and improve this answer. Be thorough, precise, cite provided page/source references "
                    "if applicable, and state uncertainty without fabricating facts.\n\n"
                    f"Question: {query}\nCurrent answer: {answer}\nEvidence/tool context: {context}"
                )
            answer2, usage2 = engine.generate(
                escalation_prompt,
                tier="advanced",
                system=system,
            )
            answer = answer2
            error_message = None
            is_error = False
            is_live = usage2.get("mode") == "live"
            final_tier = "advanced"
            final_path = f"{initial_path} -> ESCALATED_ADVANCED"
            if usage2.get("model"):
                models_actually_called.append(usage2["model"])
                model_call_roles.append({"role": "escalation_answer", "model": usage2["model"]})
                total_cost_usd += estimate_cost("advanced", usage2.get("input_tokens", 0), usage2.get("output_tokens", 0))
            usage = {
                "input_tokens": usage["input_tokens"] + usage2["input_tokens"],
                "output_tokens": usage["output_tokens"] + usage2["output_tokens"],
                "model": usage2["model"],
                "mode": usage2["mode"],
            }
            if verification_enabled:
                verification_executed = True
                if c.needs_rag:
                    g2 = verify_rag_grounding(answer2, retrieval_items)
                    verification_status = "passed" if g2["passed"] else "flagged"
                else:
                    lower_ans2 = (answer2 or "").strip().lower()
                    has_unc2 = any(m in lower_ans2 for m in UNCERTAINTY_MARKERS)
                    verification_status = "passed" if (len(lower_ans2) >= 20 and not has_unc2) else "flagged"

            final_eval = evaluate_confidence(
                answer=answer,
                query=query,
                retrieval_items=retrieval_items,
                tool_result=tool_result,
                live=is_live,
                verified=verified_tool or (verification_status == "passed"),
                verification_status=verification_status,
                tier="advanced",
            )
            confidence = final_eval["score"]
            reasons = final_eval["reasons"]
            confidence_signals = final_eval["signals"]
            d_escalation = event(
                "Automatic Escalation",
                "completed",
                t,
                f"Escalated {initial_model} -> {usage2['model']} (confidence {confidence:.2f})",
                node_id="escalation_executor",
            )
        except Exception as exc:
            escalation_reason = f"{policy_reason} Escalation attempt failed: {str(exc)[:140]}"
            warnings.append(f"Escalation failed: {str(exc)[:200]}")
            d_escalation = event("Automatic Escalation", "failed", t, str(exc)[:150], node_id="escalation_executor")

    else:
        escalation_reason = policy_reason

    final_model = usage["model"]
    latency = (time.perf_counter() - start) * 1000
    r_timings = retrieval_meta.get("timings") or {}
    accounted_ms = d_complexity + d_router + d_engine_init + d_retrieval + d_tool + d_primary_llm + d_verification + d_confidence + d_escalation
    other_ms = max(0.0, latency - accounted_ms)
    stage_timings = {
        "complexity_routing_ms": round(d_complexity + d_router, 2),
        "engine_init_ms": d_engine_init,
        "llm_client_cache_hit": bool(getattr(engine, "client_cache_hit", False)),
        "retrieval_ms": round(d_retrieval, 2),
        "embedder_load_ms": float(r_timings.get("embedder_load_ms", 0.0)),
        "index_build_ms": float(r_timings.get("index_build_ms", 0.0)),
        "faiss_search_ms": float(r_timings.get("faiss_search_ms", 0.0)),
        "embedder_cache_hit": bool(r_timings.get("embedder_cache_hit", False)),
        "index_cache_hit": bool(r_timings.get("index_cache_hit", False)),
        "query_embed_cache_hit": bool(r_timings.get("query_embed_cache_hit", False)),
        "tool_ms": round(d_tool, 2),
        "primary_llm_ms": round(d_primary_llm, 2),
        "verification_ms": round(d_verification, 2),
        "confidence_ms": round(d_confidence, 2),
        "escalation_ms": round(d_escalation, 2),
        "other_ms": round(other_ms, 2),
        "total_latency_ms": round(latency, 2),
    }
    cost_tier = "advanced" if (escalation_triggered or final_tier in ("advanced", "vision")) else "small"
    cost = total_cost_usd if total_cost_usd > 0 else estimate_cost(cost_tier, usage["input_tokens"], usage["output_tokens"])
    termination_reason = (
        f"Stopped: configuration or provider error prevented completion ({(error_message or 'unknown error')[:140]})"
        if is_error
        else (escalation_reason or "Completed execution within budget.")
    )
    term_detail = (
        "Stopped: configuration or provider error prevented completion"
        if is_error
        else termination_reason[:180]
    )
    events.append({
        "name": "Termination",
        "status": "failed" if is_error else "completed",
        "latency_ms": 0.0,
        "detail": term_detail,
    })
    node_records["final_response"] = {
        "status": "failed" if is_error else "completed",
        "duration_ms": 0.0,
        "detail": f"{final_model} · {usage['mode']} · {round(latency, 1)} ms",
    }

    final_route = initial_route + (["automatic_escalation"] if escalation_triggered else [])
    execution_graph = build_execution_graph(plan, node_records, escalated=escalation_triggered)

    effective_routing_reason = plan["routing_reason"]
    if escalation_triggered:
        effective_routing_reason = (
            f"{plan['routing_reason']} Subsequently escalated from {initial_model} to {final_model}: "
            f"{escalation_reason}"
        )

    return {
        "request_id": request_id,
        "build_id": config.APP_BUILD_ID,
        "answer": answer,
        "route": final_route,
        "path_id": final_path,
        "path_name": plan["path_name"],
        "initial_path": initial_path,
        "final_path": final_path,
        "routing_reason": effective_routing_reason,
        "model_tier": final_tier,
        "complexity_score": c.score,
        "complexity_level": c.level,
        "task_type": c.task_type,
        "complexity_signals": c.signals,
        "confidence": confidence,
        "final_confidence": confidence,
        "confidence_reasons": reasons,
        "confidence_signals": confidence_signals,
        "confidence_threshold": threshold,
        "initial_route": initial_route,
        "initial_model": initial_model,
        "final_model": final_model,
        "initial_confidence": initial_confidence,
        "initial_confidence_signals": initial_signals,
        "escalated": escalation_triggered,
        "escalation_triggered": escalation_triggered,
        "escalation_reason": escalation_reason,
        "termination_reason": termination_reason,
        "verification_enabled": verification_enabled,
        "verification_executed": verification_executed,
        "final_verification_status": verification_status,
        "verification_note": verification_note,
        "models_actually_called": models_actually_called,
        "model_call_roles": model_call_roles,
        "actual_execution_steps": list(events),
        "mode": usage["mode"],
        "model_used": final_model,
        "latency_ms": round(latency, 2),
        "estimated_cost_usd": round(cost, 8),
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "steps": events,
        "stage_timings": stage_timings,
        "execution_graph": execution_graph,
        "retrieved_context": retrieved_context,
        "retrieved_chunks": retrieval_items,
        "retrieval_meta": retrieval_meta,
        "warnings": warnings,
        "error": error_message,
    }


def run_fixed_baseline(query: str, force_demo: bool = False) -> Dict[str, Any]:
    """Backward-compatible helper for fixed advanced-model baseline."""
    res = run_fixed_baseline_case(
        {"query_id": "SINGLE", "category": "general", "query": query},
        force_demo=force_demo,
    )
    return {
        "answer": "",
        "latency_ms": res["latency_ms"],
        "confidence": res["quality_score"],
        "cost": res["estimated_cost_usd"],
        "mode": res["mode"],
        "model": res["selected_model"],
    }


def run_benchmark(force_demo: bool = False, limit: Optional[int] = None, use_verification: bool = True):
    """Run the Fixed vs Adaptive benchmark and return summary + per-query rows."""
    return run_benchmark_suite(force_demo=force_demo, limit=limit, use_verification=use_verification)