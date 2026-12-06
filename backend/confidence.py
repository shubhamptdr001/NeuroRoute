import re
from typing import Any, Dict, List, Optional, Tuple
from backend import config

UNCERTAINTY_MARKERS = (
    "i don't know",
    "i do not know",
    "i'm not sure",
    "i am not sure",
    "cannot verify",
    "not enough information",
    "insufficient evidence",
    "no retrieved passages",
    "unable to determine",
    "unable to answer",
)

CONFIDENCE_LIMITATIONS = (
    "Confidence is a heuristic composite of measurable execution signals (retrieval relevance, "
    "source overlap, completeness, tool consistency, and verification status). "
    "It is not a calibrated probability and LLM verification does not guarantee factual correctness."
)


COMMON_TECH_TERMS = (
    "alembic", "github actions", "fastapi", "django", "flask", "sqlalchemy",
    "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis", "docker",
    "kubernetes", "terraform", "ansible", "jenkins", "circleci", "graphql",
    "kafka", "rabbitmq", "celery", "react", "next.js", "nextjs", "angular",
    "vue", "typescript", "streamlit", "uvicorn", "pytorch", "tensorflow",
    "scikit-learn", "faiss", "langchain", "openai", "groq", "aws", "gcp", "azure",
)


def _extract_factual_section(answer: str) -> str:
    """Exclude clearly labeled hypothetical interview question sections from strict resume-fact checks."""
    text = answer or ""
    marker = re.search(
        r"(?im)^\s*(?:#{1,4}\s*|\*\*)?hypothetical(?:\s*/\s*general\s+knowledge)?\s+questions?",
        text,
    )
    if marker:
        return text[: marker.start()].strip()
    return text


def verify_rag_grounding(
    answer: str,
    retrieval_items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify RAG grounding deterministically:
    - Checks for explicit 'Not mentioned in the uploaded ...' fallback.
    - Checks inline [Passage N] citations and validates indices against retrieved chunks.
    - Detects known technology terms claimed in factual prose that never appear in retrieved passages.
    """
    items = retrieval_items or []
    text = (answer or "").strip()
    lower = text.lower()
    explicit_not_mentioned = (
        "not mentioned in the uploaded resume" in lower
        or "not mentioned in the uploaded document" in lower
    )

    if not items:
        return {
            "passed": explicit_not_mentioned,
            "explicit_not_mentioned": explicit_not_mentioned,
            "cited_passages": [],
            "invalid_citations": [],
            "missing_citations": not explicit_not_mentioned,
            "unsupported_terms": [],
            "reason": "No retrieved passages available.",
        }

    factual_text = _extract_factual_section(text)
    factual_lower = factual_text.lower()
    combined_passages = " ".join((it.get("text") or "") for it in items).lower()

    # Check inline Passage citations (e.g. [Passage 1], [Passage 2 | Page 1], Passage 1)
    cited = [int(n) for n in re.findall(r"\bpassage\s+(\d+)\b", factual_lower)]
    valid_max = len(items)
    invalid_citations = sorted({n for n in cited if n < 1 or n > valid_max})
    valid_citations = sorted({n for n in cited if 1 <= n <= valid_max})

    # If the answer only says "Not mentioned in the uploaded resume.", citations are not required.
    missing_citations = (not explicit_not_mentioned) and (len(valid_citations) == 0)

    unsupported_terms = []
    for term in COMMON_TECH_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", factual_lower):
            if not re.search(rf"\b{re.escape(term)}\b", combined_passages):
                unsupported_terms.append(term)

    passed = (len(invalid_citations) == 0) and (len(unsupported_terms) == 0) and (not missing_citations)
    reasons = []
    if invalid_citations:
        reasons.append(f"Invalid passage citation(s): {invalid_citations}")
    if missing_citations:
        reasons.append("Missing inline [Passage N] citation(s) for retrieved facts")
    if unsupported_terms:
        reasons.append(f"Unsupported technology/tool term(s) not in retrieved passages: {', '.join(unsupported_terms)}")
    if not reasons:
        reasons.append(
            "Explicitly reported missing information"
            if explicit_not_mentioned
            else f"Grounded with valid citations {valid_citations}"
        )

    return {
        "passed": passed,
        "explicit_not_mentioned": explicit_not_mentioned,
        "cited_passages": valid_citations,
        "invalid_citations": invalid_citations,
        "missing_citations": missing_citations,
        "unsupported_terms": unsupported_terms,
        "reason": "; ".join(reasons),
    }


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "what", "which", "when", "where", "how", "why", "into", "about",
    }
    return {t for t in re.findall(r"[a-zA-Z0-9_]{3,}", (text or "").lower()) if t not in stop}


def evaluate_confidence(
    answer: str,
    query: str = "",
    retrieval_items: Optional[List[Dict[str, Any]]] = None,
    tool_result: Optional[Dict[str, Any]] = None,
    live: bool = False,
    verified: bool = False,
    verification_status: str = "not_run",
    error: bool = False,
    tier: str = "small",
) -> Dict[str, Any]:
    """Compute measurable confidence signals, composite score, and escalation eligibility."""
    threshold = float(getattr(config, "CONFIDENCE_THRESHOLD", 0.72))

    if error or not answer or not answer.strip():
        reason = "Inference error occurred" if error else "No answer generated"
        return {
            "score": 0.05,
            "reasons": [reason],
            "signals": {
                "retrieval_relevance": None,
                "source_coverage": None,
                "answer_completeness": 0.0,
                "evidence_consistency": None,
                "explicit_uncertainty": False,
                "verification_result": "failed" if error else "not_run",
                "mode": "error" if error else "empty",
            },
            "threshold": threshold,
            "below_threshold": True,
            "limitations": CONFIDENCE_LIMITATIONS,
        }

    text = answer.strip()
    lower = text.lower()
    reasons: List[str] = []
    score = 0.42

    # 1. Answer completeness & non-refusal check
    has_uncertainty = any(marker in lower for marker in UNCERTAINTY_MARKERS)
    if len(text) > 150 and not has_uncertainty:
        completeness = 1.0
        score += 0.22
        reasons.append("Complete, substantive answer (>150 chars)")
    elif len(text) > 40 and not has_uncertainty:
        completeness = 0.7
        score += 0.12
        reasons.append("Concise non-empty answer")
    else:
        completeness = 0.35 if has_uncertainty else 0.4
        score += 0.03
        reasons.append(
            "Answer expresses uncertainty or insufficient evidence"
            if has_uncertainty
            else "Very short answer"
        )

    # 2. Execution mode & tier signal
    if live:
        score += 0.10
        reasons.append(f"Live model inference used ({tier} tier)")
        if tier == "advanced":
            score += 0.04
            reasons.append("Advanced reasoning model executed")
    else:
        reasons.append("Demo mode output: simulated text, reliability is intentionally limited")

    # 3. Retrieval relevance & source coverage (when RAG ran)
    retrieval_relevance: Optional[float] = None
    source_coverage: Optional[float] = None
    rag_grounding: Optional[Dict[str, Any]] = None
    if retrieval_items:
        scores = [float(x.get("score", 0.0)) for x in retrieval_items]
        best_rel = max(scores, default=0.0)
        avg_rel = sum(scores) / max(len(scores), 1)
        retrieval_relevance = round(0.6 * best_rel + 0.4 * avg_rel, 3)

        passage_tokens = set()
        for item in retrieval_items:
            passage_tokens |= _content_tokens(item.get("text", ""))
        answer_tokens = _content_tokens(text)
        if passage_tokens:
            overlap = len(answer_tokens & passage_tokens) / max(1, min(len(answer_tokens), 40))
            source_coverage = round(min(1.0, overlap), 3)
        else:
            source_coverage = 0.0

        rag_grounding = verify_rag_grounding(text, retrieval_items)
        cites_page_or_source = bool(re.search(r"\b(page\s*\d+|passage\s*\d+|source)\b", lower))
        score += min(0.14, retrieval_relevance * 0.16)
        score += min(0.08, (source_coverage or 0.0) * 0.10)
        if rag_grounding["unsupported_terms"] or rag_grounding["invalid_citations"]:
            score -= 0.14
            reasons.append(f"RAG grounding issue: {rag_grounding['reason']}")
        elif cites_page_or_source:
            score += 0.04
            reasons.append(f"RAG passages retrieved (relevance={retrieval_relevance:.2f}, coverage={source_coverage:.2f}) with passage citations")
        elif rag_grounding["explicit_not_mentioned"]:
            score += 0.02
            reasons.append("RAG explicitly stated requested information is not mentioned in uploaded document")
        else:
            reasons.append(f"RAG passages retrieved (relevance={retrieval_relevance:.2f}, coverage={source_coverage:.2f})")

    # 4. Tool evidence consistency (when safe Python tool ran)
    evidence_consistency: Optional[float] = None
    if tool_result is not None:
        if tool_result.get("ok"):
            expected_val = tool_result.get("result")
            expected_str = f"{expected_val:g}" if isinstance(expected_val, (int, float)) else str(expected_val)
            # Also handle 2-decimal rounded formatting
            alt_str = f"{expected_val:.2f}".rstrip("0").rstrip(".") if isinstance(expected_val, float) else expected_str
            matched = expected_str in text or alt_str in text or str(expected_val) in text
            if matched:
                evidence_consistency = 1.0
                score += 0.18
                reasons.append(f"Answer matches deterministic tool result ({expected_str})")
            else:
                evidence_consistency = 0.3
                score -= 0.05
                reasons.append("Deterministic tool succeeded, but exact result value was not found in answer")
        else:
            evidence_consistency = 0.2
            score -= 0.05
            reasons.append("Deterministic tool required clarification")

    # 5. Answer verification signal
    if verified or verification_status == "passed":
        score += 0.10
        reasons.append("Verification check passed (heuristic/evidence check)")
    elif verification_status == "flagged":
        score -= 0.10
        reasons.append("Verification check flagged potential uncertainty or gap")

    final_score = round(max(0.05, min(score, 0.98)), 2)
    return {
        "score": final_score,
        "reasons": reasons,
        "signals": {
            "retrieval_relevance": retrieval_relevance,
            "source_coverage": source_coverage,
            "answer_completeness": completeness,
            "evidence_consistency": evidence_consistency,
            "explicit_uncertainty": has_uncertainty,
            "rag_grounding": rag_grounding,
            "verification_result": verification_status if verification_status != "not_run" else ("passed" if verified else "not_run"),
            "mode": "live" if live else "demo",
        },
        "threshold": threshold,
        "below_threshold": final_score < threshold,
        "limitations": CONFIDENCE_LIMITATIONS,
    }


def evaluate_escalation_policy(
    *,
    auto_escalate: bool,
    max_escalations: int,
    tier: str,
    path_id: str,
    complexity_level: str,
    answer: str,
    confidence_eval: Dict[str, Any],
    is_live: bool,
    recoverable_error: Optional[str] = None,
    needs_rag: bool = False,
    retrieval_items: Optional[List[Dict[str, Any]]] = None,
    verification_enabled: bool = False,
    verification_status: str = "not_run",
) -> Tuple[bool, Optional[str]]:
    """
    Explicit, separately testable escalation policy.

    Never escalates PATH_A_SIMPLE solely because a concise healthy response scored
    slightly below a heuristic threshold. Escalates only on real failure, empty output,
    explicit uncertainty, insufficient RAG evidence, failed verification, or weak
    non-trivial responses.
    """
    score = float(confidence_eval.get("score", 0.0))
    threshold = float(confidence_eval.get("threshold", 0.72))

    if not auto_escalate or max_escalations <= 0:
        return False, "No escalation: auto-escalation is disabled or escalation budget is 0."
    if tier == "advanced":
        if verification_status == "flagged" or score < threshold:
            return False, (
                f"No escalation: {path_id} already executed on the advanced model "
                f"(confidence={score:.2f}, threshold={threshold:.2f}, verification={verification_status}); "
                "redundant advanced-to-advanced escalation skipped."
            )
        return False, (
            f"No escalation needed: {path_id} already executed on the advanced model "
            f"(confidence={score:.2f}, verification={verification_status})."
        )

    if recoverable_error:
        return True, f"Initial {tier} model failed ({recoverable_error[:140]}); escalated to advanced model."

    if not is_live:
        return False, "No escalation: execution was not live."

    text = (answer or "").strip()
    signals = confidence_eval.get("signals") or {}
    explicit_uncertainty = bool(signals.get("explicit_uncertainty", False))
    retrieval_relevance = signals.get("retrieval_relevance")
    evidence_consistency = signals.get("evidence_consistency")
    rag_grounding = signals.get("rag_grounding") or {}

    if not text or len(text) < 20:
        return True, f"Initial {tier} response was empty or too brief ({len(text)} chars); escalated to advanced model."

    # A clean grounded "Not mentioned in the uploaded resume/document." is valid RAG behavior when info is absent.
    if needs_rag and rag_grounding.get("explicit_not_mentioned") and rag_grounding.get("passed"):
        return False, "No escalation: RAG explicitly stated requested information is absent in the document."

    if explicit_uncertainty:
        return True, f"Explicit uncertainty/refusal detected in {tier} response (confidence={score:.2f}); escalated to advanced model."

    if verification_enabled and verification_status == "flagged":
        return True, f"Verification flagged initial {tier} response (confidence={score:.2f}); escalated to advanced model."

    if needs_rag and (
        not retrieval_items
        or not rag_grounding.get("passed", True)
        or (retrieval_relevance is not None and retrieval_relevance < 0.35 and score < threshold)
    ):
        return True, (
            f"RAG grounding or retrieval relevance requires advanced review "
            f"(relevance={retrieval_relevance}, grounding={rag_grounding.get('reason', 'n/a')}); escalated to advanced model."
        )

    if evidence_consistency is not None and evidence_consistency < 0.5 and score < threshold:
        return True, f"Tool evidence consistency was low ({evidence_consistency}); escalated to advanced model."

    if path_id == "PATH_A_SIMPLE" and complexity_level == "LOW":
        # Concise, non-uncertain, non-empty small-model answers for simple queries do not escalate.
        return False, (
            f"No escalation: simple {path_id} query completed cleanly on {tier} tier "
            f"(confidence={score:.2f})."
        )

    if complexity_level != "LOW" and score < threshold:
        return True, (
            f"Non-trivial request ({complexity_level}) scored below threshold "
            f"({score:.2f} < {threshold:.2f}); escalated to advanced model."
        )

    return False, (
        f"No escalation needed: {path_id} met confidence/verification criteria "
        f"(confidence={score:.2f}, threshold={threshold:.2f}, verification={verification_status})."
    )


def assess_confidence(
    answer,
    retrieval_items=None,
    tool_result=None,
    live=False,
    verified=False,
    error=False,
    tier="small",
) -> Tuple[float, List[str]]:
    """Backward-compatible wrapper returning (score, reasons)."""
    res = evaluate_confidence(
        answer=answer or "",
        retrieval_items=retrieval_items,
        tool_result=tool_result,
        live=live,
        verified=verified,
        error=error,
        tier=tier,
    )
    return res["score"], res["reasons"]