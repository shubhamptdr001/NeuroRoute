from backend import config
from backend.complexity import Complexity


def select_model_tier(c: Complexity) -> str:
    """Determine the exact execution tier that controls model selection."""
    if c.needs_vision:
        return "vision"
    complex_min = getattr(config, "ROUTING_COMPLEX_MIN_SCORE", 3)
    if c.level == "LOW" and not c.reasoning_required and c.score < complex_min:
        return "small"
    if c.needs_rag and not c.reasoning_required and not c.needs_tool and c.score <= 3:
        return "small"
    return "advanced"


def select_computational_path(c: Complexity) -> dict:
    """Select an explicit NeuroRoute computational path (A/B/C/D or Vision) with rationale."""
    tier = select_model_tier(c)
    if c.needs_vision:
        return {
            "path_id": "PATH_VISION",
            "path_name": "PATH VISION — Multimodal",
            "tier": "vision",
            "reason": "Image input detected; routed to vision-capable model.",
        }
    if c.needs_tool and not c.needs_rag:
        return {
            "path_id": "PATH_D_TOOL",
            "path_name": "PATH D — Tool-Based",
            "tier": tier,
            "reason": (
                f"Arithmetic/statistics calculation detected (score={c.score}/10); "
                f"running deterministic Python tool before {tier} LLM explanation."
            ),
        }
    if c.needs_rag:
        return {
            "path_id": "PATH_B_KNOWLEDGE",
            "path_name": "PATH B — Knowledge-Based (RAG)",
            "tier": tier,
            "reason": (
                f"Document-grounded query detected (score={c.score}/10); "
                f"retrieving relevant chunks via vector search and answering with {tier} model."
            ),
        }
    if c.needs_tool:
        return {
            "path_id": "PATH_D_TOOL",
            "path_name": "PATH D — Tool-Based",
            "tier": tier,
            "reason": (
                f"Arithmetic/statistics calculation detected (score={c.score}/10); "
                f"running deterministic Python tool before {tier} LLM explanation."
            ),
        }
    if tier == "small":
        return {
            "path_id": "PATH_A_SIMPLE",
            "path_name": "PATH A — Simple",
            "tier": "small",
            "reason": (
                f"Initial routing: low complexity ({c.score}/10, no RAG/tool/reasoning signals); "
                "selected fast small model (GPT-OSS 20B)."
            ),
        }
    return {
        "path_id": "PATH_C_COMPLEX",
        "path_name": "PATH C — Complex Reasoning",
        "tier": "advanced",
        "reason": (
            f"Initial routing: complex/reasoning request detected (level={c.level}, score={c.score}/10); "
            "selected advanced reasoning model (GPT-OSS 120B)."
        ),
    }


def generate_plan(c: Complexity, use_verification=True):
    """Create an explicit task-specific directed execution plan."""
    steps = ["input_validation", "complexity_estimation", "adaptive_router"]
    route = []
    path_info = select_computational_path(c)
    tier = path_info["tier"]

    if c.needs_rag:
        route.append("document_retrieval")
    if c.needs_tool:
        route.append("safe_python_tool")

    if tier == "vision":
        route.append("vision_model")
    elif tier == "small":
        route.append("small_llm")
    else:
        route.append("advanced_llm")

    route = list(dict.fromkeys(route))
    # Verification runs when enabled according to policy:
    # - PATH_A_SIMPLE: lightweight structural check (no extra LLM call)
    # - PATH_B / PATH_C / PATH_D: evidence, deterministic tool, or LLM review check
    verify = bool(use_verification)
    if verify:
        route.append("answer_verification")
    route.append("confidence_and_termination")

    return {
        "path_id": path_info["path_id"],
        "path_name": path_info["path_name"],
        "routing_reason": path_info["reason"],
        "tier": tier,
        "route": route,
        "steps": steps + route,
        "budget": {
            "max_model_calls": 2 if c.level != "LOW" else 1,
            "allow_escalation": c.level != "LOW" or tier == "small",
            "verification": verify,
        },
    }


def build_execution_graph(
    plan: dict,
    node_records: dict,
    escalated: bool = False,
) -> dict:
    """Build a structured computational graph (nodes, edges, execution_order) from real execution records."""
    ordered_ids = [
        "input",
        "complexity_estimator",
        "adaptive_router",
        "rag_retriever",
        "safe_tool",
        "llm_executor",
        "answer_verifier",
        "confidence_evaluator",
        "escalation_executor",
        "final_response",
    ]
    labels = {
        "input": "Input",
        "complexity_estimator": "Complexity Estimator",
        "adaptive_router": f"Adaptive Router ({plan.get('path_id', '')})",
        "rag_retriever": "RAG Vector Retriever",
        "safe_tool": "Safe Python Tool",
        "llm_executor": f"LLM Executor ({plan.get('tier', 'small').upper()})",
        "answer_verifier": "Answer Verifier",
        "confidence_evaluator": "Confidence Evaluation",
        "escalation_executor": "Escalation (GPT-OSS 120B)",
        "final_response": "Final Response",
    }

    nodes = []
    executed_chain = []
    for nid in ordered_ids:
        rec = node_records.get(nid)
        if rec is None:
            nodes.append({
                "id": nid,
                "label": labels[nid],
                "status": "skipped",
                "duration_ms": 0.0,
                "detail": "Not required for selected path",
            })
        else:
            nodes.append({
                "id": nid,
                "label": rec.get("label", labels[nid]),
                "status": rec.get("status", "completed"),
                "duration_ms": round(float(rec.get("duration_ms", 0.0)), 2),
                "detail": rec.get("detail", ""),
            })
            if rec.get("status") != "skipped":
                executed_chain.append(nid)

    edges = []
    for src, dst in zip(executed_chain, executed_chain[1:]):
        edges.append({"from": src, "to": dst, "active": True})

    # Also build Mermaid flowchart reflecting real active vs skipped nodes.
    mermaid_lines = ["flowchart LR"]
    status_styles = {
        "completed": "fill:#163a2a,stroke:#34d399,color:#ecfdf5",
        "failed": "fill:#451a1a,stroke:#f87171,color:#fef2f2",
        "skipped": "fill:#1e293b,stroke:#64748b,stroke-dasharray: 4 4,color:#94a3b8",
        "needs_clarification": "fill:#422006,stroke:#f59e0b,color:#fffbeb",
    }
    for n in nodes:
        if n["status"] == "skipped" and n["id"] in ("escalation_executor",) and not escalated:
            continue
        safe_label = n["label"].replace('"', "'")
        if n["duration_ms"] > 0:
            safe_label = f"{safe_label} ({n['duration_ms']:.0f} ms)"
        mermaid_lines.append(f'    {n["id"]}["{safe_label}"]')
        style = status_styles.get(n["status"], status_styles["completed"])
        mermaid_lines.append(f"    style {n['id']} {style}")

    for edge in edges:
        mermaid_lines.append(f"    {edge['from']} --> {edge['to']}")

    return {
        "nodes": nodes,
        "edges": edges,
        "execution_order": executed_chain,
        "mermaid": "\n".join(mermaid_lines),
    }
