from dataclasses import dataclass, asdict
import re
from backend import config


@dataclass
class Complexity:
    score: int
    level: str
    task_type: str
    reasoning_required: bool
    needs_rag: bool
    needs_tool: bool
    needs_vision: bool
    needs_verification: bool
    signals: list
    exclude_rag: bool = False
    word_count: int = 0
    char_count: int = 0
    multi_step: bool = False

    def to_dict(self):
        return asdict(self)


REASONING_TERMS = (
    "analyze", "analyse", "compare", "comparison", "contrast", "evaluate", "design", "derive",
    "derivation", "mathematical", "step by step", "why does", "why do", "explain why",
    "trade-off", "tradeoff", "trade-offs", "tradeoffs", "pros and cons", "architecture",
    "debug", "predict", "recommend", "reason", "critique", "justify", "optimize", "synthesize",
    "implications", "bottleneck", "scalability", "fault tolerance", "consensus",
)
TOOL_TERMS = (
    "calculate", "compute", "multiply", "divide", "average", "mean",
    "median", "sum", "total", "percentage", "correlation", "standard deviation",
)
RAG_TERMS = (
    "according to the document", "according to this pdf", "in this pdf",
    "uploaded document", "uploaded file", "uploaded pdf", "from the document",
    "my research paper", "based on the pdf", "based on the document",
    "in the file", "in the document", "this document", "this pdf", "this paper",
    "uploaded resume", "in the resume", "from the resume", "my resume",
    "according to the resume", "based on my resume", "based on the resume",
    "this resume", "in my cv", "from my cv", "my cv",
)
DOC_CONTEXT_HINT_TERMS = (
    "resume", "cv", "pdf", "document", "uploaded", "paper", "file",
    "candidate", "summarize this", "summarize it", "what does it say",
    "based on this", "from this",
)
RAG_EXCLUSION_PATTERNS = (
    re.compile(r"\b(?:do\s+not|don't|never)\s+(?:use|refer(?:\s+to)?|reference|retrieve|include|read|rely\s+on|search|cite)\b[^.!?\n]*\b(?:document|pdf|resume|cv|file|paper|uploaded)\b"),
    re.compile(r"\bignore\b[^.!?\n]*\b(?:document|pdf|resume|cv|file|paper|uploaded)\b"),
    re.compile(r"\bwithout\s+(?:using|referring\s+to|referencing|retrieving|reading)\b[^.!?\n]*\b(?:document|pdf|resume|cv|file|paper|uploaded)\b"),
    re.compile(r"\b(?:answer|respond|explain)\s+(?:strictly\s+|only\s+)?(?:from|using)\s+(?:general|your)\s+knowledge\b"),
    re.compile(r"\bgeneral\s+knowledge\s+only\b"),
    re.compile(r"\bnot\s+from\s+(?:the\s+|my\s+)?(?:uploaded\s+)?(?:document|pdf|resume|cv|file|paper)\b"),
)
VERIFY_TERMS = ("verify", "validate", "prove", "double-check", "cross-check")
ARITHMETIC_EXPR_RE = re.compile(r"\b\d+(?:\.\d+)?\s*[+\-*/×÷]\s*\d+(?:\.\d+)?\b")


def _contains_term(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)


def _excludes_document(text: str) -> bool:
    return any(pat.search(text) for pat in RAG_EXCLUSION_PATTERNS)


def estimate_complexity(query: str, has_document=False, has_image=False) -> Complexity:
    q = query.lower().strip()
    signals = []
    score = 0

    words = re.findall(r"\b[\w'-]+\b", q)
    word_count = len(words)
    char_count = len(query.strip())

    if word_count > 35:
        score += 1
        signals.append(f"Long prompt ({word_count} words, +1)")
    if word_count > 75:
        score += 1
        signals.append(f"Very detailed prompt ({word_count} words, +1)")

    question_marks = query.count("?")
    multi_step = question_marks >= 2 or bool(
        re.search(r"\b(first|second|third|then|additionally|furthermore|and also)\b", q)
    )
    if multi_step and word_count > 14:
        score += 1
        signals.append("Multi-part/multi-step structure (+1)")

    reasoning = _contains_term(q, REASONING_TERMS)
    if reasoning:
        score += 3
        signals.append("Reasoning/analysis language (+3)")

    exclude_rag = _excludes_document(q)
    explicit_rag = (not exclude_rag) and _contains_term(q, RAG_TERMS)
    doc_hint_with_upload = bool(has_document and not exclude_rag and _contains_term(q, DOC_CONTEXT_HINT_TERMS))
    needs_tool = _contains_term(q, TOOL_TERMS) or bool(ARITHMETIC_EXPR_RE.search(q))

    # Explicit exclusion always disables RAG.
    # An uploaded document alone never forces PATH B; require explicit document/resume intent,
    # and keep pure arithmetic/statistics queries on PATH D.
    if exclude_rag:
        needs_rag = False
        signals.append("Document retrieval excluded by explicit instruction")
    elif needs_tool and not explicit_rag:
        needs_rag = False
    else:
        needs_rag = bool(explicit_rag or doc_hint_with_upload)

    if needs_rag:
        score += 2
        signals.append("Document-grounded request (+2)")

    if needs_tool:
        score += 2
        signals.append("Computation/statistics request (+2)")

    needs_vision = bool(has_image)
    if needs_vision:
        score += 2
        signals.append("Image input detected (+2)")

    needs_verification = _contains_term(q, VERIFY_TERMS)
    if needs_verification:
        score += 1
        signals.append("Explicit verification request (+1)")

    simple_max = getattr(config, "ROUTING_SIMPLE_MAX_SCORE", 2)
    complex_min = getattr(config, "ROUTING_COMPLEX_MIN_SCORE", 3)

    if score <= simple_max:
        level = "LOW"
    elif score < max(complex_min + 3, 6):
        level = "MEDIUM"
    else:
        level = "HIGH"

    if has_image:
        task_type = "vision"
    elif needs_rag:
        task_type = "document_qa"
    elif needs_tool:
        task_type = "computation"
    elif reasoning or score >= complex_min:
        task_type = "reasoning"
    else:
        task_type = "general"

    return Complexity(
        score=min(score, 10),
        level=level,
        task_type=task_type,
        reasoning_required=reasoning,
        needs_rag=needs_rag,
        needs_tool=needs_tool,
        needs_vision=needs_vision,
        needs_verification=needs_verification or level == "HIGH",
        signals=signals or ["No high-complexity signals detected"],
        exclude_rag=exclude_rag,
        word_count=word_count,
        char_count=char_count,
        multi_step=multi_step,
    )
