from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class InferenceRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    document_text: Optional[str] = None
    document_pages: Optional[List[Dict[str, Any]]] = None
    source_name: str = "uploaded_document"
    index_id: Optional[str] = None
    chunk_size: Optional[int] = Field(default=None, ge=150, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=12)
    image_data_url: Optional[str] = None
    force_demo: bool = False
    use_verification: bool = True
    auto_escalate: Optional[bool] = None


class BenchmarkRequest(BaseModel):
    force_demo: Optional[bool] = None
    limit: Optional[int] = Field(default=None, ge=1, le=20)
    use_verification: bool = True


class StepResult(BaseModel):
    name: str
    status: str
    latency_ms: float = 0
    detail: str = ""


class InferenceResponse(BaseModel):
    request_id: str = ""
    build_id: str = ""
    answer: str
    route: List[str]
    path_id: str = "PATH_A_SIMPLE"
    path_name: str = "PATH A — Simple"
    initial_path: str = "PATH_A_SIMPLE"
    final_path: str = "PATH_A_SIMPLE"
    routing_reason: str = ""
    model_tier: str = "small"
    complexity_score: int
    complexity_level: str
    task_type: str = "general"
    complexity_signals: List[str] = []
    confidence: float
    final_confidence: float = 0.0
    confidence_reasons: List[str]
    confidence_signals: Dict[str, Any] = {}
    confidence_threshold: float = 0.72
    initial_route: List[str] = []
    initial_model: str = ""
    final_model: str = ""
    initial_confidence: float = 0.0
    initial_confidence_signals: Dict[str, Any] = {}
    escalated: bool
    escalation_triggered: bool = False
    escalation_reason: Optional[str] = None
    termination_reason: str = ""
    verification_enabled: bool = True
    verification_executed: bool = False
    final_verification_status: str = "not_run"
    verification_note: str = ""
    models_actually_called: List[str] = []
    model_call_roles: List[Dict[str, str]] = []
    actual_execution_steps: List[Dict[str, Any]] = []
    mode: str
    model_used: str
    latency_ms: float
    estimated_cost_usd: float
    input_tokens: int
    output_tokens: int
    steps: List[Dict[str, Any]]
    stage_timings: Dict[str, Any] = {}
    execution_graph: Dict[str, Any] = {}
    retrieved_context: str = ""
    retrieved_chunks: List[Dict[str, Any]] = []
    retrieval_meta: Dict[str, Any] = {}
    warnings: List[str] = []
    error: Optional[str] = None
