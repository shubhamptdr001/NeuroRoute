from backend.complexity import estimate_complexity
from backend.planner import generate_plan
from modules.tool_engine import run_safe_tool
from modules.retrieval import retrieve_context

def test_easy_query_routes_small():
    c = estimate_complexity("What is Python?")
    p = generate_plan(c)
    assert c.level == "LOW"
    assert "small_llm" in p["route"]

def test_calculation_uses_tool():
    c = estimate_complexity("Calculate the average of 10, 20 and 30.")
    result = run_safe_tool("Calculate the average of 10, 20 and 30.")
    assert c.needs_tool and result["ok"] and result["result"] == 20

def test_document_request_uses_retrieval():
    c = estimate_complexity("Summarize this uploaded document", has_document=True)
    context, items = retrieve_context("The system uses adaptive routing.\n\nThe model selects tools dynamically.", "adaptive routing")
    assert c.needs_rag and context and items

def test_image_routes_vision():
    c = estimate_complexity("Describe this", has_image=True)
    assert c.needs_vision
    assert "vision_model" in generate_plan(c)["route"]

def test_complex_reasoning_routes_advanced():
    c = estimate_complexity("Analyze and compare federated learning architectures step by step")
    assert "advanced_llm" in generate_plan(c)["route"]

def test_empty_retrieval_is_safe():
    assert retrieve_context("", "anything") == ("", [])
