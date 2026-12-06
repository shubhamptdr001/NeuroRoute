import base64
import hashlib
import sys
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as backend_config  
from backend.benchmark import benchmark_to_csv, benchmark_to_json  
from frontend.components import (  
    confidence_meter,
    metric_tile,
    path_badge,
    status_dot,
    tile,
)
from frontend.styles import inject_styles  

st.set_page_config(
    page_title="NeuroRoute | Self-Optimizing AI Inference",
    page_icon="🫟",
    layout="wide",
)

inject_styles()

# ---- Session State Initialization ----
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("enable_verification", True)
st.session_state.setdefault("pdf_index_cache", {})
st.session_state.setdefault("benchmark_data", None)
st.session_state.setdefault("playground_query", "")


# ---- Backend API Helpers ----
def get_api_base_url() -> str:
    backend_config.refresh_if_env_changed()
    return backend_config.API_BASE_URL


def api_get(path: str):
    return requests.get(f"{get_api_base_url()}{path}", timeout=4)


def api_post(path: str, payload=None, timeout: int = 180):
    eff_timeout = max(timeout, backend_config.REQUEST_TIMEOUT + 30)
    return requests.post(f"{get_api_base_url()}{path}", json=payload, timeout=eff_timeout)


def _extract_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except Exception:
        pass
    return response.text[:300] or f"HTTP {response.status_code}"


# ---- Health Check ----
health: dict = {}
try:
    health_resp = api_get("/health")
    health_resp.raise_for_status()
    health = health_resp.json()
    api_online = health.get("status") == "ok"
    provider = bool(health.get("provider_configured", False))
except Exception:
    api_online, provider = False, False

app_mode = str(health.get("app_mode") or backend_config.APP_MODE or "auto").lower()
st.session_state.setdefault("force_demo", app_mode == "demo")
st.session_state.setdefault(
    "auto_escalate",
    bool(health.get("auto_escalate", backend_config.AUTO_ESCALATE)),
)
st.session_state.setdefault("pg_force_demo", st.session_state.force_demo)
st.session_state.setdefault("pg_enable_verification", st.session_state.enable_verification)


def _sync_from_sidebar() -> None:
    st.session_state.pg_force_demo = st.session_state.force_demo
    st.session_state.pg_enable_verification = st.session_state.enable_verification


def _sync_from_playground() -> None:
    st.session_state.force_demo = st.session_state.pg_force_demo
    st.session_state.enable_verification = st.session_state.pg_enable_verification


# ---- Sidebar (White, Grouped Tiles) ----
with st.sidebar:
    st.markdown('<div class="nr-sidebar-heading">Connection & Mode</div>', unsafe_allow_html=True)
    with st.container(border=True):
        if api_online:
            st.markdown(status_dot("green", "Backend Connected"), unsafe_allow_html=True)
        else:
            st.markdown(status_dot("red", "Backend Offline"), unsafe_allow_html=True)
            st.caption("Run `RUN_NEUROROUTE.bat` to start FastAPI.")

        if st.session_state.force_demo:
            st.markdown(status_dot("amber", "Demo Mode (Simulated)"), unsafe_allow_html=True)
        elif api_online and provider:
            st.markdown(status_dot("green", "Live Mode (Groq Active)"), unsafe_allow_html=True)
        elif api_online and not provider:
            st.markdown(status_dot("red", "Missing GROQ_API_KEY"), unsafe_allow_html=True)
        else:
            st.markdown(status_dot("amber", "Waiting for /health"), unsafe_allow_html=True)

    st.markdown('<div class="nr-sidebar-heading">Inference Controls</div>', unsafe_allow_html=True)
    with st.container(border=True):
        force_demo = st.toggle(
            "Force demo mode",
            key="force_demo",
            on_change=_sync_from_sidebar,
        )
        verify = st.toggle(
            "Enable verification",
            key="enable_verification",
            on_change=_sync_from_sidebar,
        )
        auto_escalate = st.toggle(
            "Enable confidence escalation",
            key="auto_escalate",
        )

    st.markdown('<div class="nr-sidebar-heading">RAG Settings</div>', unsafe_allow_html=True)
    with st.container(border=True):
        rag_cfg = health.get("rag") or {}
        chunk_size = st.number_input(
            "Chunk size (chars)",
            min_value=200,
            max_value=3000,
            value=int(rag_cfg.get("chunk_size", backend_config.RAG_CHUNK_SIZE)),
            step=100,
            key="rag_chunk_size",
        )
        chunk_overlap = st.number_input(
            "Chunk overlap (chars)",
            min_value=0,
            max_value=800,
            value=int(rag_cfg.get("chunk_overlap", backend_config.RAG_CHUNK_OVERLAP)),
            step=50,
            key="rag_chunk_overlap",
        )
        top_k = st.slider(
            "Top-K retrieved chunks",
            min_value=1,
            max_value=10,
            value=int(rag_cfg.get("top_k", backend_config.RAG_TOP_K)),
            key="rag_top_k",
        )
        st.caption(f"Embedder: `{rag_cfg.get('embedding_model', backend_config.EMBEDDING_MODEL)}`")

    st.markdown('<div class="nr-sidebar-heading">Request History</div>', unsafe_allow_html=True)
    sidebar_history_slot = st.empty()

    st.markdown('<div class="nr-sidebar-heading">Build Info</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.caption(
            f"UI `{backend_config.APP_BUILD_ID}` · API `{health.get('build_id', 'unknown')}`"
        )


# ---- Hero Header & Top Stat Tiles ----
st.markdown('<h1 class="nr-hero-title">🫟NeuroRoute</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="nr-hero-subtitle">Self-Optimizing AI Inference Architecture · Adaptive Routing, Vector RAG, Verification & Benchmarking</p>',
    unsafe_allow_html=True,
)

models_cfg = health.get("models") or {}
small_model_name = models_cfg.get("small", backend_config.SMALL_MODEL)
adv_model_name = models_cfg.get("advanced", backend_config.ADVANCED_MODEL)
mode_label = "Demo" if force_demo else ("Live" if (api_online and provider) else "Key Missing")

s1, s2, s3, s4 = st.columns(4)
with s1:
    metric_tile(
        "API Status",
        "Online" if api_online else "Offline",
        delta="FastAPI :8000" if api_online else "Disconnected",
        delta_tone="pos" if api_online else "neg",
    )
with s2:
    metric_tile(
        "Execution Mode",
        mode_label,
        delta="Simulated" if force_demo else ("Groq API" if provider else "Needs key"),
        delta_tone="neutral" if force_demo else ("pos" if provider else "neg"),
    )
with s3:
    metric_tile("Small Model", small_model_name, delta="PATH A / B / D", delta_tone="pos")
with s4:
    metric_tile("Advanced Model", adv_model_name, delta="PATH C / Escalation", delta_tone="pos")

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

# ---- Pill-Style Navigation Tabs ----
tab_chat, tab_dashboard, tab_benchmark, tab_health = st.tabs(
    [
        "Playground",
        "Execution Dashboard",
        "Benchmark",
        "System Health",
    ]
)


# ---- Helper: Execute Inference ----
def _run_inference(
    query_text: str,
    active_source_name: str,
    active_index_id: str | None,
    uploaded_image,
) -> dict | None:
    image_data_url = None
    if uploaded_image:
        encoded = base64.b64encode(uploaded_image.getvalue()).decode("utf-8")
        mime = uploaded_image.type or "image/png"
        image_data_url = f"data:{mime};base64,{encoded}"

    payload = {
        "query": query_text,
        "source_name": active_source_name,
        "index_id": active_index_id,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "top_k": int(top_k),
        "image_data_url": image_data_url,
        "force_demo": st.session_state.force_demo,
        "use_verification": st.session_state.enable_verification,
        "auto_escalate": st.session_state.auto_escalate,
    }
    try:
        response = api_post("/api/infer", payload)
        if not response.ok:
            detail = _extract_error_detail(response)
            st.error(f"Request failed: {detail}")
            st.toast(f"Inference failed: {detail}", icon=":material/error:")
            return None
        res = response.json()
        st.session_state.last_result = res
        st.session_state.history.append(
            {
                "request_id": res.get("request_id", ""),
                "query": query_text,
                "selected_path": res.get("final_path") or res.get("path_id", ""),
                "route": res.get("route", []),
                "model": res.get("final_model") or res.get("model_used", ""),
                "result": res,
            }
        )
        if res.get("mode") == "error":
            st.toast("Inference returned an error.", icon=":material/warning:")
        else:
            st.toast(
                f"Routed via {res.get('final_path') or res.get('path_id', 'NeuroRoute')}",
                icon=":material/check_circle:",
            )
        return res
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        st.toast(f"Request error: {exc}", icon=":material/error:")
        return None


# ============================================================================
# TAB 1: PLAYGROUND
# ============================================================================
with tab_chat:
    EXAMPLE_PROMPTS = [
        ("Simple QA", "What is Python?"),
        ("Math Tool", "Calculate the average of 12, 18, 25 and 30."),
        (
            "System Design",
            "Explain consistency, latency, and scalability trade-offs in a distributed rate limiter.",
        ),
        ("Document RAG", "Explain FedAvg using the uploaded document."),
    ]

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        with tile("Prompt & Context", "✨"):
            st.caption("Pick an example prompt or type your own query below.")
            chip_cols = st.columns(2)
            for idx, (chip_label, chip_prompt) in enumerate(EXAMPLE_PROMPTS):
                with chip_cols[idx % 2]:
                    if st.button(
                        chip_label,
                        key=f"example_chip_{idx}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        st.session_state.playground_query = chip_prompt

            query_box = st.text_area(
                "Query",
                key="playground_query",
                height=115,
                placeholder="Ask anything… e.g. Explain consistency, latency, and scalability trade-offs in a distributed rate limiter.",
            )

            up_col1, up_col2 = st.columns(2)
            with up_col1:
                uploaded_pdf = st.file_uploader(
                    "PDF for Vector RAG",
                    type=["pdf"],
                    key="pdf",
                )
            with up_col2:
                uploaded_image = st.file_uploader(
                    "Image for Vision",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="image",
                )

            active_index_id = None
            active_source_name = "uploaded_document"
            if uploaded_pdf and api_online:
                pdf_bytes = uploaded_pdf.getvalue()
                cache_key = hashlib.sha256(
                    pdf_bytes + f"|{int(chunk_size)}|{int(chunk_overlap)}".encode()
                ).hexdigest()[:16]
                if cache_key not in st.session_state.pdf_index_cache:
                    with st.spinner("Indexing PDF into FAISS…"):
                        try:
                            up_resp = requests.post(
                                f"{get_api_base_url()}/api/upload_pdf",
                                files={"file": (uploaded_pdf.name, pdf_bytes, "application/pdf")},
                                data={"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)},
                                timeout=120,
                            )
                            up_resp.raise_for_status()
                            st.session_state.pdf_index_cache[cache_key] = up_resp.json()
                            st.toast(f"Indexed {uploaded_pdf.name}", icon=":material/description:")
                        except Exception as exc:
                            st.error(f"PDF indexing failed: {exc}")
                pdf_info = st.session_state.pdf_index_cache.get(cache_key)
                if pdf_info:
                    if pdf_info.get("ok"):
                        active_index_id = pdf_info["index_id"]
                        active_source_name = pdf_info["source_name"]
                        st.success(
                            f"Indexed `{active_source_name}` ({pdf_info['page_count']}p → {pdf_info['chunk_count']} chunks)",
                            icon=":material/description:",
                        )
                    for w in pdf_info.get("warnings", []):
                        st.warning(w)

            tg1, tg2 = st.columns(2)
            with tg1:
                st.toggle(
                    "Verification pass",
                    key="pg_enable_verification",
                    on_change=_sync_from_playground,
                )
            with tg2:
                st.toggle(
                    "Demo mode",
                    key="pg_force_demo",
                    on_change=_sync_from_playground,
                )

            run_btn = st.button(
                "Run Inference",
                type="primary",
                key="run_inference_btn",
                use_container_width=True,
            )

    # Keep chat_input available for quick submission & AppTest integration compatibility
    chat_query = st.chat_input(
        "Quick ask… e.g.What is Tuple in Python? ",
        key="chat_query",
    )

    submitted_query = None
    if chat_query:
        submitted_query = chat_query
    elif run_btn and query_box.strip():
        submitted_query = query_box.strip()
    elif run_btn and not query_box.strip():
        st.warning("Please enter a query or select an example prompt first.")

    if submitted_query:
        with st.status("Running adaptive inference…", expanded=False) as status_box:
            _run_inference(submitted_query, active_source_name, active_index_id, uploaded_image)
            status_box.update(label="Inference complete", state="complete")

    with col_right:
        with tile("Inference Response", "💡"):
            res = st.session_state.last_result
            if not res:
                st.info("Submit a query on the left to inspect the routed answer, confidence meter, and model telemetry.")
            elif res.get("mode") == "error":
                st.error(res.get("error") or res.get("answer") or "Inference failed.", icon=":material/error:")
            else:
                final_model = res.get("final_model") or res.get("model_used", "")
                initial_model = res.get("initial_model") or final_model
                final_path = res.get("final_path") or res.get("path_id", "")
                final_conf = float(res.get("final_confidence", res.get("confidence", 0.0)))
                esc_triggered = bool(res.get("escalation_triggered", res.get("escalated", False)))

                badge_html = path_badge(final_path, res.get("path_name", final_path))
                esc_badge = (
                    '<span class="nr-badge" style="background-color:#FEF3C7;color:#92400E;">Escalated</span>'
                    if esc_triggered
                    else '<span class="nr-badge" style="background-color:#F3E8FF;color:#581C87;">Direct Route</span>'
                )
                st.markdown(
                    f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;margin-bottom:0.4rem;">'
                    f"{badge_html}"
                    f"{esc_badge}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"Final Model: `{final_model}` · Mode: `{res.get('mode', '').upper()}`")

                st.markdown(res["answer"])

                confidence_meter(final_conf, float(res.get("confidence_threshold", 0.72)))

                if esc_triggered:
                    st.info(
                        f"Escalated ({initial_model} → {final_model}): {res.get('escalation_reason')}",
                        icon=":material/upgrade:",
                    )

                for warning in res.get("warnings", []):
                    st.warning(warning)

                with st.expander("Routing rationale & verification details"):
                    st.caption(f"Request ID: `{res.get('request_id', '')}`")
                    if res.get("routing_reason"):
                        st.write(res["routing_reason"])
                    st.caption(
                        f"Verification: `{res.get('final_verification_status', 'not_run')}` · "
                        f"Route: `{' → '.join(res.get('route', []))}`"
                    )

                if res.get("retrieved_chunks"):
                    with st.expander(
                        f"Retrieved document context ({len(res['retrieved_chunks'])} chunks · "
                        f"{res.get('retrieval_meta', {}).get('retrieval_method', 'rag')})"
                    ):
                        for i, chunk in enumerate(res["retrieved_chunks"], start=1):
                            st.markdown(
                                f"**Passage {i}** — `{chunk.get('source', 'document')}` · "
                                f"Page `{chunk.get('page', 'N/A')}` · Score `{chunk.get('score', 0):.3f}`"
                            )
                            st.write(chunk.get("text", ""))
                            if i < len(res["retrieved_chunks"]):
                                st.divider()

    # Row of Metric Tiles below Playground columns
    res = st.session_state.last_result
    if res and res.get("mode") != "error":
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        total_tok = res.get("input_tokens", 0) + res.get("output_tokens", 0)
        with m1:
            metric_tile("Latency", f"{res.get('latency_ms', 0):.0f} ms", delta=res.get("mode", "").upper(), delta_tone="pos")
        with m2:
            metric_tile(
                "Tokens",
                f"{total_tok:,}",
                delta=f"{res.get('input_tokens', 0)} in / {res.get('output_tokens', 0)} out",
                delta_tone="neutral",
            )
        with m3:
            metric_tile(
                "Estimated Cost",
                f"${res.get('estimated_cost_usd', 0):.6f}",
                delta="Escalated" if res.get("escalation_triggered", res.get("escalated")) else "Direct",
                delta_tone="neutral",
            )
        with m4:
            metric_tile(
                "Complexity Score",
                f"{res.get('complexity_score', 0)}/10",
                delta=str(res.get("complexity_level", "LOW")),
                delta_tone="pos",
            )

    # Request History Tile
    if st.session_state.history:
        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        with tile("Request History", "🕘"):
            for item in reversed(st.session_state.history[-8:]):
                h_res = item["result"]
                req_id = item.get("request_id") or h_res.get("request_id", "")
                hist_model = item.get("model") or h_res.get("final_model") or h_res.get("model_used", "unknown")
                hist_path = item.get("selected_path") or h_res.get("final_path") or h_res.get("path_id", "")
                hist_route = item.get("route") or h_res.get("route", [])
                hist_conf = h_res.get("final_confidence", h_res.get("confidence", 0.0))
                label = f"[{req_id}] {item['query'][:68]} · {hist_path} · {hist_model}"
                with st.expander(label):
                    if h_res.get("mode") == "error":
                        st.error(h_res.get("error") or h_res.get("answer"))
                    else:
                        st.write(h_res["answer"])
                    st.caption(
                        f"Route: `{' → '.join(hist_route)}` · "
                        f"Complexity {h_res['complexity_level']} ({h_res['complexity_score']}/10) · "
                        f"Confidence {hist_conf:.0%} · {h_res['latency_ms']:.0f} ms · "
                        f"Tokens {h_res['input_tokens']}+{h_res['output_tokens']}"
                    )


# ============================================================================
# TAB 2: EXECUTION DASHBOARD
# ============================================================================
with tab_dashboard:
    result = st.session_state.last_result
    if not result:
        with tile("Live Execution Telemetry", "📊"):
            st.info("Run a query in the Playground tab to inspect routing, stage timings, execution graph, and escalation telemetry.")
    else:
        if result.get("mode") == "error":
            st.error(result.get("error") or "The last request ended with an error.")

        final_model = result.get("final_model") or result.get("model_used", "")
        initial_model = result.get("initial_model") or final_model
        initial_path = result.get("initial_path") or result.get("path_id", "")
        final_path = result.get("final_path") or result.get("path_id", "")
        final_conf = result.get("final_confidence", result.get("confidence", 0.0))
        esc_flag = bool(result.get("escalation_triggered", result.get("escalated", False)))
        total_tok = result["input_tokens"] + result["output_tokens"]

        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            metric_tile("Complexity", f"{result['complexity_score']}/10", delta=result["complexity_level"], delta_tone="neutral")
        with d2:
            metric_tile("Confidence", f"{final_conf:.0%}", delta=f"Thresh {result.get('confidence_threshold', 0.72):.0%}", delta_tone="pos")
        with d3:
            metric_tile("Latency", f"{result['latency_ms']:.0f} ms", delta=result["mode"].upper(), delta_tone="pos")
        with d4:
            metric_tile("Tokens", f"{total_tok:,}", delta=f"{result['input_tokens']} in / {result['output_tokens']} out", delta_tone="neutral")
        with d5:
            metric_tile("Est. Cost", f"${result['estimated_cost_usd']:.6f}", delta="Escalated" if esc_flag else "Direct", delta_tone="neutral")

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

        col_route, col_esc = st.columns(2, gap="large")
        with col_route:
            with tile("Routing Signals & Models", "🧭", height="stretch"):
                st.markdown(path_badge(final_path), unsafe_allow_html=True)
                st.write(f"Request ID: `{result.get('request_id', '')}`")
                st.write(f"Path: `{initial_path}` → `{final_path}`")
                st.write(f"Model: `{initial_model}` → `{final_model}`")
                called = result.get("models_actually_called") or [final_model]
                st.write(f"Models called: `{', '.join(called)}`")
                if result.get("routing_reason"):
                    st.caption(result["routing_reason"])
                for sig in result.get("complexity_signals", []):
                    st.write("•", sig)

        with col_esc:
            with tile("Confidence & Verification", "🛡️", height="stretch"):
                confidence_meter(final_conf, float(result.get("confidence_threshold", 0.72)))
                st.write(
                    f"Verification enabled: `{result.get('verification_enabled', True)}` · "
                    f"Executed: `{result.get('verification_executed', False)}` · "
                    f"Status: `{result.get('final_verification_status', 'not_run')}`"
                )
                if esc_flag:
                    st.info(result.get("escalation_reason") or "Escalated to advanced model")
                else:
                    st.caption(
                        result.get("termination_reason")
                        or result.get("escalation_reason")
                        or "No escalation triggered."
                    )
                for reason in result.get("confidence_reasons", []):
                    st.write("•", reason)
                sig_dict = result.get("confidence_signals") or {}
                if sig_dict:
                    with st.expander("Confidence signal breakdown"):
                        st.json(sig_dict, expanded=True)

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

        # Stage Timings + Token/Cost Breakdown (White + Green Palette)
        graph = result.get("execution_graph") or {}
        trace_rows = graph.get("nodes") or result.get("steps") or []
        chart_c1, chart_c2 = st.columns(2, gap="large")
        with chart_c1:
            with tile("Stage Timings (ms)", "⏱️"):
                if trace_rows:
                    stage_names = [str(r.get("label") or r.get("name") or r.get("id", "stage")) for r in trace_rows]
                    stage_ms = [float(r.get("duration_ms") if r.get("duration_ms") is not None else r.get("latency_ms", 0.0)) for r in trace_rows]
                    st.echarts_chart(
                        {
                            "backgroundColor": "#FFFFFF",
                            "color": ["#9333EA"],
                            "tooltip": {"trigger": "axis"},
                            "grid": {"left": "4%", "right": "4%", "bottom": "12%", "containLabel": True},
                            "xAxis": {"type": "category", "data": stage_names, "axisLabel": {"color": "#4B5563", "rotate": 15}},
                            "yAxis": {"type": "value", "name": "ms", "nameTextStyle": {"color": "#6B7280"}, "splitLine": {"lineStyle": {"color": "#F3E8FF"}}},
                            "series": [{"type": "bar", "data": stage_ms, "itemStyle": {"borderRadius": [6, 6, 0, 0]}}],
                        },
                        alt="Stage execution timings in milliseconds",
                    )
                else:
                    st.caption("No stage timing data available.")

        with chart_c2:
            with tile("Token & Cost Breakdown", "🪙"):
                st.echarts_chart(
                    {
                        "backgroundColor": "#FFFFFF",
                        "color": ["#D8B4FE", "#9333EA"],
                        "tooltip": {"trigger": "item"},
                        "legend": {"bottom": 0, "textStyle": {"color": "#4B5563"}},
                        "series": [
                            {
                                "type": "pie",
                                "radius": ["45%", "72%"],
                                "data": [
                                    {"value": int(result.get("input_tokens", 0)), "name": "Input Tokens"},
                                    {"value": int(result.get("output_tokens", 0)), "name": "Output Tokens"},
                                ],
                                "label": {"color": "#111827"},
                            }
                        ],
                    },
                    alt="Input vs Output token breakdown",
                )
                st.caption(f"Estimated request cost: `${result['estimated_cost_usd']:.6f}`")

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

        with tile("Dynamic Computational Graph", "🕸️"):
            if graph.get("mermaid"):
                st.mermaid_chart(
                    graph["mermaid"],
                    alt="Dynamic computational execution graph showing completed and skipped nodes",
                )
            else:
                st.code("INPUT  →  " + "  →  ".join(result["route"]) + "  →  OUTPUT", language="text")

        with st.expander("Verbose execution trace & retrieved chunks"):
            st.dataframe(
                pd.DataFrame(trace_rows),
                width="stretch",
                hide_index=True,
                alt="Execution trace table showing each component node status, duration, and details",
            )
            if result.get("retrieved_chunks"):
                st.dataframe(
                    pd.DataFrame(result["retrieved_chunks"]),
                    width="stretch",
                    hide_index=True,
                    alt="Retrieved document chunks with source, page, and similarity scores",
                )


# ============================================================================
# TAB 3: BENCHMARK
# ============================================================================
with tab_benchmark:
    with tile("Benchmark Controls", "⚡"):
        st.write(
            "Compare **Adaptive NeuroRoute** against **Fixed Baseline (GPT-OSS 120B)** "
            "across latency, tokens, estimated cost, and automated quality rubric."
        )
        b_col1, b_col2 = st.columns([2, 1], vertical_alignment="bottom")
        with b_col1:
            bench_scope = st.segmented_control(
                "Dataset scope",
                ["Quick sample (6 queries)", "Full suite (20 queries)"],
                default="Quick sample (6 queries)",
                key="bench_scope",
            )
        with b_col2:
            run_clicked = st.button(
                "Run benchmark",
                icon=":material/play_arrow:",
                type="primary",
                key="run_benchmark_btn",
                width="stretch",
            )

    limit = 6 if bench_scope == "Quick sample (6 queries)" else 20

    if run_clicked:
        with st.status(f"Running {limit}-query Fixed vs Adaptive benchmark…", expanded=False) as bench_status:
            try:
                resp = api_post(
                    "/api/benchmark",
                    {
                        "force_demo": st.session_state.force_demo,
                        "limit": limit,
                        "use_verification": st.session_state.enable_verification,
                    },
                    timeout=900,
                )
                if not resp.ok:
                    st.error(f"Benchmark failed: {_extract_error_detail(resp)}")
                    st.toast("Benchmark failed", icon=":material/error:")
                else:
                    st.session_state.benchmark_data = resp.json()
                    bench_status.update(label="Benchmark complete", state="complete")
                    st.toast(f"Completed {limit}-query benchmark", icon=":material/check_circle:")
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")
                st.toast(f"Benchmark error: {exc}", icon=":material/error:")

    bench = st.session_state.benchmark_data
    if bench and bench.get("results"):
        rows = bench["results"]
        summary = bench.get("summary") or {}
        adaptive_s = summary.get("adaptive", {})
        fixed_s = summary.get("fixed", {})
        comp_s = summary.get("comparison", {})

        if summary.get("mode") != "live":
            st.warning(
                "Benchmark executed in DEMO mode. Use LIVE mode for real Groq latency, token, cost, and quality measurements."
            )
        if comp_s.get("failure_count", 0) > 0:
            st.warning(
                f"{comp_s.get('failure_count', 0)} benchmark query check(s) reported provider errors "
                f"(adaptive: {comp_s.get('adaptive_failures', 0)}, fixed: {comp_s.get('fixed_failures', 0)})."
            )

        lat_pct = comp_s.get("latency_improvement_pct", 0.0)
        lat_dir = comp_s.get("latency_direction", "faster" if lat_pct > 0 else ("slower" if lat_pct < 0 else "equal"))
        lat_badge_txt = "Equal" if lat_dir == "equal" else (f"-{abs(lat_pct):.1f}% faster" if lat_dir == "faster" else f"+{abs(lat_pct):.1f}% slower")
        lat_tone = "pos" if lat_dir == "faster" else ("neg" if lat_dir == "slower" else "neutral")

        cost_pct = comp_s.get("cost_reduction_pct", 0.0)
        cost_tone = "pos" if cost_pct > 0.01 else ("neg" if cost_pct < -0.01 else "neutral")
        cost_badge_txt = f"{-cost_pct:+.1f}% vs fixed"

        qual_pct = comp_s.get("quality_delta_pct", 0.0)
        qual_tone = "pos" if qual_pct >= -0.01 else "neg"
        qual_badge_txt = f"{qual_pct:+.2f}% quality"

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        cmp_left, cmp_right = st.columns(2, gap="large")
        with cmp_left:
            with tile("Adaptive NeuroRoute", "🟢"):
                a1, a2 = st.columns(2)
                with a1:
                    metric_tile("Avg Latency", f"{adaptive_s.get('avg_latency_ms', 0):.0f} ms", delta=lat_badge_txt, delta_tone=lat_tone)
                with a2:
                    metric_tile("Est. Total Cost", f"${adaptive_s.get('total_estimated_cost_usd', 0):.6f}", delta=cost_badge_txt, delta_tone=cost_tone)
                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                a3, a4 = st.columns(2)
                with a3:
                    metric_tile("Avg Quality Rubric", f"{adaptive_s.get('avg_quality', 0):.4f}", delta=qual_badge_txt, delta_tone=qual_tone)
                with a4:
                    metric_tile("Escalation Rate", f"{adaptive_s.get('escalation_rate_pct', 0):.1f}%", delta=f"{adaptive_s.get('total_tokens', 0):,} tokens", delta_tone="neutral")

        with cmp_right:
            with tile("Fixed Baseline (GPT-OSS 120B)", "⚪"):
                f1, f2 = st.columns(2)
                with f1:
                    metric_tile("Avg Latency", f"{fixed_s.get('avg_latency_ms', 0):.0f} ms", delta=f"P95 {fixed_s.get('p95_latency_ms', 0):.0f} ms", delta_tone="neutral")
                with f2:
                    metric_tile("Est. Total Cost", f"${fixed_s.get('total_estimated_cost_usd', 0):.6f}", delta="Baseline", delta_tone="neutral")
                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                f3, f4 = st.columns(2)
                with f3:
                    metric_tile("Avg Quality Rubric", f"{fixed_s.get('avg_quality', 0):.4f}", delta="Baseline", delta_tone="neutral")
                with f4:
                    metric_tile("Total Tokens", f"{fixed_s.get('total_tokens', 0):,}", delta="100% Large Model", delta_tone="neutral")

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

        df_rows = pd.DataFrame(rows)
        chart_df = df_rows[["query_id", "adaptive_latency_ms", "fixed_latency_ms"]].copy()
        cost_df = df_rows[["query_id", "adaptive_cost_usd", "fixed_cost_usd"]].copy()
        qual_df = df_rows[["query_id", "adaptive_quality", "fixed_quality"]].copy()

        c1, c2 = st.columns(2, gap="large")
        with c1:
            with tile("Latency Comparison (ms)", "📈"):
                st.echarts_chart(
                    {
                        "backgroundColor": "#FFFFFF",
                        "color": ["#9333EA", "#9CA3AF"],
                        "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"], "textStyle": {"color": "#4B5563"}},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "category", "axisLabel": {"color": "#4B5563"}},
                        "yAxis": {"type": "value", "name": "ms", "splitLine": {"lineStyle": {"color": "#F3E8FF"}}},
                        "series": [
                            {"type": "bar", "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_latency_ms"}},
                            {"type": "bar", "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_latency_ms"}},
                        ],
                    },
                    alt="Per-query latency comparison between Adaptive NeuroRoute and Fixed GPT-OSS 120B",
                )
        with c2:
            with tile("Estimated Cost Comparison (USD)", "💵"):
                st.echarts_chart(
                    {
                        "backgroundColor": "#FFFFFF",
                        "color": ["#9333EA", "#9CA3AF"],
                        "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"], "textStyle": {"color": "#4B5563"}},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": cost_df},
                        "xAxis": {"type": "category", "axisLabel": {"color": "#4B5563"}},
                        "yAxis": {"type": "value", "name": "USD", "splitLine": {"lineStyle": {"color": "#F3E8FF"}}},
                        "series": [
                            {"type": "bar", "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_cost_usd"}},
                            {"type": "bar", "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_cost_usd"}},
                        ],
                    },
                    alt="Per-query estimated cost comparison between Adaptive NeuroRoute and Fixed GPT-OSS 120B",
                )

        with tile("Automated Quality Rubric Comparison (0.0–1.0)", "🎯"):
            st.echarts_chart(
                {
                    "backgroundColor": "#FFFFFF",
                    "color": ["#9333EA", "#9CA3AF"],
                    "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"], "textStyle": {"color": "#4B5563"}},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": qual_df},
                    "xAxis": {"type": "category", "axisLabel": {"color": "#4B5563"}},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "splitLine": {"lineStyle": {"color": "#F3E8FF"}}},
                    "series": [
                        {"type": "line", "smooth": True, "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_quality"}},
                        {"type": "line", "smooth": True, "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_quality"}},
                    ],
                },
                alt="Per-query answer quality score comparison between Adaptive and Fixed pipelines",
            )

        with tile("Per-Query Results & Export", "📋"):
            df_display = df_rows.drop(columns=["adaptive_answer", "fixed_answer"], errors="ignore")
            st.dataframe(
                df_display,
                width="stretch",
                hide_index=True,
                alt="Detailed per-query benchmark results comparing Adaptive NeuroRoute and Fixed Baseline",
            )

            show_answer_details = st.checkbox(
                "Show Benchmark Answer Details",
                value=False,
                key="show_benchmark_answer_details",
            )
            if show_answer_details:
                st.subheader("Benchmark answer details", anchor=False)
                for row in rows:
                    qid = row.get("query_id", "")
                    cat = row.get("category", "")
                    with st.container(border=True):
                        st.markdown(f"**{qid}** · `{cat}` — {row.get('query', '')}")
                        st.caption(
                            f"Adaptive path: `{row.get('adaptive_path', '')}` · "
                            f"Model: `{row.get('adaptive_model', '')}` · "
                            f"Verification: `{row.get('adaptive_verification_status', 'not_run')}` · "
                            f"Route: `{row.get('adaptive_route', '')}`"
                        )
                        if row.get("adaptive_verification_note"):
                            st.caption(f"Verification note: `{row.get('adaptive_verification_note')}`")
                        st.caption(
                            f"Adaptive quality: `{row.get('adaptive_quality', 0):.3f}` "
                            f"(coverage `{row.get('adaptive_term_coverage', 'n/a')}` · "
                            f"missed: `{row.get('adaptive_missed_terms') or 'None'}`) · "
                            f"Fixed quality: `{row.get('fixed_quality', 0):.3f}` "
                            f"(coverage `{row.get('fixed_term_coverage', 'n/a')}` · "
                            f"missed: `{row.get('fixed_missed_terms') or 'None'}`)"
                        )
                        ans_col_a, ans_col_f = st.columns(2)
                        with ans_col_a:
                            st.markdown("**Adaptive generated answer**")
                            st.write(row.get("adaptive_answer") or "No generated answer captured for this benchmark row.")
                        with ans_col_f:
                            st.markdown("**Fixed baseline generated answer**")
                            st.write(row.get("fixed_answer") or "No generated answer captured for this benchmark row.")

            include_answers_csv = st.checkbox(
                "Include generated answer text in CSV export",
                value=False,
                key="export_csv_include_answers",
            )
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "Export CSV",
                    data=benchmark_to_csv(rows, include_answers=include_answers_csv),
                    file_name="neuroroute_benchmark.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "Export JSON",
                    data=benchmark_to_json(bench),
                    file_name="neuroroute_benchmark.json",
                    mime="application/json",
                    icon=":material/download:",
                    width="stretch",
                )


# ============================================================================
# TAB 4: SYSTEM HEALTH
# ============================================================================
with tab_health:
    h1, h2, h3, h4 = st.columns(4)
    with h1:
        with tile("FastAPI Backend", "🔌"):
            st.markdown(
                status_dot("green" if api_online else "red", "Healthy (:8000)" if api_online else "Unreachable"),
                unsafe_allow_html=True,
            )
            st.caption(f"Service: `{health.get('service', 'NeuroRoute')}`")
    with h2:
        with tile("LLM Provider", "🔑"):
            if provider:
                st.markdown(status_dot("green", "Groq Key Configured"), unsafe_allow_html=True)
            elif api_online:
                st.markdown(status_dot("amber", "Demo / No Key"), unsafe_allow_html=True)
            else:
                st.markdown(status_dot("red", "Unknown"), unsafe_allow_html=True)
            st.caption(f"App mode: `{app_mode}`")
    with h3:
        with tile("Vector RAG", "📚"):
            rag_info = health.get("rag") or {}
            st.markdown(status_dot("green" if api_online else "amber", "FAISS + MiniLM"), unsafe_allow_html=True)
            st.caption(f"Chunk {rag_info.get('chunk_size', backend_config.RAG_CHUNK_SIZE)} · Top-K {rag_info.get('top_k', backend_config.RAG_TOP_K)}")
    with h4:
        with tile("Auto-Escalation", "🔄"):
            esc_on = bool(st.session_state.auto_escalate)
            st.markdown(
                status_dot("green" if esc_on else "amber", "Enabled" if esc_on else "Disabled"),
                unsafe_allow_html=True,
            )
            st.caption(f"Threshold: `{backend_config.CONFIDENCE_THRESHOLD}`")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    with tile("Architecture Workflow", "🏗️"):
        st.mermaid_chart(
            """flowchart TD
    A["Input (Query / PDF / Image)"] --> B["Complexity Estimator"]
    B --> C["Adaptive Router"]
    C -->|PATH A Simple| D1["Small LLM: GPT-OSS 20B"]
    C -->|PATH B Knowledge| D2["SentenceTransformer + FAISS Top-K -> LLM"]
    C -->|PATH C Complex| D3["Advanced LLM: GPT-OSS 120B + Verifier"]
    C -->|PATH D Tool| D4["Safe Python Tool -> LLM Explanation"]
    D1 --> E["Confidence Evaluation"]
    D2 --> E
    D3 --> E
    D4 --> E
    E -->|Below Threshold| F["Automatic Escalation to GPT-OSS 120B"]
    E -->|Sufficient| G["Final Response + Telemetry"]
    F --> G""",
            alt="NeuroRoute end-to-end adaptive inference architecture diagram",
        )
        st.markdown(
            """
**Key boundaries & honesty notes:**
- Confidence scores are heuristic composites of measurable signals, not calibrated probabilities.
- LLM-based verification flags potential gaps but does not guarantee factual correctness.
- USD cost values are estimated from configurable per-token rates in `backend/config.py`, not live provider invoices.
- Scanned image-only PDFs require external OCR before text retrieval can operate.
"""
        )

    with st.expander("Raw /health JSON payload"):
        if api_online:
            st.json(health, expanded=True)
        else:
            st.error("Backend `/health` could not be reached.")


# ---- Populate Sidebar Request History (after Playground updates session_state.history) ----
with sidebar_history_slot.container(border=True):
    hist_items = st.session_state.get("history") or []
    if not hist_items:
        st.caption("No requests yet.")
    else:
        total_hist = len(hist_items)
        for idx, item in enumerate(reversed(hist_items[-6:])):
            h_res = item.get("result") or {}
            h_path = item.get("selected_path") or h_res.get("final_path") or h_res.get("path_id", "")
            h_query = str(item.get("query", ""))
            short_q = h_query[:34] + ("…" if len(h_query) > 34 else "")
            if st.button(
                f"{short_q} · {h_path}",
                key=f"sidebar_hist_{total_hist}_{idx}",
                type="secondary",
                use_container_width=True,
                help=h_query,
            ):
                st.session_state.last_result = h_res
                st.session_state.playground_query = h_query
                st.rerun()
        if st.button("Clear history", key="sidebar_clear_history", type="secondary", use_container_width=True):
            st.session_state.history = []
            st.rerun()
