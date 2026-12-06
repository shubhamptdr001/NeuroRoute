import base64
import hashlib
import json
import sys
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as backend_config  # noqa: E402
from backend.benchmark import benchmark_to_csv, benchmark_to_json  # noqa: E402

st.set_page_config(
    page_title="NeuroRoute | Self-Optimizing AI Inference",
    page_icon="🧠",
    layout="wide",
)

st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("enable_verification", True)
st.session_state.setdefault("pdf_index_cache", {})
st.session_state.setdefault("benchmark_data", None)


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


st.markdown("# 🧠 NeuroRoute")
st.caption("Self-Optimizing AI Inference Architecture · Adaptive Routing, Vector RAG, Verification & Benchmarking")

health = {}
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
st.session_state.setdefault("auto_escalate", bool(health.get("auto_escalate", backend_config.AUTO_ESCALATE)))

with st.sidebar:
    st.header("Control center", anchor=False)
    if api_online:
        st.success("Backend connected", icon=":material/check_circle:")
    else:
        st.error("Backend offline — run RUN_NEUROROUTE.bat", icon=":material/error:")

    force_demo = st.toggle("Force demo mode", key="force_demo")
    verify = st.toggle("Enable verification", key="enable_verification")
    auto_escalate = st.toggle("Enable confidence escalation", key="auto_escalate")

    if force_demo:
        st.info("DEMO MODE — responses are simulated", icon=":material/science:")
    elif api_online and provider:
        st.success("LIVE MODE — Groq API active", icon=":material/bolt:")
        models = health.get("models") or {}
        st.caption(
            f"Small: `{models.get('small', '')}`\n\n"
            f"Advanced: `{models.get('advanced', '')}`\n\n"
            f"Vision: `{models.get('vision', '')}`"
        )
    elif api_online and not provider:
        st.error(
            "No valid GROQ_API_KEY configured in `.env`. Live requests will return a configuration error until a key is set.",
            icon=":material/key_off:",
        )
    else:
        st.warning("Waiting for backend `/health` response.", icon=":material/hourglass_empty:")

    st.caption(
        f"Build: UI `{backend_config.APP_BUILD_ID}` · API `{health.get('build_id', 'unknown')}`"
    )

    st.divider()
    st.subheader("RAG settings", anchor=False)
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
    st.caption(f"Embedding model: `{rag_cfg.get('embedding_model', backend_config.EMBEDDING_MODEL)}`")

tab_chat, tab_dashboard, tab_benchmark, tab_health = st.tabs(
    [
        ":material/chat: Playground",
        ":material/hub: Execution dashboard",
        ":material/compare_arrows: Benchmark",
        ":material/health_and_safety: System health & architecture",
    ]
)

with tab_chat:
    st.subheader("Ask NeuroRoute", anchor=False)
    st.caption(
        "Routes automatically across PATH A (Simple · GPT-OSS 20B), PATH B (Knowledge RAG), "
        "PATH C (Complex · GPT-OSS 120B), and PATH D (Deterministic Tool)."
    )

    col_pdf, col_img = st.columns(2)
    with col_pdf:
        uploaded_pdf = st.file_uploader("Upload PDF for FAISS Vector RAG", type=["pdf"], key="pdf")
    with col_img:
        uploaded_image = st.file_uploader(
            "Optional image for vision routing",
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
            with st.spinner("Extracting, chunking, and embedding PDF into FAISS index…"):
                try:
                    up_resp = requests.post(
                        f"{get_api_base_url()}/api/upload_pdf",
                        files={"file": (uploaded_pdf.name, pdf_bytes, "application/pdf")},
                        data={"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)},
                        timeout=120,
                    )
                    up_resp.raise_for_status()
                    st.session_state.pdf_index_cache[cache_key] = up_resp.json()
                except Exception as exc:
                    st.error(f"PDF indexing failed: {exc}")
        pdf_info = st.session_state.pdf_index_cache.get(cache_key)
        if pdf_info:
            if pdf_info.get("ok"):
                active_index_id = pdf_info["index_id"]
                active_source_name = pdf_info["source_name"]
                st.success(
                    f"Indexed `{active_source_name}`: {pdf_info['page_count']} pages → "
                    f"{pdf_info['chunk_count']} chunks ({pdf_info['retrieval_method']})",
                    icon=":material/description:",
                )
            for w in pdf_info.get("warnings", []):
                st.warning(w)

    QUICK_PROMPTS = {
        ":material/bolt: Simple: What is FedAvg?": "What is FedAvg?",
        ":material/calculate: Tool: Avg of 12, 18, 25, 30": "Calculate the average of 12, 18, 25 and 30.",
        ":material/psychology: Complex: FedAvg vs FedProx": "Analyze and compare FedAvg and FedProx architectures step by step.",
    }
    st.session_state.setdefault("_last_picked_chip", None)
    picked_chip = st.pills(
        "Example prompts",
        list(QUICK_PROMPTS.keys()),
        label_visibility="collapsed",
        key="quick_prompt_pills",
    )
    typed_query = st.chat_input(
        "Ask anything… e.g. What is FedAvg? or Analyze and compare FedAvg vs FedProx",
        key="chat_query",
    )
    chip_query = None
    if picked_chip != st.session_state._last_picked_chip:
        st.session_state._last_picked_chip = picked_chip
        if picked_chip:
            chip_query = QUICK_PROMPTS[picked_chip]
    query = typed_query or chip_query

    if query:
        image_data_url = None
        if uploaded_image:
            encoded = base64.b64encode(uploaded_image.getvalue()).decode("utf-8")
            mime = uploaded_image.type or "image/png"
            image_data_url = f"data:{mime};base64,{encoded}"

        payload = {
            "query": query,
            "source_name": active_source_name,
            "index_id": active_index_id,
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
            "top_k": int(top_k),
            "image_data_url": image_data_url,
            "force_demo": force_demo,
            "use_verification": verify,
            "auto_escalate": auto_escalate,
        }
        result = None
        with st.spinner("Estimating complexity, selecting route, and executing…"):
            try:
                response = api_post("/api/infer", payload)
                if not response.ok:
                    st.error(f"Request failed: {_extract_error_detail(response)}")
                else:
                    result = response.json()
                    st.session_state.last_result = result
                    st.session_state.history.append({
                        "request_id": result.get("request_id", ""),
                        "query": query,
                        "selected_path": result.get("final_path") or result.get("path_id", ""),
                        "route": result.get("route", []),
                        "model": result.get("final_model") or result.get("model_used", ""),
                        "result": result,
                    })
            except Exception as exc:
                st.error(f"Request failed: {exc}")

        if result:
            if result.get("mode") == "error":
                st.error(result.get("error") or result.get("answer") or "Inference failed.", icon=":material/error:")
            else:
                final_model = result.get("final_model") or result.get("model_used", "")
                initial_model = result.get("initial_model") or final_model
                final_path = result.get("final_path") or result.get("path_id", "")
                final_conf = result.get("final_confidence", result.get("confidence", 0.0))
                with st.container(border=True):
                    st.markdown(
                        f"**{result.get('path_name', final_path)}** · Mode: `{result['mode'].upper()}` · "
                        f"Final Model: `{final_model}`"
                    )
                    st.markdown(result["answer"])
                    st.caption(
                        f"ID: `{result.get('request_id', '')}` · "
                        f"Complexity: {result['complexity_level']} ({result['complexity_score']}/10) · "
                        f"Confidence: {final_conf:.0%} · "
                        f"Escalation: {'Yes' if result.get('escalation_triggered', result.get('escalated')) else 'No'} · "
                        f"Verification: {result.get('final_verification_status', 'not_run')} · "
                        f"Latency: {result['latency_ms']:.0f} ms · "
                        f"Tokens: {result['input_tokens']} in / {result['output_tokens']} out · "
                        f"Est. cost: ${result['estimated_cost_usd']:.6f}"
                    )
                if result.get("routing_reason"):
                    st.caption(f"Routing rationale: {result['routing_reason']}")
                if result.get("escalation_triggered", result.get("escalated")):
                    st.info(
                        f"Escalated ({initial_model} → {final_model}): {result.get('escalation_reason')}",
                        icon=":material/upgrade:",
                    )
                for warning in result.get("warnings", []):
                    st.warning(warning)

                if result.get("retrieved_chunks"):
                    with st.expander(
                        f"Retrieved document context ({len(result['retrieved_chunks'])} chunks · "
                        f"{result.get('retrieval_meta', {}).get('retrieval_method', 'rag')})"
                    ):
                        for i, chunk in enumerate(result["retrieved_chunks"], start=1):
                            st.markdown(
                                f"**Passage {i}** — Source: `{chunk.get('source', 'document')}` · "
                                f"Page: `{chunk.get('page', 'N/A')}` · Score: `{chunk.get('score', 0):.3f}`"
                            )
                            st.write(chunk.get("text", ""))
                            if i < len(result["retrieved_chunks"]):
                                st.divider()

    if st.session_state.history:
        st.divider()
        st.subheader("Request history", anchor=False)
        for item in reversed(st.session_state.history[-8:]):
            res = item["result"]
            req_id = item.get("request_id") or res.get("request_id", "")
            hist_model = item.get("model") or res.get("final_model") or res.get("model_used", "unknown")
            hist_path = item.get("selected_path") or res.get("final_path") or res.get("path_id", "")
            hist_route = item.get("route") or res.get("route", [])
            hist_conf = res.get("final_confidence", res.get("confidence", 0.0))
            label = f"[{req_id}] {item['query'][:70]} · {hist_path} · {hist_model} · {res.get('mode', '')}"
            with st.expander(label):
                if res.get("mode") == "error":
                    st.error(res.get("error") or res.get("answer"))
                else:
                    st.write(res["answer"])
                st.caption(
                    f"Request ID: `{req_id}` · Route: `{' → '.join(hist_route)}` · "
                    f"Initial: {res.get('initial_model', hist_model)} → Final: {hist_model} · "
                    f"Complexity {res['complexity_level']} ({res['complexity_score']}/10) · "
                    f"Escalated: {'Yes' if res.get('escalation_triggered', res.get('escalated')) else 'No'} · "
                    f"Verification: {res.get('final_verification_status', 'not_run')} · "
                    f"{res['latency_ms']} ms · confidence {hist_conf:.0%} · "
                    f"tokens {res['input_tokens']}+{res['output_tokens']}"
                )

with tab_dashboard:
    st.subheader("Live execution telemetry", anchor=False)
    result = st.session_state.last_result
    if not result:
        st.info("Run a query in the Playground tab to inspect routing, execution graph, confidence, and escalation telemetry.")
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
        with st.container(horizontal=True):
            st.metric("Complexity", f"{result['complexity_score']}/10", result["complexity_level"], border=True)
            st.metric("Final confidence", f"{final_conf:.0%}", f"Thresh {result.get('confidence_threshold', 0.72):.0%}", border=True)
            st.metric("Latency", f"{result['latency_ms']:.0f} ms", result["mode"].upper(), border=True)
            st.metric("Tokens", f"{total_tok:,}", f"{result['input_tokens']} in / {result['output_tokens']} out", border=True)
            st.metric("Est. cost", f"${result['estimated_cost_usd']:.6f}", "Escalated" if esc_flag else "Direct", border=True)

        col_route, col_esc = st.columns(2)
        with col_route:
            with st.container(border=True, height="stretch"):
                st.markdown("**Routing decision & models called**")
                st.write(f"Request ID: `{result.get('request_id', '')}`")
                st.write(f"Initial path: `{initial_path}` → Final path: `{final_path}`")
                st.write(f"Initial model: `{initial_model}` → Final model: `{final_model}`")
                called = result.get("models_actually_called") or [final_model]
                st.write(f"Models actually called: `{', '.join(called)}`")
                if result.get("routing_reason"):
                    st.caption(result["routing_reason"])
                for sig in result.get("complexity_signals", []):
                    st.write("•", sig)
        with col_esc:
            with st.container(border=True, height="stretch"):
                st.markdown("**Confidence, verification & escalation**")
                st.write(
                    f"Initial confidence: `{result.get('initial_confidence', final_conf):.0%}` → "
                    f"Final confidence: `{final_conf:.0%}`"
                )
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
                sig_dict = result.get("confidence_signals") or {}
                if sig_dict:
                    st.json(sig_dict, expanded=False)
                for reason in result.get("confidence_reasons", []):
                    st.write("•", reason)

        st.markdown("#### Dynamic computational graph")
        graph = result.get("execution_graph") or {}
        if graph.get("mermaid"):
            st.mermaid_chart(
                graph["mermaid"],
                alt="Dynamic computational execution graph showing completed and skipped nodes",
            )
        else:
            st.code("INPUT  →  " + "  →  ".join(result["route"]) + "  →  OUTPUT", language="text")

        st.markdown("#### Execution trace")
        trace_rows = graph.get("nodes") or result["steps"]
        st.dataframe(
            pd.DataFrame(trace_rows),
            width="stretch",
            hide_index=True,
            alt="Execution trace table showing each component node status, duration, and details",
        )

        if result.get("retrieved_chunks"):
            with st.expander("Retrieved document chunks"):
                st.dataframe(
                    pd.DataFrame(result["retrieved_chunks"]),
                    width="stretch",
                    hide_index=True,
                    alt="Retrieved document chunks with source, page, and similarity scores",
                )

with tab_benchmark:
    st.subheader("Fixed vs Adaptive benchmark engine", anchor=False)
    st.write(
        "Evaluates the same representative query suite across **Mode 1: Fixed Baseline (GPT-OSS 120B)** "
        "and **Mode 2: Adaptive NeuroRoute** across latency, tokens, estimated cost, and automated quality rubric."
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
        with st.spinner(f"Running {limit}-query Fixed vs Adaptive benchmark…"):
            try:
                resp = api_post(
                    "/api/benchmark",
                    {"force_demo": force_demo, "limit": limit, "use_verification": verify},
                    timeout=900,
                )
                if not resp.ok:
                    st.error(f"Benchmark failed: {_extract_error_detail(resp)}")
                else:
                    st.session_state.benchmark_data = resp.json()
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")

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
                f"(adaptive: {comp_s.get('adaptive_failures', 0)}, fixed: {comp_s.get('fixed_failures', 0)}). "
                "Failed rows are flagged with mode='error' and quality=0.0 rather than falling back to demo mode."
            )

        lat_pct = comp_s.get("latency_improvement_pct", 0.0)
        lat_dir = comp_s.get("latency_direction", "faster" if lat_pct > 0 else ("slower" if lat_pct < 0 else "equal"))
        lat_summary = comp_s.get("latency_summary") or (
            f"{abs(lat_pct):.2f}% {lat_dir} than fixed" if lat_dir != "equal" else "same as fixed"
        )
        lat_delta = 0 if lat_dir == "equal" else (f"-{abs(lat_pct):.2f}%" if lat_dir == "faster" else f"+{abs(lat_pct):.2f}%")
        lat_delta_color = "off" if lat_dir == "equal" else "inverse"

        cost_pct = comp_s.get("cost_reduction_pct", 0.0)
        cost_equal = abs(round(cost_pct, 2)) < 0.01
        cost_delta = 0 if cost_equal else f"{-cost_pct:+.2f}%"
        cost_color = "off" if cost_equal else "inverse"
        cost_summary = comp_s.get("cost_summary") or f"vs ${fixed_s.get('total_estimated_cost_usd', 0):.6f} fixed"

        qual_pct = comp_s.get("quality_delta_pct", 0.0)
        qual_equal = abs(round(qual_pct, 2)) < 0.01
        qual_delta = 0 if qual_equal else f"{qual_pct:+.2f}%"
        qual_color = "off" if qual_equal else "normal"

        tok_pct = comp_s.get("token_delta_pct", 0.0)

        with st.container(horizontal=True):
            st.metric(
                "Adaptive avg latency",
                f"{adaptive_s.get('avg_latency_ms', 0):.0f} ms",
                delta=lat_delta,
                delta_color=lat_delta_color,
                delta_description=lat_summary,
                help=f"Adaptive avg {adaptive_s.get('avg_latency_ms', 0):.2f} ms vs Fixed avg {fixed_s.get('avg_latency_ms', 0):.2f} ms.",
                border=True,
            )
            st.metric(
                "Median / P95 latency",
                f"{adaptive_s.get('median_latency_ms', 0):.0f} ms",
                delta=f"P95 {adaptive_s.get('p95_latency_ms', 0):.0f} ms",
                delta_color="off",
                delta_arrow="off",
                delta_description=f"Fixed med {fixed_s.get('median_latency_ms', 0):.0f} ms",
                border=True,
            )
            st.metric(
                "Est. total cost",
                f"${adaptive_s.get('total_estimated_cost_usd', 0):.6f}",
                delta=cost_delta,
                delta_color=cost_color,
                delta_description=cost_summary,
                help=(
                    f"Adaptive ${adaptive_s.get('total_estimated_cost_usd', 0):.8f} vs "
                    f"Fixed ${fixed_s.get('total_estimated_cost_usd', 0):.8f} (using configured MODEL_PRICING rates)."
                ),
                border=True,
            )
            st.metric(
                "Automated quality rubric",
                f"{adaptive_s.get('avg_quality', 0):.4f} vs {fixed_s.get('avg_quality', 0):.4f}",
                delta=qual_delta,
                delta_color=qual_color,
                delta_description="heuristic rubric (not human eval)",
                help=summary.get("quality_methodology", ""),
                border=True,
            )
            st.metric(
                "Escalation rate",
                f"{adaptive_s.get('escalation_rate_pct', 0):.1f}%",
                delta=f"{tok_pct:+.1f}% tok",
                delta_color="off",
                delta_arrow="off",
                delta_description=f"{adaptive_s.get('total_tokens', 0):,} vs {fixed_s.get('total_tokens', 0):,} tok",
                help=(
                    "Adaptive routing may use more total tokens due to GPT-OSS 20B reasoning tokens, "
                    "verification passes, and RAG citations while still keeping estimated USD cost lower."
                ),
                border=True,
            )

        df_rows = pd.DataFrame(rows)
        chart_df = df_rows[["query_id", "adaptive_latency_ms", "fixed_latency_ms"]].copy()
        cost_df = df_rows[["query_id", "adaptive_cost_usd", "fixed_cost_usd"]].copy()
        qual_df = df_rows[["query_id", "adaptive_quality", "fixed_quality"]].copy()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Latency comparison (ms)**")
            st.echarts_chart(
                {
                    "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"]},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ms"},
                    "series": [
                        {"type": "bar", "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_latency_ms"}},
                        {"type": "bar", "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_latency_ms"}},
                    ],
                },
                alt="Per-query latency comparison between Adaptive NeuroRoute and Fixed GPT-OSS 120B",
            )
        with c2:
            st.markdown("**Estimated cost comparison (USD)**")
            st.echarts_chart(
                {
                    "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"]},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": cost_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "USD"},
                    "series": [
                        {"type": "bar", "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_cost_usd"}},
                        {"type": "bar", "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_cost_usd"}},
                    ],
                },
                alt="Per-query estimated cost comparison between Adaptive NeuroRoute and Fixed GPT-OSS 120B",
            )

        st.markdown("**Automated quality rubric comparison (0.0–1.0)**")
        st.echarts_chart(
            {
                "legend": {"data": ["Adaptive NeuroRoute", "Fixed GPT-OSS 120B"]},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": qual_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "line", "name": "Adaptive NeuroRoute", "encode": {"x": "query_id", "y": "adaptive_quality"}},
                    {"type": "line", "name": "Fixed GPT-OSS 120B", "encode": {"x": "query_id", "y": "fixed_quality"}},
                ],
            },
            alt="Per-query answer quality score comparison between Adaptive and Fixed pipelines",
        )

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
            help="Inspect the original query, Adaptive and Fixed answers, route, model, term coverage, and missed terms captured in this benchmark run.",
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
                        with st.container(border=True, height="stretch"):
                            st.markdown("**Adaptive generated answer**")
                            a_ans = row.get("adaptive_answer")
                            if a_ans:
                                st.write(a_ans)
                            else:
                                st.caption("No generated answer captured for this benchmark row.")
                    with ans_col_f:
                        with st.container(border=True, height="stretch"):
                            st.markdown("**Fixed baseline generated answer**")
                            f_ans = row.get("fixed_answer")
                            if f_ans:
                                st.write(f_ans)
                            else:
                                st.caption("No generated answer captured for this benchmark row.")

        include_answers_csv = st.checkbox(
            "Include generated answer text in CSV export",
            value=False,
            key="export_csv_include_answers",
            help="Off by default. Enable to include full adaptive_answer and fixed_answer columns in exported CSV.",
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

        if summary.get("cost_disclaimer"):
            st.caption(summary["cost_disclaimer"])
        if summary.get("quality_methodology"):
            st.caption(summary["quality_methodology"])
        notes = summary.get("notes") or {}
        if notes.get("advanced_low_confidence_policy"):
            st.caption(notes["advanced_low_confidence_policy"])

with tab_health:
    st.subheader("System health & configuration", anchor=False)
    if api_online:
        st.json(health, expanded=True)
    else:
        st.error("Backend `/health` could not be reached.")

    st.subheader("Architecture workflow", anchor=False)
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