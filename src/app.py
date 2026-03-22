"""
Streamlit UI for Enterprise Agentic AI Workflow
Run: streamlit run src/app.py
"""

import os
import streamlit as st
from agents import EnterpriseAgentPipeline

st.set_page_config(
    page_title="Enterprise Agentic AI",
    page_icon="🤖",
    layout="wide"
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    openai_key = st.text_input("OpenAI API Key", type="password", help="sk-...")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])
    st.divider()
    st.markdown("### 🤖 Agent Pipeline")
    st.markdown("""
    **5-Agent Workflow:**
    1. 🗺️ **Planner** — breaks task into subtasks
    2. 🔍 **Research** — gathers information
    3. 📊 **Analyst** — generates insights
    4. ✍️ **Writer** — produces final report
    5. 🛡️ **Guardrail** — validates safety & accuracy
    """)
    st.divider()
    st.markdown("### 📋 Example Tasks")
    examples = [
        "Analyse the impact of large language models on enterprise productivity",
        "Research best practices for MLOps pipeline implementation",
        "Evaluate risks and benefits of deploying AI in healthcare",
        "Compare RAG vs fine-tuning approaches for enterprise AI",
    ]
    for ex in examples:
        if st.button(ex[:50] + "...", use_container_width=True):
            st.session_state.example_task = ex

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🤖 Enterprise Agentic AI Workflow")
st.caption("LangGraph · OpenAI · MLflow | Built by Sudheer Reddy Koki")

# Task input
default_task = st.session_state.get("example_task", "")
task = st.text_area(
    "Enter your task:",
    value=default_task,
    height=100,
    placeholder="e.g. Analyse the impact of generative AI on financial services compliance..."
)

run_btn = st.button("🚀 Run Agent Pipeline", type="primary", use_container_width=True)

# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    if not openai_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
    elif not task.strip():
        st.error("Please enter a task.")
    else:
        os.environ["OPENAI_API_KEY"] = openai_key

        if not st.session_state.pipeline or st.session_state.get("model") != model:
            st.session_state.pipeline = EnterpriseAgentPipeline(model=model)
            st.session_state.model = model

        # Progress tracking
        progress = st.progress(0)
        status = st.empty()

        agent_steps = [
            (0.2,  "🗺️ Planner Agent: Breaking task into subtasks..."),
            (0.4,  "🔍 Research Agent: Gathering information..."),
            (0.6,  "📊 Analyst Agent: Generating insights..."),
            (0.8,  "✍️ Writer Agent: Writing final report..."),
            (0.95, "🛡️ Guardrail Agent: Validating output..."),
        ]

        import threading
        result_container = {}

        def run_pipeline():
            import uuid
            thread_id = str(uuid.uuid4())[:8]
            result_container['result'] = st.session_state.pipeline.run(task, thread_id=thread_id)

        thread = threading.Thread(target=run_pipeline)
        thread.start()

        # Show progress while running
        for i, (prog, msg) in enumerate(agent_steps):
            import time
            time.sleep(1.5)
            progress.progress(prog)
            status.info(msg)

        thread.join()
        progress.progress(1.0)
        status.success("✅ Pipeline complete!")

        result = result_container.get('result', {})

        if result:
            st.session_state.history.append({"task": task, "result": result})

            # ── Results display ───────────────────────────────────────────────
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Latency", f"{result['metadata'].get('total_latency_ms', 0):.0f}ms")
            with col2:
                st.metric("Subtasks", len(result['subtasks']))
            with col3:
                st.metric("Guardrail", "✅ PASS" if result['validation_passed'] else "⚠️ FAIL")
            with col4:
                st.metric("Errors", len(result['errors']))

            st.divider()

            # Tabs for each agent output
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📋 Final Report", "🗺️ Subtasks", "🔍 Research", "📊 Analysis", "⏱️ Metrics"
            ])

            with tab1:
                st.markdown(result['final_output'])

            with tab2:
                for i, subtask in enumerate(result['subtasks'], 1):
                    st.markdown(f"**{i}.** {subtask}")

            with tab3:
                st.markdown(result['research'])

            with tab4:
                st.markdown(result['analysis'])

            with tab5:
                meta = result['metadata']
                metrics_data = {
                    "Agent": ["Planner", "Research", "Analyst", "Writer", "Guardrail", "TOTAL"],
                    "Latency (ms)": [
                        meta.get('planner_latency_ms', 0),
                        meta.get('research_latency_ms', 0),
                        meta.get('analyst_latency_ms', 0),
                        meta.get('writer_latency_ms', 0),
                        meta.get('guardrail_latency_ms', 0),
                        meta.get('total_latency_ms', 0),
                    ]
                }
                import pandas as pd
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
                st.caption(f"Guardrail result: {meta.get('guardrail_result', 'N/A')}")

# ── History ───────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.subheader("📚 Run History")
    for i, item in enumerate(reversed(st.session_state.history[-5:]), 1):
        with st.expander(f"Run {i}: {item['task'][:80]}..."):
            st.markdown(item['result']['final_output'][:500] + "...")
