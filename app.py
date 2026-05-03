from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fedrunbook.demo_data import CLIENTS, INTENT_META, get_client_docs
from fedrunbook.llm_backends import SUPPORTED_BACKENDS, get_backend_name
from fedrunbook.paths import ASSETS_DIR, GLOBAL_MODEL_PATH, METRICS_PATH
from fedrunbook.service import (
    answer_question,
    compute_client_metrics,
    load_last_log,
    load_metrics,
    readme_markdown_snippet,
    run_federated_training,
)

st.set_page_config(
    page_title="Federated Incident Response Assistant",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .small-note {color: #6b7280; font-size: 0.92rem;}
    .card {
        border: 1px solid rgba(120,120,120,0.18);
        border-radius: 16px;
        padding: 1rem 1rem 0.7rem 1rem;
        background: rgba(250,250,250,0.03);
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Federated Incident Response Assistant")
st.caption("A local demo of federated intent classification, client-side runbook retrieval, and configurable LLM-backed answer generation.")

overview_tab, training_tab, client_tab, chat_tab, assets_tab = st.tabs(
    ["Overview", "Training Dashboard", "Client Explorer", "Chat Demo", "README Assets"]
)

with overview_tab:
    col_left, col_right = st.columns([1.3, 1.0], gap="large")
    with col_left:
        st.subheader("What this demo shows")
        st.markdown(
            """
            - 3 simulated organizations keep their raw support data local.
            - Flower trains a shared intent classifier with federated averaging.
            - Each client has its own private runbooks and jargon.
            - The chat demo combines the federated classifier with local retrieval and a DSPy answer layer.
            - You can keep the repo fully local with the **template** backend, or switch to **Ollama** / **NeMo Agent Toolkit** later.
            """
        )
        metrics = load_metrics()
        if metrics:
            latest = metrics[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Latest round", int(latest["round"]))
            c2.metric("Global accuracy", f"{latest['server_eval_metrics'].get('accuracy', 0.0):.3f}")
            c3.metric("Global loss", f"{latest['server_eval_metrics'].get('loss', 0.0):.3f}")
        else:
            st.info("No training artifacts yet. Run the Flower simulation from the Training Dashboard tab.")

    with col_right:
        architecture_path = ASSETS_DIR / "architecture.png"
        if architecture_path.exists():
            st.image(str(architecture_path), caption="System architecture")

    privacy_path = ASSETS_DIR / "privacy_flow.png"
    if privacy_path.exists():
        st.image(str(privacy_path), caption="What moves vs what stays local")

with training_tab:
    st.subheader("Run a local 3-client Flower simulation")
    c1, c2, c3, c4 = st.columns(4)
    rounds = c1.slider("Server rounds", min_value=2, max_value=15, value=6, step=1)
    local_epochs = c2.slider("Local epochs", min_value=1, max_value=5, value=2, step=1)
    learning_rate = c3.number_input("Learning rate", min_value=0.001, max_value=1.0, value=0.05, step=0.01)
    run_button = c4.button("Run federated training", type="primary")

    if run_button:
        with st.spinner("Running Flower from the project root..."):
            result = run_federated_training(
                num_server_rounds=rounds,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
            )
        if result["success"]:
            st.success("Training completed and artifacts were refreshed.")
        else:
            st.error(f"Flower exited with code {result['returncode']}. See the captured log below.")
        st.code(result["combined"][-8000:] if result["combined"] else "No output captured.", language="bash")

    metrics = load_metrics()
    if metrics:
        df = pd.DataFrame(metrics)
        server_df = pd.DataFrame(df["server_eval_metrics"].tolist()).add_prefix("server_")
        client_df = pd.DataFrame(df["client_eval_metrics"].tolist()).add_prefix("client_")
        view = pd.concat([df[["round", "learning_rate"]], server_df, client_df], axis=1)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.line_chart(view.set_index("round")[["server_accuracy", "client_eval_acc"]], height=280)
        with c_chart2:
            st.line_chart(view.set_index("round")[["server_loss", "client_eval_loss"]], height=280)
        st.dataframe(view, use_container_width=True)
    else:
        st.info("Metrics will appear here after the first successful Flower run.")

    last_log = load_last_log()
    if last_log:
        with st.expander("Last captured Flower log"):
            st.code(last_log[-12000:], language="bash")

with client_tab:
    client_id = st.selectbox("Client", options=list(CLIENTS.keys()), format_func=lambda key: CLIENTS[key]["display_name"])
    client_metrics = compute_client_metrics().get(client_id, {})
    metric_cols = st.columns(3)
    metric_cols[0].metric("Validation accuracy", f"{client_metrics.get('val_accuracy', 0.0):.3f}")
    metric_cols[1].metric("Validation loss", f"{client_metrics.get('val_loss', 0.0):.3f}")
    metric_cols[2].metric("Validation examples", client_metrics.get("num_examples", 0))

    st.markdown(f"**Description:** {CLIENTS[client_id]['description']}")
    st.markdown("**Local runbooks**")
    for doc in get_client_docs(client_id):
        with st.expander(doc["title"]):
            st.text(doc["content"])

    st.markdown("**Sample local tickets**")
    for q in client_metrics.get("sample_questions", []):
        st.code(q)

with chat_tab:
    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        selected_client = st.selectbox(
            "Route question as client",
            options=list(CLIENTS.keys()),
            key="chat_client",
            format_func=lambda key: CLIENTS[key]["display_name"],
        )
        backend_options = list(SUPPORTED_BACKENDS)
        configured_backend = get_backend_name()
        backend = st.selectbox(
            "Answer backend",
            options=backend_options,
            index=backend_options.index(configured_backend),
            help="The classifier and retrieval always run locally. This setting only changes the answer generation layer.",
        )
        default_q = "How do I recover when the main service is unhealthy and jobs are not moving?"
        question = st.text_area("Question", value=default_q, height=130)
        ask = st.button("Generate answer", type="primary")

    with right:
        if ask and question.strip():
            response = answer_question(client_id=selected_client, question=question, backend=backend)
            st.markdown(f"### {response['client_name']}")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Predicted intent", response["predicted_intent_display"])
            mc2.metric("Confidence", f"{response['confidence']:.3f}")
            mc3.metric("Escalation team", response["escalation_team"])

            st.markdown("**Answer**")
            st.markdown(response["answer"])
            st.caption(f"Backend used: {response['backend_used']}")

            probs = pd.DataFrame(response["probabilities"], columns=["intent", "probability"])
            st.bar_chart(probs.set_index("intent"), height=220)

            st.markdown("**Retrieved local documents**")
            for doc in response["docs"]:
                st.markdown(
                    f"""<div class="card"><strong>{doc['title']}</strong><br/>
                    score={doc['score']:.3f}<br/><br/>{doc['excerpt']}</div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Pick a client, choose a backend, and ask a question.")

with assets_tab:
    st.subheader("Reusable project visuals")
    for asset_name in ["architecture.png", "federated_rounds.gif", "ui_mock.png", "privacy_flow.png"]:
        asset_path = ASSETS_DIR / asset_name
        if asset_path.exists():
            st.image(str(asset_path), caption=asset_name)
    st.markdown("**Markdown snippet**")
    st.code(readme_markdown_snippet(), language="markdown")
