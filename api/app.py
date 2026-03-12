# app.py

import streamlit as st
import requests
import time

# ----------------------------------------------------------------
# Page config
# ----------------------------------------------------------------
st.set_page_config(
    page_title="FinSight AI",
    page_icon="📈",
    layout="centered"
)

# ----------------------------------------------------------------
# API config
# ----------------------------------------------------------------
API_URL = "http://localhost:8000/query"

# ----------------------------------------------------------------
# Styling
# ----------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 20px 0;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-container {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------
# Header
# ----------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>📈 FinSight AI</h1>
    <p>Multi-Agent Financial Research Assistant</p>
    <p><small>Powered by SEC Filings, Earnings Data & Gemini AI</small></p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------
# Sidebar — info and example questions
# ----------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    FinSight AI answers financial research questions about:
    - **Apple (AAPL)**
    - **Microsoft (MSFT)**

    Data sources:
    - SEC 10-K and 10-Q filings (2020–2025)
    - Structured financial data
    - Earnings call transcripts
    """)

    st.divider()

    st.header("💡 Example Questions")

    example_questions = [
        "What was Apple's revenue in 2024 vs 2023?",
        "What are Microsoft's biggest risk factors?",
        "What was Microsoft's free cash flow last 2 quarters?",
        "How did Apple's profit margins change in 2024?",
        "What is Apple's current P/E ratio?",
        "Compare Apple and Microsoft net income for 2024",
    ]

    for q in example_questions:
        if st.button(q, use_container_width=True):
            st.session_state.selected_question = q

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
    <small>
    ⚠️ Free tier: ~3-4 questions per day on Gemini 2.5 Flash
    </small>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------------
# Initialize chat history
# ----------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_question" not in st.session_state:
    st.session_state.selected_question = None

# ----------------------------------------------------------------
# Display chat history
# ----------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show metadata for assistant messages
        if message["role"] == "assistant" and "metadata" in message:
            meta = message["metadata"]
            with st.expander("📊 Pipeline Details"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Category", meta.get("category", "N/A"))
                with col2:
                    st.metric("Time", f"{meta.get('elapsed_seconds', 0)}s")
                with col3:
                    approved = meta.get("approved", False)
                    st.metric("Approved", "✅" if approved else "❌")

                scores = meta.get("scores", {})
                if scores:
                    st.markdown("**Quality Scores:**")
                    score_cols = st.columns(4)
                    score_names = [
                        "faithfulness",
                        "relevance",
                        "completeness",
                        "clarity"
                    ]
                    for i, score_name in enumerate(score_names):
                        with score_cols[i]:
                            val = scores.get(score_name, 0)
                            st.metric(
                                score_name.capitalize(),
                                f"{val:.2f}"
                            )

# ----------------------------------------------------------------
# Handle selected example question from sidebar
# ----------------------------------------------------------------
if st.session_state.selected_question:
    prompt = st.session_state.selected_question
    st.session_state.selected_question = None
else:
    prompt = None

# ----------------------------------------------------------------
# Chat input
# ----------------------------------------------------------------
user_input = st.chat_input(
    "Ask a financial question about Apple or Microsoft..."
)

# Use either typed input or sidebar button click
if user_input:
    prompt = user_input

# ----------------------------------------------------------------
# Process the question
# ----------------------------------------------------------------
if prompt:
    # Add user message to chat
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Call the API and show response
    with st.chat_message("assistant"):
        with st.spinner("Running 6-agent pipeline..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": prompt},
                    timeout=120   # 2 min timeout — pipeline can be slow
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "No answer generated")

                    st.markdown(answer)

                    # Show pipeline details
                    with st.expander("📊 Pipeline Details"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                "Category",
                                data.get("category", "N/A")
                            )
                        with col2:
                            st.metric(
                                "Time",
                                f"{data.get('elapsed_seconds', 0)}s"
                            )
                        with col3:
                            approved = data.get("approved", False)
                            st.metric(
                                "Approved",
                                "✅" if approved else "❌"
                            )

                        scores = data.get("scores", {})
                        if scores:
                            st.markdown("**Quality Scores:**")
                            score_cols = st.columns(4)
                            score_names = [
                                "faithfulness",
                                "relevance",
                                "completeness",
                                "clarity"
                            ]
                            for i, name in enumerate(score_names):
                                with score_cols[i]:
                                    val = scores.get(name, 0)
                                    st.metric(
                                        name.capitalize(),
                                        f"{val:.2f}"
                                    )

                    # Save to chat history with metadata
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "metadata": data
                    })

                else:
                    error_msg = f"API error: {response.status_code}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })

            except requests.exceptions.Timeout:
                msg = (
                    "⏱️ Request timed out. "
                    "The pipeline is taking longer than expected. "
                    "Please try again."
                )
                st.warning(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg
                })

            except requests.exceptions.ConnectionError:
                msg = (
                    "🔌 Cannot connect to API. "
                    "Make sure the FastAPI server is running:\n\n"
                    "`uvicorn api.main:app --reload --port 8000`"
                )
                st.error(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg
                })

            except Exception as e:
                msg = f"Unexpected error: {str(e)}"
                st.error(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg
                })