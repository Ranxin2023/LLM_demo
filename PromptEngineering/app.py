import os
import time

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

# -----------------------------
# 1. Load Environment Variables
# -----------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(
    page_title="Prompt Engineering Playground",
    layout="wide"
)

if not api_key:
    st.error("OPENAI_API_KEY not found in .env")
    st.stop()

client = OpenAI(api_key=api_key)

MODEL = "gpt-4o-mini"

# -----------------------------
# 2. LLM Function
# -----------------------------

def generate_response(prompt, system_prompt, temperature, max_tokens):
    messages = []

    if system_prompt.strip():
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens
    )

    elapsed_time = time.perf_counter() - start_time

    return {
        "content": response.choices[0].message.content or "",
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "latency": elapsed_time
    }


# -----------------------------
# 3. User Interface
# -----------------------------

st.title("Prompt Engineering Playground")

st.caption(f"Model: {MODEL}")

st.write(
    "Compare different prompting techniques "
    "using the same underlying language model."
)

# -----------------------------
# 4. Model Configuration
# -----------------------------

with st.sidebar:
    st.header("Model Configuration")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.0,
        step=0.1
    )

    max_tokens = st.slider(
        "Maximum Output Tokens",
        min_value=100,
        max_value=4000,
        value=1000,
        step=100
    )

# -----------------------------
# 5. Prompt Input
# -----------------------------

col1, col2 = st.columns(2)

with col1:
    st.header("Prompt A")

    system_a = st.text_area(
        "System Prompt A",
        height=100,
        placeholder="Optional system instructions..."
    )

    prompt_a = st.text_area(
        "User Prompt A",
        height=300,
        placeholder="Enter your basic prompt..."
    )

with col2:
    st.header("Prompt B")

    system_b = st.text_area(
        "System Prompt B",
        height=100,
        placeholder="Optional system instructions..."
    )

    prompt_b = st.text_area(
        "User Prompt B",
        height=300,
        placeholder="Enter your engineered prompt..."
    )

# -----------------------------
# 6. Display Results
# -----------------------------

def display_result(result):
    st.markdown(result["content"])

    st.divider()

    m1, m2 = st.columns(2)

    m1.metric("Input Tokens", result["input_tokens"])
    m2.metric("Output Tokens", result["output_tokens"])

    m3, m4 = st.columns(2)

    m3.metric("Total Tokens", result["total_tokens"])
    m4.metric("Latency", f"{result['latency']:.2f}s")


# -----------------------------
# 7. Execute Prompts
# -----------------------------

if st.button("Generate and Compare", type="primary"):

    if not prompt_a.strip() or not prompt_b.strip():
        st.warning("Please enter both prompts.")

    else:
        for key, prompt, system in [
            ("result_a", prompt_a, system_a),
            ("result_b", prompt_b, system_b)
        ]:
            st.session_state.pop(key, None)

            try:
                with st.spinner(f"Generating {key}..."):
                    st.session_state[key] = generate_response(
                        prompt,
                        system,
                        temperature,
                        max_tokens
                    )

            except OpenAIError as e:
                st.error(f"API request failed: {type(e).__name__}")


# -----------------------------
# 8. Compare Responses
# -----------------------------

result_col1, result_col2 = st.columns(2)

with result_col1:
    if "result_a" in st.session_state:
        st.subheader("Response A")
        display_result(st.session_state["result_a"])

with result_col2:
    if "result_b" in st.session_state:
        st.subheader("Response B")
        display_result(st.session_state["result_b"])