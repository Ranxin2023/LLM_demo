"""Compare two prompts using OpenAI or Anthropic's native text APIs."""
import os
import time
from pathlib import Path

import streamlit as st
from anthropic import Anthropic, APIError
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

# Locate the .env file at the repository root, regardless of the working directory.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODELS = {
    "GPT-4o-mini (OpenAI, legacy)": ("OpenAI", "gpt-4o-mini", True),
    "GPT-6 Luna (OpenAI)": ("OpenAI", "gpt-6-luna", False),
    "Claude Haiku 5.5 (Anthropic)": ("Anthropic", "claude-haiku-5-5", False),
    "Claude Sonnet 5.6 (Anthropic)": ("Anthropic", "claude-sonnet-5-6", False),
    "Claude Opus 5.6 (Anthropic)": ("Anthropic", "claude-opus-5-6", False),
}

KEY_NAMES = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY"}


def generate_response(provider, model, prompt, system_prompt, temperature, max_tokens):
    """Route a single stateless prompt to the selected provider."""
    api_key = os.getenv(KEY_NAMES[provider])
    if not api_key:
        raise ValueError(f"Missing {KEY_NAMES[provider]}")

    start_time = time.perf_counter()

    if provider == "OpenAI":
        client = OpenAI(api_key=api_key)
        messages = []
        if system_prompt.strip():
            # Use developer instructions on the newer GPT model.
            role = "developer" if model == "gpt-6-luna" else "system"
            messages.append({"role": role, "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        params = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
        }
        if temperature is not None:
            params["temperature"] = temperature

        response = client.chat.completions.create(**params)
        choice = response.choices[0]
        content = choice.message.content or ""
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        stop_reason = choice.finish_reason

    elif provider == "Anthropic":
        client = Anthropic(api_key=api_key)

        params = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }

        # Claude expects system instructions at the top level, not in messages.
        if system_prompt.strip():
            params["system"] = system_prompt

        # The Claude models in this menu do not accept custom temperature.
        response = client.messages.create(**params)

        # Extract answer text only, ignoring non-text blocks such as thinking.
        content = "\n".join(
            block.text for block in response.content if block.type == "text"
        )
        usage = response.usage
        # Include cached input tokens if the API reports any.
        input_tokens = (
            usage.input_tokens
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0)
        )
        output_tokens = usage.output_tokens
        stop_reason = response.stop_reason
    else:
        raise ValueError("Unsupported provider")

    return {
        "provider": provider,
        "model": model,
        "content": content,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency": time.perf_counter() - start_time,
        "stop_reason": stop_reason,
    }


def display_result(result):
    st.caption(f'{result["provider"]} · {result["model"]}')
    if result["content"]:
        st.markdown(result["content"])
    else:
        st.warning("No answer text returned. Try a higher output token limit.")
    if result["stop_reason"] in ("length", "max_tokens"):
        st.warning("The model reached the output token limit.")

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Input Tokens", result["input_tokens"])
    m2.metric("Output Tokens", result["output_tokens"])
    m3, m4 = st.columns(2)
    m3.metric("Total Tokens", result["total_tokens"])
    m4.metric("Latency", f'{result["latency"]:.2f}s')
    st.caption(f'Stop reason: {result["stop_reason"]}')


def main():
    st.set_page_config(page_title="Prompt Engineering Playground", layout="wide")
    st.title("Prompt Engineering Playground")
    st.write("Compare two prompts using the same selected language model.")

    with st.sidebar:
        st.header("Model Configuration")
        selected_model = st.selectbox("Model", list(MODELS))
        provider, model, supports_temperature = MODELS[selected_model]
        st.caption(f"API provider: {provider}\n\nModel ID: {model}")

        if supports_temperature:
            temperature = st.slider("Temperature", 0.0, 2.0, 0.0, 0.1)
        else:
            temperature = None
            st.caption("Temperature is not sent for this model; API defaults apply.")

        max_tokens = st.slider("Maximum Output Tokens", 100, 16000, 1000, 100)

        if model == "gpt-4o-mini":
            st.warning("Legacy model: scheduled for retirement on January 14, 2027. GPT-6 Luna is the suggested replacement.")
        if model == "claude-opus-5-6":
            st.caption("Opus 5.6 requires an eligible data-retention configuration and can cost more than Haiku or Sonnet.")
        key_name = KEY_NAMES[provider]
        key_available = bool(os.getenv(key_name))
        if key_available:
            st.success(f"{key_name} is configured.")
        else:
            st.warning(f"Set {key_name} in the project-root .env file.")

    col1, col2 = st.columns(2)
    with col1:
        st.header("Prompt A")
        system_a = st.text_area("System Prompt A", height=100)
        prompt_a = st.text_area("User Prompt A", height=300)
    with col2:
        st.header("Prompt B")
        system_b = st.text_area("System Prompt B", height=100)
        prompt_b = st.text_area("User Prompt B", height=300)

    st.caption("Generate and Compare sends two potentially billable API requests. No external tools are connected.")

    if st.button("Generate and Compare", type="primary"):
        # Remove previous results so failed calls cannot display stale answers.
        for key in ("result_a", "result_b", "error_a", "error_b"):
            st.session_state.pop(key, None)

        if not key_available:
            st.error(f"Please configure {key_name} and restart Streamlit.")
        elif not prompt_a.strip() or not prompt_b.strip():
            st.warning("Please enter both user prompts.")
        else:
            for label, prompt, system in (
                ("a", prompt_a, system_a),
                ("b", prompt_b, system_b),
            ):
                try:
                    with st.spinner(f"Generating Response {label.upper()}..."):
                        st.session_state[f"result_{label}"] = generate_response(
                            provider, model, prompt, system, temperature, max_tokens
                        )
                except (OpenAIError, APIError, ValueError) as exc:
                    # Avoid displaying request bodies or sensitive headers.
                    status = getattr(exc, "status_code", None)
                    detail = f" (HTTP {status})" if status else ""
                    st.session_state[f"error_{label}"] = (
                        f"{provider} request failed: {type(exc).__name__}{detail}. "
                        "Check API access, billing, model availability, and token limits."
                    )

    result_col1, result_col2 = st.columns(2)
    for label, column in (("a", result_col1), ("b", result_col2)):
        with column:
            if f"result_{label}" in st.session_state:
                st.subheader(f"Response {label.upper()}")
                display_result(st.session_state[f"result_{label}"])
            elif f"error_{label}" in st.session_state:
                st.error(st.session_state[f"error_{label}"])

    st.caption("Token counts are provider-reported and may include reasoning or cached tokens. "
               "Different providers use different tokenizers. Latency includes the API request.")


if __name__ == "__main__":
    main()
