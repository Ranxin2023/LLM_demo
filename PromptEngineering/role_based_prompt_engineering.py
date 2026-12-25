import os
from contextlib import redirect_stdout
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Assumes this script is located in LLM_demo/PromptEngineering/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

OUTPUT_FILE = (
    PROJECT_ROOT
    / "output_results"
    / "PromptEngineering"
    / "role_based_prompt.md"
)


def role_based_prompt():
    print("# Role-Based Prompt Engineering")
    print()
    print(f"- **Model:** `{MODEL}`")
    print("- **Technique:** Role-Based Prompting")
    print("- **Objective:** Compare responses generated under different roles.")
    print()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY is missing from the project .env file."
        )

    client = OpenAI()

    user_prompt = "Explain how a neural network learns."

    system_prompt_a = """
You are an elementary school teacher.

Explain concepts using simple vocabulary and everyday analogies.

Assume the audience is 10 years old.
"""

    system_prompt_b = """
You are a machine learning professor.

Explain concepts using mathematical definitions
and technical terminology.

Assume the audience has a background
in linear algebra and calculus.
"""

    message_role = (
        "developer" if MODEL.startswith("gpt-6") else "system"
    )

    for title, system_prompt in [
        ("Prompt A - Elementary School Teacher", system_prompt_a),
        ("Prompt B - Machine Learning Professor", system_prompt_b),
    ]:
        print(f"## {title}")
        print()

        # System Prompt
        print("### System Prompt")
        print()
        print("```text")
        print(system_prompt.strip())
        print("```")
        print()

        # User Prompt
        print("### User Prompt")
        print()
        print("```text")
        print(user_prompt)
        print("```")
        print()

        # Call OpenAI API
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": message_role,
                    "content": system_prompt.strip()
                },
                {
                    "role": "user",
                    "content": user_prompt
                },
            ],
            max_completion_tokens=3000,
        )

        # Generated Response
        print("### Generated Response")
        print()
        print(response.choices[0].message.content or "[No text returned]")
        print()

        # Token Usage
        if response.usage:
            print("### Token Usage")
            print()
            print("| Metric | Value |")
            print("|--------|------:|")
            print(f"| Input Tokens | {response.usage.prompt_tokens} |")
            print(f"| Output Tokens | {response.usage.completion_tokens} |")
            print(f"| Total Tokens | {response.usage.total_tokens} |")
            print()

        print(f"**Stop Reason:** `{response.choices[0].finish_reason}`")
        print()
        print("---")
        print()


def redirect_role_based_output():
    # Create the output directory if it does not already exist.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f, redirect_stdout(f):
        role_based_prompt()

    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    redirect_role_based_output()