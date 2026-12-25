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
    / "role_based_prompt.txt"
)


def role_based_prompt():
    print("Role-based prompt function...")
    print(f"Model: {MODEL}")

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is missing from the project .env file.")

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

    # The same model and user prompt are used for both roles.
    # Newer OpenAI reasoning models use developer instructions.
    message_role = "developer" if MODEL.startswith("gpt-6") else "system"

    for title, system_prompt in [
        ("Prompt A - Elementary School Teacher", system_prompt_a),
        ("Prompt B - Machine Learning Professor", system_prompt_b),
    ]:
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)

        print("\nSystem Prompt:")
        print(system_prompt.strip())

        print("\nUser Prompt:")
        print(user_prompt)

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": message_role, "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt},
            ],
            max_completion_tokens=3000,
        )

        print("\nGenerated Response:")
        print(response.choices[0].message.content or "[No text returned]")

        if response.usage:
            print("\nToken Usage:")
            print(f"Input tokens: {response.usage.prompt_tokens}")
            print(f"Output tokens: {response.usage.completion_tokens}")
            print(f"Total tokens: {response.usage.total_tokens}")

        print(f"Stop reason: {response.choices[0].finish_reason}")


def redirect_role_based_output():
    # Create the output directory if it does not already exist.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f, redirect_stdout(f):
        role_based_prompt()

    # This print is outside redirect_stdout, so it appears in the terminal.
    print(f"Results saved to: {OUTPUT_FILE}")

