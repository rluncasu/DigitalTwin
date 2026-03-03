#!/usr/bin/env python3
"""Interactive test for the Digital Twin adapter.
Scans the adapter folder, prompts which adapter to test, and reads the base model from adapter_config.json.
"""

from mlx_lm import load, generate
import os
import shutil

from adapter_utils import choose_adapter, get_base_model_from_config

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPTER_PATH = os.path.join(SCRIPT_DIR, "adapters")
SYSTEM_PROMPT_FILE = os.path.join(SCRIPT_DIR, "system_prompt.txt")


def main():
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ Adapter directory not found: {ADAPTER_PATH}")
        return

    model_path = get_base_model_from_config(ADAPTER_PATH)
    if not model_path or not os.path.isdir(model_path):
        print("❌ Base model path missing or invalid in adapters/adapter_config.json")
        return

    adapter_to_use, temp_dir = choose_adapter(ADAPTER_PATH, purpose="test")
    if adapter_to_use is None:
        print("Aborted.")
        return

    try:
        with open(SYSTEM_PROMPT_FILE) as f:
            system_prompt = f.read().strip()

        print("Loading model + adapter...")
        model, tokenizer = load(model_path, adapter_path=adapter_to_use)
        print("✅ Model loaded!\n")

        print("=" * 60)
        print("  Radu Luncasu Digital Twin — Interactive Test")
        print("  Type your questions. Type 'quit' to exit.")
        print("=" * 60)

        while True:
            user_input = input("\n🎤 You: ").strip()
            if not user_input or user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ]

            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            response = generate(
                model, tokenizer, prompt=prompt, max_tokens=500, verbose=False
            )

            print(f"\n🤖 Radu: {response}")
    finally:
        if temp_dir and os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
