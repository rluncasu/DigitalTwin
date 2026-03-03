#!/usr/bin/env python3
"""
Prepare training data for MLX LoRA fine-tuning.
Reads training_data.jsonl and validation_data.jsonl, enriches each with the full
system prompt from system_prompt.txt, and writes train.jsonl and valid.jsonl.
"""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_INPUT = os.path.join(SCRIPT_DIR, "training_data.jsonl")
VALIDATION_INPUT = os.path.join(SCRIPT_DIR, "validation_data.jsonl")
SYSTEM_PROMPT_FILE = os.path.join(SCRIPT_DIR, "system_prompt.txt")
TRAIN_FILE = os.path.join(SCRIPT_DIR, "train.jsonl")
VALID_FILE = os.path.join(SCRIPT_DIR, "valid.jsonl")


def load_system_prompt():
    """Load the full system prompt from file."""
    with open(SYSTEM_PROMPT_FILE, "r") as f:
        return f.read().strip()


def load_jsonl(filepath):
    """Load JSONL file; return list of examples (each with 'messages')."""
    examples = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def enrich_with_full_system_prompt(examples, system_prompt):
    """
    Replace the short system prompt in each example with the full system prompt.
    This ensures the model learns to respond in context of the complete prompt.
    """
    enriched = []
    for example in examples:
        messages = example["messages"]
        new_messages = []
        for msg in messages:
            if msg["role"] == "system":
                new_messages.append({"role": "system", "content": system_prompt})
            else:
                new_messages.append(msg)
        enriched.append({"messages": new_messages})
    return enriched


def save_jsonl(data, filepath):
    """Save data as JSONL file."""
    with open(filepath, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    print("=" * 60)
    print("Digital Twin Training Data Preparation")
    print("=" * 60)

    print(f"\n📝 Loading system prompt from: {SYSTEM_PROMPT_FILE}")
    system_prompt = load_system_prompt()
    print(f"   System prompt length: {len(system_prompt)} chars")

    # Training data: training_data.jsonl -> train.jsonl
    print(f"\n📂 Loading training data from: {TRAINING_INPUT}")
    train_examples = load_jsonl(TRAINING_INPUT)
    print(f"   Found {len(train_examples)} training examples")
    print("   Enriching with full system prompt...")
    train_enriched = enrich_with_full_system_prompt(train_examples, system_prompt)
    save_jsonl(train_enriched, TRAIN_FILE)
    print(f"   💾 Saved: {TRAIN_FILE}")

    # Validation data: validation_data.jsonl -> valid.jsonl
    print(f"\n📂 Loading validation data from: {VALIDATION_INPUT}")
    valid_examples = load_jsonl(VALIDATION_INPUT)
    print(f"   Found {len(valid_examples)} validation examples")
    print("   Enriching with full system prompt...")
    valid_enriched = enrich_with_full_system_prompt(valid_examples, system_prompt)
    save_jsonl(valid_enriched, VALID_FILE)
    print(f"   💾 Saved: {VALID_FILE}")

    # Sample
    print(f"\n📋 Sample training example (first user question):")
    sample = train_enriched[0]["messages"]
    for msg in sample:
        if msg["role"] == "user":
            print(f"   User: {msg['content'][:100]}")
        elif msg["role"] == "assistant":
            print(f"   Assistant: {msg['content'][:100]}...")
            break

    print("\n✅ Data preparation complete!")
    print(f"\nNext step: Run fine-tuning (choose model, then train):")
    print(f"   python train.py")


if __name__ == "__main__":
    main()
