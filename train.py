#!/usr/bin/env python3
"""
Run LoRA fine-tuning: list MLX models in LM Studio directory, prompt to choose one,
update config, then run mlx_lm.lora.

Set DIGITALTWIN_ALLOW_VL=1 to include vision/VL models in the list and load with
strict=False (skips vision params so you can fine-tune the language part only).
"""

import os
import sys
import subprocess
import json
import types

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LMSTUDIO_ROOT = "/Volumes/Echo13SSD/lmstudio"
TRAIN_CONFIG = os.path.join(SCRIPT_DIR, "train_config.yaml")
ADAPTER_CONFIG = os.path.join(SCRIPT_DIR, "adapters", "adapter_config.json")

ALLOW_VL = os.environ.get("DIGITALTWIN_ALLOW_VL", "").strip().lower() in ("1", "true", "yes")


def is_mlx_model_dir(path: str) -> bool:
    """True if path is a directory that looks like an MLX model (config.json + weights)."""
    if not os.path.isdir(path):
        return False
    config = os.path.join(path, "config.json")
    if not os.path.isfile(config):
        return False
    # Prefer having at least one weight file
    for name in os.listdir(path):
        if name.startswith("model") and (name.endswith(".safetensors") or ".safetensors." in name):
            return True
    return True  # config.json alone is enough for some setups


def is_vision_or_vl_model(path: str) -> bool:
    """True if this model is vision/VL; such models are not supported for text-only LoRA training."""
    config_path = os.path.join(path, "config.json")
    if not os.path.isfile(config_path):
        return False
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    model_type = (config.get("model_type") or "").lower()
    if "_vl" in model_type or "vision" in model_type:
        return True
    if "vision_tower" in config or "vision_config" in config:
        return True
    # Check weight index for vision_tower (catches VL checkpoints with text-only config)
    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r") as f:
                index = json.load(f)
            for key in index.get("weight_map", {}).keys():
                if "vision_tower" in key or "vision_model" in key:
                    return True
        except (json.JSONDecodeError, OSError, KeyError):
            pass
    return False


def find_models(root: str) -> list[str]:
    """Recursively find all MLX model directories under root. Returns full paths."""
    root = os.path.normpath(root)
    if not os.path.isdir(root):
        return []
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        dirpath = os.path.normpath(dirpath)
        # Skip system/cache dirs
        dirnames[:] = [d for d in dirnames if d not in ("blobs", "manifests", ".git")]
        if dirpath == root:
            continue
        if is_mlx_model_dir(dirpath) and (ALLOW_VL or not is_vision_or_vl_model(dirpath)):
            found.append(dirpath)
            # Don't descend into model dirs
            dirnames.clear()
    return sorted(found)


def choose_model() -> str | None:
    """List models under LMSTUDIO_ROOT and prompt user to choose. Returns full path or None."""
    models = find_models(LMSTUDIO_ROOT)
    if not models:
        print(f"No MLX models found under {LMSTUDIO_ROOT}")
        print("A model directory should contain config.json and model*.safetensors.")
        if not ALLOW_VL:
            print("(Vision/VL models are excluded — set DIGITALTWIN_ALLOW_VL=1 to include them.)")
        return None

    if ALLOW_VL:
        print("Available models (including VL; vision params will be skipped when loading):\n")
    else:
        print("Available models (text-only; vision/VL excluded):\n")
    for i, path in enumerate(models, 1):
        label = path.replace(LMSTUDIO_ROOT, "").lstrip(os.sep)
        print(f"  {i}. {label}")
    print()

    while True:
        try:
            raw = input("Choose model number (or 'q' to quit): ").strip().lower()
            if raw == "q":
                return None
            idx = int(raw)
            if 1 <= idx <= len(models):
                return models[idx - 1]
        except ValueError:
            pass
        print("Invalid choice. Enter a number from the list or 'q' to quit.")


def update_yaml_model(filepath: str, model_path: str) -> None:
    """Set the model path in train_config.yaml (replace the line starting with 'model:')."""
    with open(filepath, "r") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("model:"):
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f'{indent}model: "{model_path}"\n'
            break
    with open(filepath, "w") as f:
        f.writelines(lines)


def update_adapter_config(filepath: str, model_path: str) -> None:
    """Set the model path in adapters/adapter_config.json."""
    with open(filepath, "r") as f:
        data = json.load(f)
    data["model"] = model_path
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def run_lora_allow_extra_weights():
    """Run LoRA training in-process with load_model(strict=False) so VL checkpoints work."""
    import yaml
    from mlx_lm import lora

    with open(TRAIN_CONFIG, "r") as f:
        config = yaml.safe_load(f)
    args = {**lora.CONFIG_DEFAULTS, **config}

    # Patch load_model to use strict=False so vision_tower params are skipped
    import mlx_lm.utils as utils
    _orig_load_model = utils.load_model
    def _load_model_strict_false(*a, **kw):
        kw["strict"] = False
        return _orig_load_model(*a, **kw)
    utils.load_model = _load_model_strict_false

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    print("\nRunning LoRA training (strict=False: extra vision params will be skipped).\n")
    lora.run(types.SimpleNamespace(**args))


def main():
    print("=" * 60)
    print("Digital Twin — LoRA training (choose base model)")
    print("=" * 60)
    if ALLOW_VL:
        print("(DIGITALTWIN_ALLOW_VL=1: including VL models, will load with strict=False)\n")

    model_path = choose_model()
    if not model_path:
        print("Aborted.")
        sys.exit(0)

    print(f"\nSelected: {model_path}")

    update_yaml_model(TRAIN_CONFIG, model_path)
    if os.path.isfile(ADAPTER_CONFIG):
        update_adapter_config(ADAPTER_CONFIG, model_path)

    print(f"Updated {TRAIN_CONFIG} (and adapter_config.json) with this model.")

    if ALLOW_VL:
        run_lora_allow_extra_weights()
    else:
        print("\nRunning: mlx_lm.lora --config train_config.yaml\n")
        rc = subprocess.call(
            [sys.executable, "-m", "mlx_lm.lora", "--config", TRAIN_CONFIG],
            cwd=SCRIPT_DIR,
        )
        sys.exit(rc if rc is not None else 0)


if __name__ == "__main__":
    main()
