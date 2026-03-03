"""
Shared helpers: list adapter weight files in the adapters folder and prompt user to choose one.
When a checkpoint file is chosen (e.g. 0000200_adapters.safetensors), we expose it via a
temp directory so mlx_lm (which expects adapters.safetensors + adapter_config.json) can load it.
"""

import json
import os
import shutil
import tempfile


def get_adapter_choices(adapters_dir: str) -> list[tuple[str, str]]:
    """
    Return list of (label, filename) for each .safetensors in adapters_dir.
    Puts adapters.safetensors first (as "Latest"), then checkpoint files sorted by name.
    """
    if not os.path.isdir(adapters_dir):
        return []
    choices = []
    main = "adapters.safetensors"
    checkpoints = []
    for name in os.listdir(adapters_dir):
        if not (name.endswith(".safetensors") or name.endswith(".npz")):
            continue
        if name == main:
            choices.append(("Latest (adapters.safetensors)", name))
        else:
            checkpoints.append(name)
    for name in sorted(checkpoints):
        step = name.split("_")[0].lstrip("0") or "0"
        choices.append((f"Checkpoint (step {step})", name))
    return choices


def choose_adapter(adapters_dir: str, purpose: str = "use") -> tuple[str | None, str | None]:
    """
    List adapter files in adapters_dir, prompt user to choose one.
    Returns (adapter_path_to_use, temp_dir_or_None).
    adapter_path_to_use is the directory to pass to mlx_lm (either adapters_dir or a temp dir).
    If a temp dir was created, caller must cleanup (e.g. shutil.rmtree(temp_dir, ignore_errors=True)).
    """
    choices = get_adapter_choices(adapters_dir)
    if not choices:
        print(f"No adapter weight files found in: {adapters_dir}")
        return None, None

    print(f"Adapters in {adapters_dir}:\n")
    for i, (label, filename) in enumerate(choices, 1):
        print(f"  {i}. {label}  ({filename})")
    print()

    while True:
        try:
            raw = input(f"Choose adapter to {purpose} (or 'q' to quit): ").strip().lower()
            if raw == "q":
                return None, None
            idx = int(raw)
            if 1 <= idx <= len(choices):
                break
        except ValueError:
            pass
        print("Invalid choice. Enter a number from the list or 'q' to quit.")

    _, filename = choices[idx - 1]
    if filename == "adapters.safetensors":
        return adapters_dir, None

    # Use a temp dir with adapter_config.json + chosen file as adapters.safetensors
    config_src = os.path.join(adapters_dir, "adapter_config.json")
    if not os.path.isfile(config_src):
        print("adapter_config.json not found in adapter directory.")
        return None, None
    temp_dir = tempfile.mkdtemp(prefix="digitaltwin_adapter_")
    shutil.copy(config_src, os.path.join(temp_dir, "adapter_config.json"))
    shutil.copy(os.path.join(adapters_dir, filename), os.path.join(temp_dir, "adapters.safetensors"))
    return temp_dir, temp_dir


def get_base_model_from_config(adapters_dir: str) -> str | None:
    """Read base model path from adapters_dir/adapter_config.json."""
    path = os.path.join(adapters_dir, "adapter_config.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("model")
