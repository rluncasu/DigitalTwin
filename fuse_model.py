#!/usr/bin/env python3
"""
Fuse LoRA adapter weights back into the base model.
This creates a standalone model with the fine-tuned weights baked in.
Scans the adapter folder, prompts which adapter to fuse, and reads the base model from adapter_config.json.
"""

import subprocess
import sys
import os
import shutil

from adapter_utils import choose_adapter, get_base_model_from_config

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPTER_PATH = os.path.join(SCRIPT_DIR, "adapters")
# Default if not in config; output will be base name + "-RaduTwin"
LMSTUDIO_ROOT = "/Volumes/Echo13SSD/lmstudio"


def output_path_for_base(base_model: str) -> str:
    """Suggest a save path for the fused model (base path + -RaduTwin)."""
    return base_model.rstrip("/").rstrip("\\") + "-RaduTwin"


def fuse_model():
    """Fuse LoRA adapters into the base model."""
    print("=" * 60)
    print("Fusing LoRA Adapters into Base Model")
    print("=" * 60)

    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ Adapter directory not found: {ADAPTER_PATH}")
        print("   Have you completed the fine-tuning step?")
        sys.exit(1)

    base_model = get_base_model_from_config(ADAPTER_PATH)
    if not base_model or not os.path.isdir(base_model):
        print("❌ Base model path missing or invalid in adapters/adapter_config.json")
        sys.exit(1)

    adapter_to_use, temp_dir = choose_adapter(ADAPTER_PATH, purpose="fuse")
    if adapter_to_use is None:
        print("Aborted.")
        sys.exit(0)

    output_model = output_path_for_base(base_model)

    print(f"\n📂 Base model:    {base_model}")
    print(f"🔧 Adapter:       {adapter_to_use}")
    print(f"💾 Output model:  {output_model}")

    print("\n🔄 Fusing model... (this may take several minutes)")
    print("   The fused model will be saved with the same quantization as the base.\n")

    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", base_model,
        "--adapter-path", adapter_to_use,
        "--save-path", output_model,
    ]

    print(f"Running: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True, capture_output=False)
        print("\n" + "=" * 60)
        print("✅ Model fused successfully!")
        print("=" * 60)
        print(f"\n📁 Fused model saved to: {output_model}")
        print(f"\n📋 Next steps:")
        print(f"   1. Open LM Studio")
        print(f"   2. Load the model (add path in settings if needed)")
        print(f"   3. Set the system prompt from system_prompt.txt")
        print(f"   4. Start chatting! 🎉")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Fusion failed with error code: {e.returncode}")
        print("   Check the error output above for details.")
        sys.exit(1)
    finally:
        if temp_dir and os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    fuse_model()
