# Digital Twin — Train on Colab, Use on Mac (MLX)

Train your Digital Twin LoRA on **Google Colab** with **Unsloth** (PyTorch), then **convert to MLX** on your Mac so you can use it with `test_twin.py`, LM Studio, etc.

## Workflow

1. **On your Mac (one-time):** Prepare data and upload to Colab  
   - In the project root: `python prepare_data.py`  
   - Upload `train.jsonl` and `valid.jsonl` to Colab (e.g. drag-and-drop in the notebook), or upload the whole repo and point the notebook at the files.

2. **On Colab:** Open `train_digital_twin_unsloth.ipynb`, run all cells  
   - Installs Unsloth and loads a Qwen base model from Hugging Face.  
   - Trains LoRA on your `train.jsonl` / `valid.jsonl`.  
   - Saves the **merged** model (base + LoRA) in Hugging Face format.  
   - Download the saved model folder (or push to Hugging Face Hub).

3. **On your Mac:** Convert the Hugging Face model to MLX  
   - Put the downloaded model folder somewhere (e.g. `~/Downloads/digital_twin_hf`).  
   - In a terminal (with your Digital Twin venv activated):
     ```bash
     python -m mlx_lm.convert --hf-path ~/Downloads/digital_twin_hf -q -o ./adapters/digital_twin_mlx
     ```
   - `-q` quantizes to 4-bit. Omit for full precision.  
   - Then use the MLX folder as the "model" in LM Studio, or fuse/test with your existing scripts if you point them at this path.

## Files in this folder

| File | Purpose |
|------|--------|
| `train_digital_twin_unsloth.ipynb` | Colab notebook: Unsloth LoRA training, save merged HF model |
| `convert_to_mlx.sh` | Example script to run on your Mac to convert HF → MLX |
| `README.md` | This file |

## Requirements

- **Colab:** GPU runtime (T4 is enough for 7B; use A100 for larger models).  
- **Mac:** Python env with `mlx` and `mlx-lm` (same as main project) for the conversion step.

## Notes

- Training in the notebook uses a **Hugging Face Qwen** model (e.g. Qwen2.5-7B-Instruct). You can change the base model in the notebook.  
- The **conversion** step (`mlx_lm.convert`) must run on your **Mac**; MLX does not run on Colab's Linux/GPU.  
- After conversion, the MLX model is a **full model** (base + LoRA merged and quantized), not a separate adapter. You can use it in LM Studio as a single model, or point `test_twin.py` at this model path if you adapt the config.
