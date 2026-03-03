# Digital Twin

LoRA fine-tuned AI twin for recruiter conversations — speaks as **Radu Luncasu** (first person), grounded in resume data and behavioral guidelines.

- **Stack:** [MLX](https://github.com/ml-explore/mlx) on Apple Silicon, LoRA via [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms).
- **Base models:** MLX-format models (e.g. Qwen3-Coder-30B-A3B-Instruct-MLX-4bit) under an LM Studio–style directory; you choose which to train at run time.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mlx-lm
python prepare_data.py    # train.jsonl + valid.jsonl from training_data.jsonl + validation_data.jsonl
python train.py           # pick model → train LoRA
python test_twin.py       # pick adapter → chat
python fuse_model.py      # pick adapter → fuse into base model for LM Studio
```

## Project layout

| What | Where |
|------|--------|
| Persona & resume | `system_prompt.txt` |
| Training Q/A | `training_data.jsonl` |
| Validation Q/A | `validation_data.jsonl` |
| Prep script | `prepare_data.py` → produces `train.jsonl`, `valid.jsonl` |
| Train (pick model + run LoRA) | `train.py` (use `DIGITALTWIN_ALLOW_VL=1 python train.py` to list vision/VL models; language part only is fine-tuned) |
| Config for LoRA | `train_config.yaml` |
| Test adapter in chat | `test_twin.py` |
| Fuse adapter into base | `fuse_model.py` |
| LoRA weights & config | `adapters/` |
| Train on Colab (Unsloth) + convert to MLX | [Colab/](Colab/) — notebook, README, `convert_to_mlx.sh` |

## Full guide

See **[WALKTHROUGH.md](WALKTHROUGH.md)** for:

- Project structure and file roles  
- Step-by-step: prepare data → train → test → fuse → use in LM Studio  
- Data format, tuning tips, troubleshooting  
- Iterating on quality  

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4)  
- Python 3.10+  
- `mlx-lm`  
- Base MLX models (e.g. under `/Volumes/Echo13SSD/lmstudio/` or your LM Studio models path)
