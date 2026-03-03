# 🤖 Digital Twin Fine-Tuning Guide

> Fine-tuning **Qwen3-Coder-30B-A3B** (or another MLX model) with LoRA on Apple Silicon to create Radu Luncasu's AI Digital Twin for recruiter conversations.

---

## 📁 Project Structure

| File | Purpose |
|------|---------|
| [system_prompt.txt](system_prompt.txt) | Complete system prompt with all resume data, salary guidelines, and behavioral rules |
| [training_data.jsonl](training_data.jsonl) | Training Q/A examples in ChatML JSONL format |
| [validation_data.jsonl](validation_data.jsonl) | Validation Q/A examples (resume + off-topic decline examples) |
| [prepare_data.py](prepare_data.py) | Enriches training/validation data with full system prompt → writes `train.jsonl` and `valid.jsonl` |
| [train_config.yaml](train_config.yaml) | MLX LoRA fine-tuning configuration |
| [train.py](train.py) | Lists models in LM Studio path, prompts you to choose one, updates config, runs LoRA training |
| [fuse_model.py](fuse_model.py) | Lists adapters, prompts which to fuse, fuses LoRA into base model |
| [test_twin.py](test_twin.py) | Lists adapters, prompts which to test, interactive chat with model + adapter |
| [adapter_utils.py](adapter_utils.py) | Shared helpers: list/choose adapter, base model from config |

---

## 🧠 Model Details

The project uses **MLX 4-bit quantized** models (e.g. **Qwen3-Coder-30B-A3B-Instruct**):

| Property | Value |
|----------|-------|
| Architecture | Qwen3 MoE (Mixture of Experts) |
| Total Parameters | ~30B |
| Active Parameters | ~3B per token (8 of 128 experts) |
| Quantization | 4-bit (MLX format) |
| Context Length | 262,144 tokens |
| Models directory | `/Volumes/Echo13SSD/lmstudio/` (configurable via `train.py`) |

> [!NOTE]
> Because this is a **Mixture of Experts** model, only ~3B parameters are active per token, making it very efficient on Apple Silicon. LoRA fine-tuning is feasible with 16–32GB of unified memory.

---

## 🚀 Step-by-Step Guide

### Step 1: Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install mlx-lm
```

> [!IMPORTANT]
> This only works on **Apple Silicon Macs** (M1/M2/M3/M4). MLX uses the unified memory architecture for efficient training.

---

### Step 2: Prepare Training Data

```bash
cd ~/Projects/__personal/DigitalTwin
python prepare_data.py
```

This script:
1. Loads **training_data.jsonl** → enriches with full system prompt → writes **train.jsonl**
2. Loads **validation_data.jsonl** → enriches with full system prompt → writes **valid.jsonl**

There is **no random split**: training and validation are separate source files.

Example output:
```
📂 Loading training data from: training_data.jsonl
   Found 51 training examples
📂 Loading validation data from: validation_data.jsonl
   Found 9 validation examples
💾 Saved: train.jsonl, valid.jsonl
✅ Data preparation complete!
```

---

### Step 3: Run LoRA Fine-Tuning

```bash
python train.py
```

This will:
1. **List MLX models** under `/Volumes/Echo13SSD/lmstudio/`
2. **Prompt you to choose** which base model to train
3. Update `train_config.yaml` and `adapters/adapter_config.json` with that model
4. Run **mlx_lm.lora --config train_config.yaml**

You can also run training directly:
```bash
python -m mlx_lm.lora --config train_config.yaml
```
(Use this if the model path in `train_config.yaml` is already set.)

> [!TIP]
> **Training takes approximately 30–60 minutes** depending on your Mac. The config uses 600 iterations and gradient checkpointing. Adapter checkpoints are saved every 100 steps to `adapters/`.

---

### Step 4: Test the Adapter (Before Fusing)

```bash
python test_twin.py
```

This will:
1. **List adapter files** in `adapters/` (latest + checkpoints like step 100, 200, 300)
2. **Prompt you to choose** which adapter to load
3. Load the base model (from `adapters/adapter_config.json`) + chosen adapter and start an interactive chat

Type your questions; type `quit` or `q` to exit.

---

### Step 5: Fuse LoRA Weights into the Base Model

```bash
python fuse_model.py
```

This will:
1. **List adapter files** and prompt you to choose which to fuse
2. Read the base model path from `adapters/adapter_config.json`
3. Fuse the chosen adapter into the base model
4. Save the fused model as `{base_model}-RaduTwin` (e.g. on the LM Studio SSD)

> [!WARNING]
> The fused model is approximately the same size as the base model (~17 GB). Ensure enough space on the target disk.

---

### Step 6: Use in LM Studio

1. Open **LM Studio**
2. The fused model should appear if it’s under the LM Studio models path; otherwise add the path in **Settings → Model Paths**
3. **Load** the fused model (e.g. `Qwen3-Coder-30B-A3B-Instruct-MLX-4bit-RaduTwin`)
4. In **System Prompt**, paste the contents of [system_prompt.txt](system_prompt.txt)
5. Start chatting — the model responds as Radu.

---

## 📊 Data Files

- **training_data.jsonl** — Add or edit training Q/A here. Same format as validation: `{"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}]}`. Use the short system line; `prepare_data.py` injects the full prompt.
- **validation_data.jsonl** — Dedicated validation set. Include resume Q/A and off-topic examples where the assistant politely declines (e.g. politics, creative writing).

After editing either file, run **prepare_data.py** again, then **train.py** (or run LoRA directly) to retrain.

---

## ⚠️ Troubleshooting

### "Out of memory" during training
- Reduce `lora_layers` (e.g. 16 → 8)
- Keep `grad_checkpoint: true`
- Close other apps
- Reduce `max_seq_length` (e.g. 4096 → 2048)

### Training loss not decreasing
- Increase `iters` (e.g. 1000+)
- Confirm `prepare_data.py` ran and `train.jsonl` / `valid.jsonl` look correct

### Model doesn’t sound like Radu
- Add more examples to **training_data.jsonl**
- Increase `lora_rank` (e.g. 16) or `lora_layers` (e.g. 24)
- Train longer (e.g. 1000–1500 iters)
- Re-run `prepare_data.py` and retrain

### Fused model not in LM Studio
- Check the fuse output path on the SSD
- Restart LM Studio or add the model directory in Settings → Model Paths

---

## 🔄 Iterating on Quality

1. Edit **training_data.jsonl** and/or **validation_data.jsonl**
2. Run **prepare_data.py**
3. Run **train.py** (choose model if needed) or **mlx_lm.lora --config train_config.yaml**
4. Run **test_twin.py** to try different adapter checkpoints
5. Run **fuse_model.py** when satisfied (choose which adapter to fuse)

Having real conversations with the twin, noting gaps, and adding those as examples usually improves quality fastest.
