# MostasharQ Fine-Tuning Dataset (`Qwen2.5-3B-Instruct`)

Ready-to-upload ChatML (`messages`) JSONL dataset grounded in real Egyptian legislation and Court of Cassation / Supreme Constitutional Court rulings.

## Files
- `data/finetune/train.jsonl` (~90% split)
- `data/finetune/eval.jsonl` (~10% split)

## Format (OpenAI / ChatML `messages`)
Every line is a standalone JSON object:
```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```
Compatible directly with **Unsloth**, **TRL `SFTTrainer`**, **Axolotl**, **LLaMA-Factory**, and **Hugging Face Datasets**.

## Recommended LoRA Training Config (`Qwen2.5-3B-Instruct`)
- **Base model:** `Qwen/Qwen2.5-3B-Instruct` (recommended clean base so rigid old templates don't carry over)
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targets: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Hyperparams:** `max_seq_length=2048`, `epochs=2–3`, `lr=2e-4`, `cosine` scheduler, `warmup_ratio=0.05`, `bf16=True` (or `fp16` on T4)
- **GGUF Export:** `Q4_K_M` -> save to `models/Qwen2.5-3B-Instruct.Q4_K_M.gguf` and restart `llama-server`

## Quick Unsloth Snippet (Colab / Local GPU)
```python
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-3B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

ds = load_dataset("json", data_files={"train": "train.jsonl", "eval": "eval.jsonl"})
def fmt(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}
ds = ds.map(fmt, batched=True)

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=ds["train"], eval_dataset=ds["eval"],
    args=SFTConfig(
        output_dir="mostasharq-3b-lora",
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        num_train_epochs=2, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.05, bf16=True, logging_steps=10, eval_strategy="steps", eval_steps=50,
    ),
)
trainer.train()
model.save_pretrained_gguf("mostasharq-gguf", tokenizer, quantization_method="q4_k_m")
```
