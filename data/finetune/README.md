# MostasharQ Fine-Tuning Dataset (`Gemma 3 4B` / `Qwen2.5-3B-Instruct`)

Diverse, source-grouped, anti-boilerplate SFT JSONL dataset grounded in Egyptian Constitution articles, statutes, and Court of Cassation / Supreme Constitutional Court rulings.

## Files & Split Summary

- `data/finetune/train.jsonl` — **2,306** examples (~90%)
- `data/finetune/eval.jsonl` — **256** examples (~10%)
- **Total:** **2,562** examples (source-grouped so the same article does not leak across `train` and `eval`)

### Dialect Balance
- **Egyptian Colloquial (`egyptian_colloquial`):** 1,462 (57.1%)
- **Formal Legal Arabic (`legal_irac`):** 1,100 (42.9%)

### Case Category Distribution

| Category | Count | Purpose |
|---|---:|---|
| `formal_explanation` | 480 | Varied formal MSA statutory explanations (no rigid boilerplate) |
| `colloquial_explanation` | 478 | Varied natural Egyptian Arabic explanations |
| `penalty_sanction` | 287 | Exact punishments, fines, prison terms, and compensation |
| `multi_doc_distractor` | 287 | Realistic RAG with 2–3 citations (1 relevant + 1–2 distractors) |
| `multiturn_followup` | 287 | Realistic 2-turn and 3-turn follow-up conversations |
| `exception_condition` | 239 | Exceptions, provisos, and conditional restrictions |
| `multi_doc_synthesis` | 191 | Combining / comparing 2 articles from the same law |
| `public_case` | 110 | Court of Cassation & Supreme Constitutional Court rulings |
| `deadlines_numbers` | 105 | Faithful extraction of exact deadlines, amounts, and percentages |
| `anti_hallucination` | 64 | Mismatched context, empty context, false-premise traps & partial evidence |
| `law_overview` | 20 | High-level structure summaries of Egyptian laws |
| `identity_and_oos` | 14 | Persona, greetings, thanks, and out-of-scope refusals |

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

## Regenerating the Dataset

```bash
python scripts/build_finetune_dataset.py \
  --input-dir data/processed \
  --output-dir data/finetune \
  --max-examples 2600
```

## Quick Unsloth Snippet — `unsloth/gemma-3-4b-it`

> **Note:** Gemma 3 merges the `system` role differently than Qwen ChatML. The helper below folds the `system` instruction cleanly into the first `user` turn so `tokenizer.apply_chat_template` works without errors on every version of Transformers/Unsloth.

```python
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-3-4b-it",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

ds = load_dataset("json", data_files={"train": "train.jsonl", "eval": "eval.jsonl"})

def merge_system_for_gemma(msgs):
    if msgs and msgs[0]["role"] == "system" and len(msgs) > 1 and msgs[1]["role"] == "user":
        sys_txt = msgs[0]["content"].strip()
        first_user = {"role": "user", "content": f"{sys_txt}\n\n{msgs[1]['content']}"}
        return [first_user] + msgs[2:]
    return msgs

def fmt(batch):
    texts = [
        tokenizer.apply_chat_template(
            merge_system_for_gemma(m), tokenize=False, add_generation_prompt=False
        )
        for m in batch["messages"]
    ]
    return {"text": texts}

ds = ds.map(fmt, batched=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds["train"],
    eval_dataset=ds["eval"],
    args=SFTConfig(
        output_dir="mostasharq-gemma3-4b-lora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
    ),
)
trainer.train()
model.save_pretrained_gguf("mostasharq-gemma3-gguf", tokenizer, quantization_method="q4_k_m")
```
