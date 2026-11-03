import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "models" / "mistral_top20_qlora"

train_file = str(PROCESSED_DIR / "train_top20_chat.jsonl")
val_file = str(PROCESSED_DIR / "val_top20_chat.jsonl")
training_summary_path = OUTPUT_DIR / "training_summary.json"

RANDOM_SEED = 42
LEARNING_RATE = 1e-5
MAX_LENGTH = 1024

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading prompt-completion datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": train_file,
        "validation": val_file,
    },
)

print("Train samples:", len(dataset["train"]))
print("Validation samples:", len(dataset["validation"]))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

use_bf16 = (
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
)

compute_dtype = (
    torch.bfloat16
    if use_bf16
    else torch.float16
)

print("4-bit compute dtype:", compute_dtype)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)

print("Loading quantized base model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

training_args = SFTConfig(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=1,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=16,

    learning_rate=LEARNING_RATE,
    lr_scheduler_type="linear",
    warmup_ratio=0.03,

    logging_strategy="steps",
    logging_steps=20,
    logging_first_step=True,

    eval_strategy="steps",
    eval_steps=100,

    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    bf16=use_bf16,
    fp16=not use_bf16,
    max_grad_norm=0.3,

    gradient_checkpointing=True,

    max_length=MAX_LENGTH,
    packing=False,

    completion_only_loss=True,

    seed=RANDOM_SEED,
    data_seed=RANDOM_SEED,

    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    peft_config=peft_config,
    args=training_args,
    processing_class=tokenizer,
)

print("Trainable parameters:")
trainer.model.print_trainable_parameters()

train_result = trainer.train()

print("Running final validation evaluation...")
validation_metrics = trainer.evaluate()

trainer.save_model(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

summary = {
    "base_model": MODEL_NAME,
    "method": "QLoRA",
    "quantization_bits": 4,
    "quantization_type": "NF4",
    "double_quantization": True,
    "compute_dtype": str(compute_dtype),
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "effective_batch_size_per_process": 16,
    "learning_rate": LEARNING_RATE,
    "warmup_ratio": 0.03,
    "max_length": MAX_LENGTH,
    "seed": RANDOM_SEED,
    "completion_only_loss": True,
    "train_samples": len(dataset["train"]),
    "validation_samples": len(dataset["validation"]),
    "train_metrics": train_result.metrics,
    "validation_metrics": validation_metrics,
}

with open(
    training_summary_path,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        default=str,
    )

print("\nQLoRA fine-tuning finished.")
print("Best model and tokenizer saved to:", OUTPUT_DIR)
print("Training summary saved to:", training_summary_path)
