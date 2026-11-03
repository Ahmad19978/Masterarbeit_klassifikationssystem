import json
import torch
import random
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
LORA_DIR = BASE_DIR / "models" / "mistral_top20_lora_clean"

test_path = PROCESSED_DIR / "test_top20.jsonl"
output_text_file = PROCESSED_DIR / "experiment_20_cases.txt"

# 20 zufällige Testfälle laden (Seed für Reproduzierbarkeit)
random.seed(42)
all_samples = []
with open(test_path, "r", encoding="utf-8") as f:
    for line in f:
        all_samples.append(json.loads(line))

samples = random.sample(all_samples, 20)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def generate_model_response(model, sample_input):
    prompt = f"""You are an expert medical AI assistant.
Analyze the following clinical information and answer the two questions below.

Clinical Information:
{sample_input}

Questions:
1. What is the most likely primary diagnosis?
2. List all clinical findings, symptoms, or history details from the text above that directly support your diagnosis. Do not invent any new details.

Answers:"""

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

# 1. Base Modell
print("Evaluating Base Model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, quantization_config=bnb_config, device_map="auto")
base_results = [generate_model_response(base_model, s["input"]) for s in samples]
del base_model
torch.cuda.empty_cache()

# 2. LoRA Modell
print("Evaluating LoRA Model...")
raw_base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, quantization_config=bnb_config, device_map="auto")
lora_model = PeftModel.from_pretrained(raw_base_model, LORA_DIR)
lora_results = [generate_model_response(lora_model, s["input"]) for s in samples]

# 3. In Datei schreiben
print(f"Writing results to {output_text_file}...")
with open(output_text_file, "w", encoding="utf-8") as out:
    for i, sample in enumerate(samples):
        out.write(f"=== CASE {i+1} ===\n")
        out.write(f"GOLD STANDARD: {sample['output']}\n")
        out.write(f"INPUT:\n{sample['input']}\n")
        out.write(f"--- BASE MODEL ---\n{base_results[i]}\n")
        out.write(f"--- LORA MODEL ---\n{lora_results[i]}\n")
        out.write("="*40 + "\n\n")

print("Done!")