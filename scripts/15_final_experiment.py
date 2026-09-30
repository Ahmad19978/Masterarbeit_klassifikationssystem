import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
LORA_DIR = BASE_DIR / "models" / "mistral_top20_lora_clean"

test_path = PROCESSED_DIR / "test_top20.jsonl"

# 1. 5 Testfälle laden
samples = []
with open(test_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        samples.append(json.loads(line))
        if i >= 4:  # Wir testen erst mal 5 Fälle
            break

# 2. BitsAndBytes Quantisierung für 24GB VRAM (RTX 4090)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# Strukturierter Prompt für den Professor (Diagnose + Begründung)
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
            max_new_tokens=250,  # Genug Platz für die Begründung
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


# === TEIL A: BASE MODELL EVALUIEREN ===
print("\n[1/2] Loading BASE MODEL...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)
base_model.eval()

base_results = []
print("Evaluating Base Model...")
for sample in samples:
    response = generate_model_response(base_model, sample["input"])
    base_results.append(response)

# Speicher freiräumen, bevor wir das LoRA-Modell laden
del base_model
torch.cuda.empty_cache()


# === TEIL B: LORA MODELL EVALUIEREN ===
print("\n[2/2] Loading LORA MODEL...")
raw_base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)
lora_model = PeftModel.from_pretrained(raw_base_model, LORA_DIR)
lora_model.eval()

lora_results = []
print("Evaluating LoRA Model...")
for sample in samples:
    response = generate_model_response(lora_model, sample["input"])
    lora_results.append(response)


# === TEIL C: ERGEBNISSE AUSGEBEN ===
print("\n" + "="*80)
print("                  EXPERIMENTAL RESULTS FOR YOUR THESIS")
print("="*80)

for idx, sample in enumerate(samples):
    print(f"\n### CLINICAL CASE {idx + 1} ###")
    print(f"GOLD STANDARD DIAGNOSE: {sample['output']}")
    print("-" * 40)
    print("🤖 BASE MODEL RESPONSE:")
    print(base_results[idx])
    print("-" * 40)
    print("🚀 FINE-TUNED LORA MODEL RESPONSE:")
    print(lora_results[idx])
    print("=" * 80)