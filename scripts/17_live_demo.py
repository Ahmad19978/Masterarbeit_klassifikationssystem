import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
BASE_DIR = Path(__file__).resolve().parents[1]
LORA_DIR = BASE_DIR / "models" / "mistral_top20_lora_clean"

print("Loading medical LoRA model onto the GPU... Please wait...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

raw_base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME, 
    quantization_config=bnb_config, 
    device_map="auto"
)
model = PeftModel.from_pretrained(raw_base_model, LORA_DIR)
model.eval()

print("\n MODEL SUCCESSFULLY LOADED!")
print("="*60)
print("You can now enter the clinical information (chief complaint, HPI, PMH).")
print("Press Enter and then Ctrl+D (or Ctrl+Z on Windows) to start the analysis.")
print("="*60)

# Ermöglicht es, einen mehrzeiligen Text per Copy-Paste einzufügen
import sys
print("INSERT CLINICAL TEXT HERE:\n")
user_input = sys.stdin.read()

if not user_input.strip():
    print("No input received. Breaking.")
    sys.exit()

prompt = f"""You are an expert medical AI assistant.
Analyze the following clinical information and answer the two questions below.

Clinical Information:
{user_input}

Questions:
1. What is the most likely primary diagnosis?
2. List all clinical findings, symptoms, or history details from the text above that directly support your diagnosis. Do not invent any new details.

Answers:"""

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

print("\n Model is analyzing the case... Please wait...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

print("\n" + "="*60)
print("RESPONSE FROM THE FINE-TUNED LORA MODEL:")
print("="*60)
print(response)
print("="*60)