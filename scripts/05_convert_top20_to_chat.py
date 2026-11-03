import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

splits = ["train_top20", "val_top20", "test_top20"]

system_prompt = (
    "You are a medical AI assistant. "
    "Predict the most likely main diagnosis using only the provided clinical information. "
    "Return only the diagnosis name."
)

for split in splits:
    input_path = PROCESSED_DIR / f"{split}.jsonl"
    output_path = PROCESSED_DIR / f"{split}_chat.jsonl"

    with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        count = 0
        for line in fin:
            record = json.loads(line)
            chat_record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": record["input"]},
                    {"role": "assistant", "content": record["output"]}
                ]
            }
            fout.write(json.dumps(chat_record) + "\n")
            count += 1

    print(split, count, "saved to", output_path)