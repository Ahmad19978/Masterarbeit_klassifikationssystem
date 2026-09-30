import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

splits = ["train", "val", "test"]

system_prompt = (
    "You are a medical AI assistant. "
    "Predict the most likely main diagnosis using only the provided clinical information. "
    "Do not invent symptoms, diseases, laboratory values, or medical history."
)

def convert_file(split):
    input_path = PROCESSED_DIR / f"{split}.jsonl"
    output_path = PROCESSED_DIR / f"{split}_chat.jsonl"

    count = 0

    with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            record = json.loads(line)

            chat_record = {
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": record["input"]
                    },
                    {
                        "role": "assistant",
                        "content": record["output"]
                    }
                ]
            }

            fout.write(json.dumps(chat_record) + "\n")
            count += 1

    print(f"{split}: {count} records saved to {output_path}")

for split in splits:
    convert_file(split)