import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

splits = ["train_top20", "val_top20", "test_top20"]
label_path = PROCESSED_DIR / "top20_diagnoses.json"

SYSTEM_PROMPT = (
    "You are a medical diagnosis classifier. "
    "Choose exactly one ICD-9 code from the provided diagnosis list. "
    "Use only the clinical information provided. "
    "Return only the ICD-9 code and no explanation."
)

with open(label_path, "r", encoding="utf-8") as f:
    top20_metadata = json.load(f)

diagnosis_list = "\n".join(
    f"- {item['icd9_code']}: {item['diagnosis']}"
    for item in top20_metadata
)


def build_prompt(record):
    user_prompt = f"""Diagnosis list:
{diagnosis_list}

Clinical information:
{record["input"]}

Answer:"""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]


for split in splits:
    input_path = PROCESSED_DIR / f"{split}.jsonl"
    output_path = PROCESSED_DIR / f"{split}_chat.jsonl"

    count = 0

    with open(input_path, "r", encoding="utf-8") as fin, open(
        output_path,
        "w",
        encoding="utf-8",
    ) as fout:
        for line in fin:
            record = json.loads(line)

            sft_record = {
                "subject_id": record["subject_id"],
                "hadm_id": record["hadm_id"],
                "icd9_code": record["icd9_code"],
                "diagnosis": record["diagnosis"],
                "prompt": build_prompt(record),
                "completion": [
                    {
                        "role": "assistant",
                        "content": record["icd9_code"],
                    }
                ],
            }

            fout.write(
                json.dumps(
                    sft_record,
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1

    print(
        f"{split}: {count} prompt-completion records "
        f"saved to {output_path}"
    )
