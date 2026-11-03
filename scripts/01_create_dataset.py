import json
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

notes_path = RAW_DIR / "NOTEEVENTS.csv.gz"
diagnoses_path = RAW_DIR / "DIAGNOSES_ICD.csv.gz"
icd_dict_path = RAW_DIR / "D_ICD_DIAGNOSES.csv.gz"
output_path = PROCESSED_DIR / "diagnosis_dataset.jsonl"


def extract_section(text, start_section, end_sections):
    pattern = (
        start_section
        + r"\s*:\s*(.*?)(?=\n(?:"
        + "|".join(end_sections)
        + r")\s*:|\Z)"
    )

    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return ""


section_names = [
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Review of Systems",
    "Review of sytems",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
]

print("Loading discharge summaries...")

notes = pd.read_csv(
    notes_path,
    usecols=["SUBJECT_ID", "HADM_ID", "CATEGORY", "DESCRIPTION", "TEXT"],
)

notes = notes.dropna(subset=["TEXT"])

discharge_notes = notes[
    (notes["CATEGORY"] == "Discharge summary")
    & (notes["DESCRIPTION"] == "Report")
].copy()

print("Discharge summaries:", len(discharge_notes))

print("Loading ICD labels...")

diagnoses = pd.read_csv(
    diagnoses_path,
    usecols=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"],
)

icd_dict = pd.read_csv(
    icd_dict_path,
    usecols=["ICD9_CODE", "LONG_TITLE"],
)

diagnoses_with_titles = diagnoses.merge(
    icd_dict,
    on="ICD9_CODE",
    how="left",
)

main_diagnoses = diagnoses_with_titles[
    diagnoses_with_titles["SEQ_NUM"] == 1
].copy()

dataset = discharge_notes.merge(
    main_diagnoses[
        ["SUBJECT_ID", "HADM_ID", "ICD9_CODE", "LONG_TITLE"]
    ],
    on=["SUBJECT_ID", "HADM_ID"],
    how="inner",
)

dataset = dataset.dropna(
    subset=["SUBJECT_ID", "HADM_ID", "ICD9_CODE", "LONG_TITLE", "TEXT"]
)

print("Merged dataset:", len(dataset))

records = []

for _, row in dataset.iterrows():
    text = row["TEXT"]

    chief_complaint = extract_section(
        text,
        "Chief Complaint",
        section_names,
    )
    hpi = extract_section(
        text,
        "History of Present Illness",
        section_names,
    )
    pmh = extract_section(
        text,
        "Past Medical History",
        section_names,
    )

    # Chief Complaint and HPI are required for the classification input.
    if not chief_complaint or not hpi:
        continue

    input_text = f"""Chief Complaint:
{chief_complaint}

History of Present Illness:
{hpi}

Past Medical History:
{pmh}
"""

    diagnosis = str(row["LONG_TITLE"]).strip()
    icd9_code = str(row["ICD9_CODE"]).strip()

    records.append(
        {
            "subject_id": int(row["SUBJECT_ID"]),
            "hadm_id": int(row["HADM_ID"]),
            "icd9_code": icd9_code,
            "diagnosis": diagnosis,
            "instruction": (
                "Predict the most likely main diagnosis using only "
                "the provided clinical information."
            ),
            "input": input_text,
            "output": diagnosis,
        }
    )

with open(output_path, "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("\nSaved dataset:")
print(output_path)
print("Number of records:", len(records))
print("Unique patients:", len({r["subject_id"] for r in records}))

if records:
    print("\nFirst record metadata:")
    print(
        {
            "subject_id": records[0]["subject_id"],
            "hadm_id": records[0]["hadm_id"],
            "icd9_code": records[0]["icd9_code"],
            "diagnosis": records[0]["diagnosis"],
        }
    )
