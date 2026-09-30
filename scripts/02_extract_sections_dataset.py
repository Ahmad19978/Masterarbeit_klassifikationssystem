import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

notes_path = RAW_DIR / "NOTEEVENTS.csv.gz"
diagnoses_path = RAW_DIR / "DIAGNOSES_ICD.csv.gz"
icd_dict_path = RAW_DIR / "D_ICD_DIAGNOSES.csv.gz"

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
    "Followup Instructions"
]

print("Loading discharge summaries...")

notes = pd.read_csv(
    notes_path,
    usecols=["SUBJECT_ID", "HADM_ID", "CATEGORY", "DESCRIPTION", "TEXT"]
)

discharge_notes = notes[
    (notes["CATEGORY"] == "Discharge summary") &
    (notes["DESCRIPTION"] == "Report") &
    (~notes["TEXT"].str.contains("ADDENDUM", case=False, na=False))
]

print("Discharge summaries:", len(discharge_notes))

print("Loading ICD labels...")

diagnoses = pd.read_csv(
    diagnoses_path,
    usecols=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"]
)

icd_dict = pd.read_csv(
    icd_dict_path,
    usecols=["ICD9_CODE", "LONG_TITLE"]
)

diagnoses_with_titles = diagnoses.merge(
    icd_dict,
    on="ICD9_CODE",
    how="left"
)

main_diagnoses = diagnoses_with_titles[
    diagnoses_with_titles["SEQ_NUM"] == 1
]

dataset = discharge_notes.merge(
    main_diagnoses[["SUBJECT_ID", "HADM_ID", "ICD9_CODE", "LONG_TITLE"]],
    on=["SUBJECT_ID", "HADM_ID"],
    how="inner"
)

dataset = dataset.dropna(subset=["LONG_TITLE"])

print("Merged dataset:", len(dataset))

sample_text = dataset.iloc[0]["TEXT"]

print("\n====================")
print("CHIEF COMPLAINT")
print("====================")
print(extract_section(sample_text, "Chief Complaint", section_names))

print("\n====================")
print("HPI")
print("====================")
print(extract_section(sample_text, "History of Present Illness", section_names)[:1000])

print("\n====================")
print("PMH")
print("====================")
print(extract_section(sample_text, "Past Medical History", section_names)[:1000])

print("\n====================")
print("LABEL")
print("====================")
print(dataset.iloc[0]["LONG_TITLE"])

import json

records = []

for _, row in dataset.iterrows():
    text = row["TEXT"]

    chief_complaint = extract_section(text, "Chief Complaint", section_names)
    hpi = extract_section(text, "History of Present Illness", section_names)
    pmh = extract_section(text, "Past Medical History", section_names)

    if len(chief_complaint) == 0 or len(hpi) == 0:
        continue

    input_text = f"""Chief Complaint:
{chief_complaint}

History of Present Illness:
{hpi}

Past Medical History:
{pmh}
"""

    output_text = row["LONG_TITLE"]

    records.append({
        "instruction": "Predict the most likely main diagnosis using only the provided clinical information.",
        "input": input_text,
        "output": output_text
    })

output_path = PROCESSED_DIR / "diagnosis_dataset.jsonl"

with open(output_path, "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

print("\nSaved JSONL dataset:")
print(output_path)

print("Number of records:")
print(len(records))

print("\nFirst JSONL example:")
print(records[0])