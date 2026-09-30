import pandas as pd
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

notes_path = RAW_DIR / "NOTEEVENTS.csv.gz"
diagnoses_path = RAW_DIR / "DIAGNOSES_ICD.csv.gz"
icd_dict_path = RAW_DIR / "D_ICD_DIAGNOSES.csv.gz"

print("\nLoading discharge summaries...")

notes = pd.read_csv(
    notes_path,
    usecols=["SUBJECT_ID", "HADM_ID", "CATEGORY", "DESCRIPTION", "TEXT"]
)

discharge_notes = notes[
    (notes["CATEGORY"] == "Discharge summary") &
    (notes["DESCRIPTION"] == "Report") &
    (~notes["TEXT"].str.contains("ADDENDUM", case=False, na=False))
]

print("Number of full discharge summaries:")
print(len(discharge_notes))

print("\nFirst full example:\n")
print(discharge_notes.iloc[0]["TEXT"][:2000])

print("\nLoading diagnoses...")

diagnoses = pd.read_csv(
    diagnoses_path,
    usecols=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"]
)

icd_dict = pd.read_csv(
    icd_dict_path,
    usecols=["ICD9_CODE", "SHORT_TITLE", "LONG_TITLE"]
)

diagnoses_with_titles = diagnoses.merge(
    icd_dict,
    on="ICD9_CODE",
    how="left"
)

print("Number of diagnoses:")
print(len(diagnoses_with_titles))

print("\nFirst diagnoses examples:")
print(diagnoses_with_titles.head(10))



print("\nSelecting main diagnosis only...")

main_diagnoses = diagnoses_with_titles[
    diagnoses_with_titles["SEQ_NUM"] == 1
]

print("Number of main diagnoses:")
print(len(main_diagnoses))

print("\nFirst main diagnosis examples:")
print(main_diagnoses[["SUBJECT_ID", "HADM_ID", "ICD9_CODE", "LONG_TITLE"]].head(10))

print("\nMerging discharge summaries with main diagnoses...")

dataset = discharge_notes.merge(
    main_diagnoses[["SUBJECT_ID", "HADM_ID", "ICD9_CODE", "LONG_TITLE"]],
    on=["SUBJECT_ID", "HADM_ID"],
    how="inner"
)

dataset = dataset.dropna(subset=["LONG_TITLE"])

print("Final dataset size after removing missing diagnoses:")
print(len(dataset))

print("\nFirst clean dataset example:")
print("Diagnosis:", dataset.iloc[0]["LONG_TITLE"])
print("\nText preview:")
print(dataset.iloc[0]["TEXT"][:1500])


print("\nAvailable sections in first report:\n")

text = dataset.iloc[0]["TEXT"]

for line in text.split("\n"):
    if ":" in line and len(line) < 80:
        print(line)
        
        
def extract_section(text, start_section, end_sections):
    pattern = start_section + r"\s*:\s*(.*?)(?=\n(?:{})\s*:|\Z)".format("|".join(end_sections))
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


section_names = [
    "Chief Complaint",
    "History of Present Illness",
    "Past Medical History",
    "Physical Exam",
    "Brief Hospital Course",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions"
]

text = dataset.iloc[0]["TEXT"]

chief_complaint = extract_section(text, "Chief Complaint", section_names)
hpi = extract_section(text, "History of Present Illness", section_names)
discharge_diagnosis = extract_section(text, "Discharge Diagnosis", section_names)

print("\nExtracted Chief Complaint:")
print(chief_complaint)

print("\nExtracted HPI:")
print(hpi[:1000])

print("\nExtracted Discharge Diagnosis:")
print(discharge_diagnosis[:1000])



def extract_primary_diagnosis(text):
    match = re.search(
        r"Discharge Diagnosis:\s*Primary:\s*(.*?)\s*Secondary:",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    if match:
        return match.group(1).strip()

    return ""

dataset["PRIMARY_DIAGNOSIS"] = dataset["TEXT"].apply(extract_primary_diagnosis)

valid_primary = dataset[
    dataset["PRIMARY_DIAGNOSIS"].str.len() > 0
]

print("\nCases with Primary Diagnosis:")
print(len(valid_primary))

print("\nExample Primary Diagnosis:")
print(valid_primary.iloc[0]["PRIMARY_DIAGNOSIS"])


print("\nUnique primary diagnoses:")
print(valid_primary["PRIMARY_DIAGNOSIS"].nunique())

print("\nTop 20 primary diagnoses:")
print(valid_primary["PRIMARY_DIAGNOSIS"].value_counts().head(20))