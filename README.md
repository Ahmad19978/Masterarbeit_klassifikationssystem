# Local LLM Diagnosis Classification

Code accompanying my Master's thesis on local large language models
for diagnosis classification from clinical discharge summaries.

## Pipeline

1. Data preprocessing
2. Extraction of relevant discharge-summary sections
3. Selection of Top-20 ICD-9 diagnoses
4. Conversion to chat instruction format
5. QLoRA fine-tuning
6. Inference
7. Evaluation

## Data

The project uses MIMIC-III data.

The dataset is not included in this repository.
Access must be obtained separately through PhysioNet.

## Repository structure

- `scripts/`: preprocessing, training and evaluation scripts
- `README.md`: project documentation

## Requirements

Python 3.x and the packages listed in `requirements.txt`.