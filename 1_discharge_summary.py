import pandas as pd
import re
from pathlib import Path

# Load discharge summaries
df = pd.read_csv("Data/discharge.csv.gz", low_memory=False)

section_titles = [
    "Service",
    "Allergies",
    "Chief Complaint",
    "Major Surgical Or Invasive Procedure",
    "History Of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications On Admission",
    "Discharge Medications",
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Follow-Up Instructions",
]

# Regex to find section headers at start of line, followed by colon
section_pattern = re.compile(
    r"^(%s):" % "|".join(re.escape(t) for t in section_titles),
    re.MULTILINE | re.IGNORECASE,
)

def split_sections(text: str):
    """Split discharge summary into sections based on known headers."""
    sections = {title: "" for title in section_titles}
    matches = list(section_pattern.finditer(text))
    for i, match in enumerate(matches):
        section_name = match.group(1).title()  # normalized
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        sections[section_name] = content
    return sections

# Process all notes
all_sections = df["text"].apply(split_sections)
sections_df = pd.DataFrame(list(all_sections))

# Merge back into original df
df_processed = pd.concat([df[["subject_id", "hadm_id", "note_id"]], sections_df], axis=1)

# Save as pickle
Path("Processed").mkdir(exist_ok=True)
df_processed.to_pickle("Processed/discharge_separated.pkl")

print("Saved processed DataFrame with sections:", df_processed.shape)
print(df_processed.head(10))
print(df_processed.head(5).to_string())
