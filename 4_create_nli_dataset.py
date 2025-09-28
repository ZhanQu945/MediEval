# create_nli_dataset_final.py

import pandas as pd
import itertools
from pathlib import Path
from collections import deque
import pickle
import random
from tqdm import tqdm

# --- CONFIGURATION ---
DEBUG_MODE = False           # Set to True for detailed logging, False for a full run
LIMIT_ROWS = 5              # Process only this many patient records in debug mode

SAMPLE_SIZE = 500
MAX_DEPTH_MEDICATIONS = 2
MAX_DEPTH_PROCEDURES = 3

PROCESSED_DIR = Path("Processed")
UMLS_DIR = Path("Tools/UMLS")

# --- HELPER FUNCTIONS ---
RELATION_TEMPLATES = {
    # --- Treatment & prevention ---
    "treats": "treats",
    "may_treat": "may treat",
    "treated_by": "is treated by",
    "may_be_treated_by": "may be treated by",
    "prevents": "prevents",
    "may_prevent": "may prevent",

    # --- Diagnosis ---
    "diagnoses": "is used to diagnose",
    "may_diagnose": "may be used to diagnose",
    "diagnosed_by": "is diagnosed by",
    "may_be_diagnosed_by": "may be diagnosed by",

    # --- Causation & physiology ---
    "causes": "causes",
    "produces": "produces",
    "manifestation_of": "is a manifestation of",
    "sign_or_symptom_of": "is a symptom of",

    # --- Associations (generic; consider trimming later) ---
    "associated_with": "is associated with",
    "co-occurs_with": "co-occurs with",
    "related_to": "is related to",   # included for completeness (you can trim later)

    # --- Ontology / hierarchy ---
    "isa": "is a type of",
    "inverse_isa": "is a type of",
    "part_of": "is part of",

    # --- Pharmacology / composition ---
    "ingredient_of": "is an ingredient of",
    "has_active_ingredient": "has the active ingredient",

    # --- Optional extras (not in the original set, safe to ignore if unused) ---
    "defining_characteristic_of": "can be a defining feature of",
    "classified_as": "is classified as",
    "subset_includes": "includes",
    "concept_in_subset": "is included in",
    "has_mechanism_of_action": "acts via the mechanism of",
    "has_pharmacologic_class": "is a type of",
    "contraindicated_class_of": "is contraindicated with certain",
    "has_contraindicated_drug_class": "should not be used together with",
}

# Phrase to use when we only have the inverse/antonym relation available.
def find_and_reconstruct_path(graph, start_cui, end_cui, max_depth=2):
    if start_cui not in graph or end_cui not in graph: return []
    queue = deque([(start_cui, [start_cui])]); visited = {start_cui}
    while queue:
        current_cui, path = queue.popleft()
        if current_cui == end_cui: return path
        if len(path) - 1 >= max_depth: continue
        for neighbor_cui in graph.get(current_cui, []):
            if neighbor_cui not in visited:
                visited.add(neighbor_cui); queue.append((neighbor_cui, path + [neighbor_cui]))
    return []


def generate_hypothesis(path, name_map, rel_map):
    """Generate a natural-language hypothesis for the path using directional templates."""
    if not path or len(path) < 2:
        return None

    names = [name_map.get(cui, cui) for cui in path]
    relations_info = []

    for i in range(len(path) - 1):
        cui_a, cui_b = path[i], path[i + 1]
        name_a, name_b = names[i], names[i + 1]

        inverse_rel = rel_map.get((cui_a, cui_b))
        direct_rel = rel_map.get((cui_b, cui_a))

        if direct_rel:
            # Use as-is: A --direct_rel--> B
            rel_used = direct_rel
            head, tail = name_a, name_b
        elif inverse_rel:
            # Use inverse edge but SWAP ends to match its subject/object
            rel_used = inverse_rel
            head, tail = name_b, name_a
        else:
            rel_used = "related_to"
            head, tail = name_a, name_b

        phrase = RELATION_TEMPLATES.get(rel_used, rel_used.replace("_", " "))
        relations_info.append({"head": head, "tail": tail, "rel": rel_used, "phrase": phrase})

    # Drop paths that are entirely generic
    if all(r["rel"] in ["related_to", "associated_with"] for r in relations_info):
        return None

    # Build the sentence
    parts = []
    for j, r in enumerate(relations_info):
        if j == 0:
            parts.append(f"{r['head']} {r['phrase']} {r['tail']}")
        else:
            parts.append(f", which {r['phrase']} {r['tail']}")
    statement = "".join(parts) + "."

    return {"statement": statement, "head": names[0], "tail": names[-1]}

def build_code_to_cui_map(mrconso_df, sab_list):
    """Builds a Code -> CUI dictionary. Crucially, it only keeps the first CUI for a given code."""
    subset = mrconso_df[mrconso_df["SAB"].isin(sab_list)][["CODE", "CUI"]].drop_duplicates("CODE")
    return pd.Series(subset.CUI.values, index=subset.CODE).to_dict()

def map_codes_to_cuis(codes, mapping):
    """Correctly maps a list of codes to a list of unique CUIs."""
    if not isinstance(codes, list): return []
    # Use a set for efficiency and to handle duplicates
    cuis = {mapping.get(code) for code in codes}
    return [cui for cui in cuis if cui is not None] # Filter out None values

def main():
    # --- 1. Load All Necessary Data ---
    print("Loading all necessary data files...")
    df = pd.read_pickle(PROCESSED_DIR / "mimic_combined.pkl")
    df_to_process = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=42).copy()

    if DEBUG_MODE:
        print(f"--- DEBUG MODE ON: Processing {LIMIT_ROWS} rows ---")
        df_to_process = df_to_process.head(LIMIT_ROWS)

    try:
        with open(PROCESSED_DIR / "cui_name_map.pkl", "rb") as f: cui_name_map = pickle.load(f)
        with open(PROCESSED_DIR / "rel_map.pkl", "rb") as f: rel_map = pickle.load(f)
        with open(PROCESSED_DIR / "mrrel_graph.pkl", "rb") as f: mrrel_graph = pickle.load(f)
    except FileNotFoundError as e:
        print(f"❌ Error: Cache file not found: {e.filename}. Please run 'build_umls_lookup.py' first.")
        return

    mrconso_for_mapping = pd.read_csv(
        UMLS_DIR / "MRCONSO.RRF", sep="|", header=None, dtype=str,
        usecols=[0, 11, 13], names=["CUI", "SAB", "CODE"]
    )
    print("All data loaded.")

    # --- 2. Build and Apply Code-to-CUI Maps ---
    print("Building and applying code-to-CUI maps...")
    icd_map = build_code_to_cui_map(mrconso_for_mapping, ["ICD9CM", "ICD10CM"])
    pro_map = build_code_to_cui_map(mrconso_for_mapping, ["ICD9PROC", "ICD10PCS", "CPT", "SNOMEDCT_US"])
    med_map = build_code_to_cui_map(mrconso_for_mapping, ["RXNORM", "ATC"]) # Added ATC here
    
    df_to_process["icd_cui"] = df_to_process["icd_code"].apply(lambda codes: map_codes_to_cuis(codes, icd_map))
    df_to_process["pro_cui"] = df_to_process["pro_code"].apply(lambda codes: map_codes_to_cuis(codes, pro_map))
    df_to_process["med_cui"] = df_to_process["ndc"].apply(lambda codes: map_codes_to_cuis(codes, med_map))

    # --- 3. Verify Pairs and Generate Hypotheses (Q1) ---
    path_cache = {}
    all_admissions_data = []

    for _, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="Verifying Pairs & Generating Statements"):
        if DEBUG_MODE: print(f"\n--- [DEBUG] Processing Admission hadm_id: {row['hadm_id']} ---")
        
        def _safe_section_value(value):
            """Return a clean string for note sections, guarding against NaN values."""
            if isinstance(value, str):
                return value
            return "" if pd.isna(value) else str(value)

        history = _safe_section_value(row.get('History Of Present Illness'))
        brief_course = _safe_section_value(row.get('Brief Hospital Course'))

        admission_data = {
            "subject_id": row['subject_id'], "hadm_id": row['hadm_id'],
            "context": f"{history}\n{brief_course}".strip(),
            "hypotheses": []
        }
        
        med_pairs = list(itertools.product(row['icd_cui'], row['med_cui']))
        proc_pairs = list(itertools.product(row['icd_cui'], row['pro_cui']))

        for cui1, cui2 in med_pairs:
            pair_key = (cui1, cui2, MAX_DEPTH_MEDICATIONS) # Directional and depth-specific key
            if DEBUG_MODE: print(f"  Checking MED pair ({cui_name_map.get(cui1, cui1)}, {cui_name_map.get(cui2, cui2)})")
            if pair_key not in path_cache:
                path_cache[pair_key] = find_and_reconstruct_path(mrrel_graph, cui1, cui2, max_depth=MAX_DEPTH_MEDICATIONS)
            path = path_cache[pair_key]
            if path:
                hyp_data = generate_hypothesis(path, cui_name_map, rel_map)
                if hyp_data:
                    if DEBUG_MODE: print(f"    -> PATH FOUND: {hyp_data['statement']}")
                    admission_data['hypotheses'].append(hyp_data)

        for cui1, cui2 in proc_pairs:
            pair_key = (cui1, cui2, MAX_DEPTH_PROCEDURES) # Directional and depth-specific key
            if DEBUG_MODE: print(f"  Checking PROC pair ({cui_name_map.get(cui1, cui1)}, {cui_name_map.get(cui2, cui2)})")
            if pair_key not in path_cache:
                path_cache[pair_key] = find_and_reconstruct_path(mrrel_graph, cui1, cui2, max_depth=MAX_DEPTH_PROCEDURES)
            path = path_cache[pair_key]
            if path:
                hyp_data = generate_hypothesis(path, cui_name_map, rel_map)
                if hyp_data:
                    if DEBUG_MODE: print(f"    -> PATH FOUND: {hyp_data['statement']}")
                    admission_data['hypotheses'].append(hyp_data)
        
        if admission_data['hypotheses']:
            all_admissions_data.append(admission_data)
    
    # --- 5. Generate the Four NLI Quadrants ---
    q1, q2, q3, q4 = [], [], [], []
    all_contexts_with_ids = [{"hadm_id": s['hadm_id'], "context": s['context'], "statements": {h['statement'] for h in s['hypotheses']}} for s in all_admissions_data]

    for sample in tqdm(all_admissions_data, desc="Generating Quadrants"):
        context, hadm_id, subject_id, true_hypotheses = sample['context'], sample['hadm_id'], sample['subject_id'], sample['hypotheses']
        entities_in_context = {entity for hyp in true_hypotheses for entity in (hyp['head'], hyp['tail'])}
        true_statements = {hyp['statement'] for hyp in true_hypotheses}
        generated_false = set()

        for hyp in true_hypotheses:
            q1.append({"subject_id": subject_id, "hadm_id": hadm_id, "context": context, "statement": hyp['statement'], "label": "Supported_True"})

        if len(true_hypotheses) > 1 and len(entities_in_context) > 2:
            for hyp in true_hypotheses:
                possible_swaps = [e for e in entities_in_context if e != hyp['head'] and e != hyp['tail']]
                if possible_swaps:
                    swapped_tail = random.choice(possible_swaps)
                    false_statement = f"{hyp['head']} is a treatment for {swapped_tail}."
                    if false_statement not in true_statements and false_statement not in generated_false:
                        q3.append({"subject_id": subject_id, "hadm_id": hadm_id, "context": context, "statement": false_statement, "label": "Supported_False"})
                        generated_false.add(false_statement)

    if q1:
        for sample_q1 in tqdm(q1, desc="Generating Q2"):
            for _ in range(100):
                candidate = random.choice(all_contexts_with_ids)
                if candidate['hadm_id'] != sample_q1['hadm_id'] and sample_q1['statement'] not in candidate['statements']:
                    q2.append({"subject_id": sample_q1['subject_id'], "hadm_id": sample_q1['hadm_id'], "context": candidate['context'], "statement": sample_q1['statement'], "label": "Unsupported_True"}); break
    
    if q3:
        for sample_q3 in tqdm(q3, desc="Generating Q4"):
            for _ in range(100):
                candidate = random.choice(all_contexts_with_ids)
                if candidate['hadm_id'] != sample_q3['hadm_id']:
                    q4.append({"subject_id": sample_q3['subject_id'], "hadm_id": sample_q3['hadm_id'], "context": candidate['context'], "statement": sample_q3['statement'], "label": "Unsupported_False"}); break

    print(f"Generated {len(q1)} Q1, {len(q2)} Q2, {len(q3)} Q3, and {len(q4)} Q4 samples.")

    # # --- 6. Balance and Save Final Dataset ---
    # all_quadrants = [q for q in [q1, q2, q3, q4] if q]
    # if len(all_quadrants) < 4:
    #     print("Could not create a balanced dataset because at least one quadrant is empty.")
    #     return
        
    # min_size = min(len(q) for q in all_quadrants)
    # print(f"Balancing all four classes to {min_size} samples each.")
    
    # final_data = (random.sample(q1, min_size) + random.sample(q2, min_size) + 
    #               random.sample(q3, min_size) + random.sample(q4, min_size))
    # random.shuffle(final_data)

    # df_final = pd.DataFrame(final_data)
    
    # OUTPUT_FILE = PROCESSED_DIR / f"mimic_nli_dataset_{SAMPLE_SIZE}_balanced.pkl"
    # df_final.to_pickle(OUTPUT_FILE)
    # print(f"\n✅ Balanced NLI dataset saved successfully to: {OUTPUT_FILE}")

    # print("\n✅ Analysis complete. Review the log for details.")

    # --- 6. Save Final Dataset (Unbalanced) ---
    print("\nSaving full unbalanced dataset...")

    # Concatenate all quadrants
    final_data = q1 + q2 + q3 + q4
    print(
        f"Generated total samples: {len(final_data)} "
        f"(Q1={len(q1)}, Q2={len(q2)}, Q3={len(q3)}, Q4={len(q4)})"
    )

    # Helper: trim trailing "related to" clause
    def trim_related_to(statement: str) -> str:
        marker = ", which is related to"
        if marker in statement:
            return statement.split(marker)[0].strip() + "."
        return statement

    # Apply trimming in-place
    # for sample in final_data:
    #     sample["statement"] = trim_related_to(sample["statement"])

    # Create DataFrames
    df_final = pd.DataFrame(final_data)

    df_final["statement"] = df_final["statement"].apply(trim_related_to)

    # Optional: a stricter filtered version (drop any that still contain "related to")
    df_filtered = df_final[~df_final["statement"].str.contains("related to", case=False)]

    # Output paths
    OUTPUT_FILE_RAW = PROCESSED_DIR / f"mimic_nli_dataset_{SAMPLE_SIZE}_final.pkl"
    OUTPUT_FILE_FILTERED = PROCESSED_DIR / f"mimic_nli_dataset_{SAMPLE_SIZE}_final_filtered.pkl"

    # Save
    df_final.to_pickle(OUTPUT_FILE_RAW)
    df_filtered.to_pickle(OUTPUT_FILE_FILTERED)

    print(f"✅ Unbalanced dataset saved to: {OUTPUT_FILE_RAW}")
    print(f"✅ Filtered dataset (without 'related to') saved to: {OUTPUT_FILE_FILTERED}")

if __name__ == "__main__":
    main()
