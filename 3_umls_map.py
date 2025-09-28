# build_umls_lookup.py
import pandas as pd
from pathlib import Path
import pickle

print("Starting UMLS lookup builder...")

# --- CONFIGURATION ---
UMLS_DIR = Path("Tools/UMLS")
PROCESSED_DIR = Path("Processed")
PROCESSED_DIR.mkdir(exist_ok=True)

# --- 1. Load UMLS Files ---
print("Loading MRCONSO.RRF and MRREL.RRF (this is the slow part)...")
mrconso = pd.read_csv(
    UMLS_DIR / "MRCONSO.RRF", sep="|", header=None, dtype=str,
    usecols=[0, 1, 2, 4, 6, 14], 
    names=["CUI", "LAT", "TS", "STT", "ISPREF", "STR"]
)
mrrel = pd.read_csv(
    UMLS_DIR / "MRREL.RRF", sep="|", header=None, dtype=str,
    usecols=[0, 4, 7], names=["CUI1", "CUI2", "RELA"]
)
print("UMLS files loaded.")

# --- 2. Build and Save CUI-to-Name Map ---
print("Building CUI-to-Name map...")
preferred_terms = mrconso[
    (mrconso['LAT'] == 'ENG') & (mrconso['TS'] == 'P') &
    (mrconso['STT'] == 'PF') & (mrconso['ISPREF'] == 'Y')
]
cui_name_map = preferred_terms.drop_duplicates(subset=['CUI']).set_index('CUI')['STR'].to_dict()
CUI_NAME_MAP_FILE = PROCESSED_DIR / "cui_name_map.pkl"
with open(CUI_NAME_MAP_FILE, "wb") as f:
    pickle.dump(cui_name_map, f)
print(f" -> Saved CUI-to-Name map with {len(cui_name_map)} entries.")

# --- 3. Build and Save **Directional** Relationship Map ---
print("Building CUI-Pair-to-Relationship map (directional)...")
mrrel_rels = mrrel.dropna(subset=['RELA']).copy()
# This creates a map that preserves direction: (CUI1, CUI2) -> RELA
rel_map = pd.Series(mrrel_rels.RELA.values, index=[mrrel_rels.CUI1, mrrel_rels.CUI2]).to_dict()
REL_MAP_FILE = PROCESSED_DIR / "rel_map.pkl"
with open(REL_MAP_FILE, "wb") as f:
    pickle.dump(rel_map, f)
print(f" -> Saved Directional Relationship map with {len(rel_map)} entries.")

# --- 4. Build and Save Graph ---
print("Building UMLS relationship graph (undirected)...")
mrrel_graph = {}
for _, row in mrrel.iterrows():
    cui1, cui2 = row['CUI1'], row['CUI2']
    mrrel_graph.setdefault(cui1, []).append(cui2)
    mrrel_graph.setdefault(cui2, []).append(cui1)
GRAPH_FILE = PROCESSED_DIR / "mrrel_graph.pkl"
with open(GRAPH_FILE, "wb") as f:
    pickle.dump(mrrel_graph, f)
print(f" -> Saved graph with {len(mrrel_graph)} nodes.")

print("\n✅ All UMLS lookup sets have been built and saved successfully.")