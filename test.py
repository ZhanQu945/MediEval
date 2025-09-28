import pandas as pd

# df = pd.read_pickle('Processed/mimic_verified_sample1.pkl')
# df = pd.read_pickle('Processed/mimic_statements_5000_samples.pkl')
# df = pd.read_pickle('Processed/mimic_statements_xxx_samples.pkl')
df = pd.read_pickle('Processed/mimic_nli_dataset_3000_final.pkl')
# df = pd.read_pickle('Processed/mimic_nli_dataset_10000_unbalanced.pkl')

# df = pd.read_csv('llama3_predictions.csv')

unique_counts = df[['subject_id', 'hadm_id', 'statement']].nunique()


print(df.head(10))
print(list(df.columns.values))
print(df)
print(unique_counts)


# pd.set_option('display.max_colwidth', None)
# pd.set_option("display.max_columns", None)
# pd.set_option("display.width", None)
# print(df["llama3_label"])

# row = df.loc[df["hadm_id"] == 28089637]
# print(row)
# print(df.loc[87067,'med_statements'])

# med_matches_found = df['diag_med_verified'].str.len() > 0
# proc_matches_found = df['diag_pro_verified'].str.len() > 0

# # Combine the masks to find rows with a match in EITHER column
# found_matches = df[med_matches_found | proc_matches_found]

# # --- Display the Results ---

# if not found_matches.empty:
#     print("🎉 Found the following rows with verified UMLS relationships:")
#     # Using .to_string() ensures all columns are displayed without truncation
#     # print(found_matches)
# else:
#     print("No rows with verified matches were found.")

import pandas as pd
log_path = "corfu_runs/corfu_evaluation_log.jsonl"
# log_path = "inference_metrics_log.jsonl"
df = pd.read_json(log_path, lines=True)
print(df.head())

pd.set_option('display.max_colwidth', None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
metrics_expanded = pd.json_normalize(df["metrics"])
df = pd.concat([df.drop(columns=["metrics"]), metrics_expanded], axis=1)
print(df.head())

df.to_csv('results_corfu.csv')