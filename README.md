# MediEval
Official Repo for "MediEval: Probing and Enhancing Medical Reasoning in Large Language Models"

The dataset used in the paper is based on MIMIC IV, which requires an application for access.   
If you have access to the dataset, save it under the folder \Data, and save UMLS files in \Tools

Once the datasets are saved, you can then use the following script you can generate the dataset used in the paper:  
1_discharge_summary.py  
2_ehr_tables.py  
3_umls_map.py  
4_create_nli_dataset.py  

The following script is used to split the dataset into train, eval, and test:  
prepare_nli_splits.py

Use the following scripts to train and inference an open-source LLM  
train_llama3_classifier.py  
inference_llama3_classifier.py

Use the following script to inference proprietary GPT models  
inference_gpt4o_classifier.py

Use the following scripts to implement CoRFu:  
build_preference_pairs.py  
corfu_experiments.py
