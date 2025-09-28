import os
import pandas as pd
import numpy as np

data_path = "Data"

med_file = os.path.join(data_path, "prescriptions.csv.gz")
procedure_file = os.path.join(data_path, "procedures_icd.csv.gz")
diag_file = os.path.join(data_path, "diagnoses_icd.csv.gz")
# lab_test_file = os.path.join(data_path, "labevents.csv.gz")

admission_file = os.path.join(data_path, "admissions.csv.gz")
patient_file = os.path.join(data_path, "patients.csv.gz")
# pharmacy = os.path.join(data_path, 'pharmacy.csv.gz')

drgcodes = os.path.join(data_path, 'drgcodes.csv.gz')
d_diag = os.path.join(data_path, 'd_icd_diagnoses.csv.gz')
d_proc = os.path.join(data_path, 'd_icd_procedures.csv.gz')
# d_lab = os.path.join(data_path, 'd_labitems.csv.gz')

# drug code mapping files from GAMENet repo
ndc2atc_file = 'Tools/Drug/ndc2atc_level4.csv' 
cid_atc = 'Tools/Drug/drug-atc.csv'
ndc2rxnorm_file = 'Tools/Drug/ndc2rxnorm_mapping.txt'

#use this function if the icd codes in the tables are not in the standard format, i.e., with missing decimal points
def normalize_icd_codes(df, table_name):
    def _normalize_code(row):
        code = str(row['icd_code']).strip()
        version = row['icd_version']
        
        if pd.isna(code) or code == 'nan':
            return None
        
        # ICD-9-CM Diagnosis (XXX.XX)
        if version == 9 and table_name == 'diagnoses':
            if len(code) >= 3:
                return f"{code[:3]}.{code[3:]}" if len(code) > 3 else code[:3]
        
        # ICD-9-CM Procedure (XX.XX)
        elif version == 9 and table_name == 'procedures':
            if len(code) >= 2:
                return f"{code[:2]}.{code[2:]}" if len(code) > 2 else code[:2]
        
        # ICD-10-CM Diagnosis (XXX.XXX)
        elif version == 10 and table_name == 'diagnoses':
            if len(code) > 3:
                return f"{code[:3]}.{code[3:]}"
            else:
                return code
        
        # ICD-10-PCS Procedure (no decimals, 7 chars)
        elif version == 10 and table_name == 'procedures':
            return code
        
        return code  # Fallback (no change)
    
    df['icd_normalized'] = df.apply(_normalize_code, axis=1)
    return df


def process_diag():
    diag_pd = pd.read_csv(diag_file)
    diag_pd.dropna(inplace=True)
    diag_pd.drop(columns=['seq_num'],inplace=True)
    diag_pd.drop_duplicates(inplace=True)
    diag_pd.sort_values(by=['subject_id','hadm_id'], inplace=True)
    d_diag_pd = pd.read_csv(d_diag)
    diag_pd = pd.merge(diag_pd, d_diag_pd, on=['icd_code', 'icd_version'], how='left')
    diag_pd = normalize_icd_codes(diag_pd, "diagnoses")

    return diag_pd.reset_index(drop=True)

def process_procedure():
    pro_pd = pd.read_csv(procedure_file, dtype={'icd_code':'category'})
    pro_pd.drop(columns=['chartdate'], inplace=True)
    pro_pd.drop_duplicates(inplace=True)
    pro_pd.sort_values(by=['subject_id', 'hadm_id', 'seq_num'], inplace=True)
    pro_pd.drop(columns=['seq_num'], inplace=True)
    pro_pd["icd_code"] = "PRO_" + pro_pd["icd_code"].astype(str)
    pro_pd.drop_duplicates(inplace=True)
    pro_pd.reset_index(drop=True, inplace=True)
    pro_pd['icd_code'] = pro_pd['icd_code'].str.replace('PRO_', '')
    d_proc_pd = pd.read_csv(d_proc)
    pro_pd = pd.merge(pro_pd, d_proc_pd, on=['icd_code', 'icd_version'], how='left')
    pro_pd = normalize_icd_codes(pro_pd, "procedures")  

    return pro_pd

def process_med():
    # med_pd = pd.read_csv(med_file, dtype={'ndc':'category'})
    med_pd = pd.read_csv(med_file, dtype={'gsn':'string', 'ndc':'category'})
    med_pd.drop(columns=['pharmacy_id', 'poe_id', 'poe_seq',
           'order_provider_id', 'stoptime',
           'formulary_drug_cd', 'gsn', 'form_rx'], axis=1, inplace=True)
    med_pd.drop(index = med_pd[med_pd['ndc'] == '0'].index, axis=0, inplace=True)
    med_pd.fillna(method='pad', inplace=True)
    med_pd.dropna(inplace=True)
    med_pd.drop_duplicates(inplace=True)
    med_pd['starttime'] = pd.to_datetime(med_pd['starttime'], format='%Y-%m-%d %H:%M:%S')    
    med_pd.sort_values(by=['subject_id', 'hadm_id', 'starttime'], inplace=True)
    med_pd = med_pd.reset_index(drop=True)
    # def filter_first24hour_med(med_pd):
    #     med_pd_new = med_pd.drop(columns=['ndc'])
    #     med_pd_new = med_pd_new.groupby(by=['subject_id','hadm_id']).head(1).reset_index(drop=True)
    #     med_pd_new = pd.merge(med_pd_new, med_pd, on=['subject_id','hadm_id','starttime'])
    #     med_pd_new = med_pd_new.drop(columns=['starttime'])
    #     return med_pd_new
    # med_pd = filter_first24hour_med(med_pd)
    med_pd = med_pd.drop_duplicates()
    return med_pd.reset_index(drop=True)

def ndc2atc4(med_pd):
    with open(ndc2rxnorm_file, 'r') as f:
        ndc2rxnorm = eval(f.read())
    med_pd['RXCUI'] = med_pd['ndc'].map(ndc2rxnorm)
    med_pd.dropna(inplace=True)

    rxnorm2atc = pd.read_csv(ndc2atc_file)
    rxnorm2atc = rxnorm2atc.drop(columns=['YEAR','MONTH','NDC'])
    rxnorm2atc.drop_duplicates(subset=['RXCUI'], inplace=True)
    med_pd.drop(index = med_pd[med_pd['RXCUI'].isin([''])].index, axis=0, inplace=True)
    
    med_pd['RXCUI'] = med_pd['RXCUI'].astype('int64')
    med_pd = med_pd.reset_index(drop=True)
    med_pd = med_pd.merge(rxnorm2atc, on=['RXCUI'])
    med_pd.drop(columns=['ndc', 'RXCUI'], inplace=True)
    med_pd = med_pd.rename(columns={'ATC4':'ndc'})
    med_pd['ndc'] = med_pd['ndc'].map(lambda x: x[:4])
    med_pd = med_pd.drop_duplicates()    
    return med_pd.reset_index(drop=True)

def process_admission():
    ad_pd = pd.read_csv(admission_file)
    patient_pd = pd.read_csv(patient_file)
    
    ad_pd.drop(columns=['admission_type', 'admit_provider_id', 'admission_location',
       'discharge_location', 'insurance', 'language', 'marital_status', 'race',
       'edregtime', 'edouttime', 'hospital_expire_flag'], axis=1, inplace=True)
    patient_pd.drop(columns=['anchor_year', 'anchor_year_group'], axis=1, inplace=True)
    
    ad_pd["admittime"] = pd.to_datetime(ad_pd['admittime'], format='%Y-%m-%d %H:%M:%S')
    ad_pd["dischtime"] = pd.to_datetime(ad_pd['dischtime'], format='%Y-%m-%d %H:%M:%S')  # time for leaving hospital
    ad_pd = ad_pd.merge(patient_pd, on=['subject_id'], how='inner')
    
    # create features: age, death, number of days in this encounter, readmission (next visit)
    ad_pd["age"] = ad_pd['anchor_age']
    # ad_pd[ad_pd["age"] >= 300] = 90
    age = ad_pd["age"]
    bins = np.linspace(age.min(), age.max(), 20 + 1)
    ad_pd['age'] = pd.cut(age, bins=bins, labels=False, include_lowest=True)
    ad_pd['age'] = "AGE_" + ad_pd["age"].astype("str")
    
    ad_pd["death"] = ad_pd["dod"].notna()
    ad_pd["stay_days"] = (ad_pd["dischtime"] - ad_pd["admittime"]).dt.days
    ad_pd['admittime'] = ad_pd['admittime'].astype(str)
    ad_pd.sort_values(by=['subject_id', 'hadm_id', 'admittime'], inplace=True)
    ad_pd['next_visit'] = ad_pd.groupby('subject_id')['hadm_id'].shift(-1)
    ad_pd['readmission'] = ad_pd['next_visit'].notnull().astype(int)
    ad_pd.drop('next_visit', axis=1, inplace=True)
    ad_pd.drop(columns=['dischtime', 'dod', 'deathtime', 'anchor_age'], axis=1, inplace=True)
    ad_pd.drop_duplicates(inplace=True)
    return ad_pd.reset_index(drop=True)

ad_pd = process_admission()
diag_pd = process_diag()
pro_pd = process_procedure()
med_pd = process_med()
med_pd = ndc2atc4(med_pd)

med_pd_key = med_pd[['subject_id', 'hadm_id']].drop_duplicates()
diag_pd_key = diag_pd[['subject_id', 'hadm_id']].drop_duplicates()
pro_pd_key = pro_pd[['subject_id', 'hadm_id']].drop_duplicates()
# lab_pd_key = lab_pd[['subject_id', 'hadm_id']].drop_duplicates()
ad_pd_key = ad_pd[['subject_id', 'hadm_id']].drop_duplicates()

# filter key
combined_key = med_pd_key.merge(diag_pd_key, on=['subject_id', 'hadm_id'], how='inner')
combined_key = combined_key.merge(pro_pd_key, on=['subject_id', 'hadm_id'], how='inner')
# combined_key = combined_key.merge(lab_pd_key, on=['subject_id', 'hadm_id'], how='inner')
combined_key = combined_key.merge(ad_pd_key, on=['subject_id', 'hadm_id'], how='inner')
diag_pd = diag_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
med_pd = med_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
pro_pd = pro_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
# lab_pd = lab_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
ad_pd = ad_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')

# flatten and merge
diag_pd = diag_pd.groupby(by=['subject_id','hadm_id'])['icd_normalized'].unique().reset_index().rename(columns={'icd_normalized':'icd_code'}) 
med_pd = med_pd.groupby(by=['subject_id', 'hadm_id'])['ndc'].unique().reset_index()
pro_pd = pro_pd.groupby(by=['subject_id','hadm_id'])['icd_normalized'].unique().reset_index().rename(columns={'icd_normalized':'pro_code'})  
# lab_pd = lab_pd.groupby(by=['subject_id','hadm_id'])['lab_test'].unique().reset_index()

diag_pd['icd_code'] = diag_pd['icd_code'].map(lambda x: list(x))
med_pd['ndc'] = med_pd['ndc'].map(lambda x: list(x))
pro_pd['pro_code'] = pro_pd['pro_code'].map(lambda x: list(x))
# lab_pd['lab_test'] = lab_pd['lab_test'].map(lambda x: list(x))

data = diag_pd.merge(med_pd, on=['subject_id', 'hadm_id'], how='inner')
data = data.merge(pro_pd, on=['subject_id', 'hadm_id'], how='inner')
# data = data.merge(lab_pd, on=['subject_id', 'hadm_id'], how='inner')
data = data.merge(ad_pd, on=['subject_id', 'hadm_id'], how='inner')
data = data.sort_values(by=['subject_id', 'admittime'])
data.drop(columns=['admittime', 'gender', 'age', 'death', 'stay_days', 'readmission'], axis=1, inplace=True)

data.to_pickle('Processed/ehr_tables_full.pkl')
ad_pd.to_pickle('Processed/ehr_ad.pkl')
diag_pd.to_pickle('Processed/ehr_diag.pkl')
pro_pd.to_pickle('Processed/ehr_pro.pkl')
med_pd.to_pickle('Processed/ehr_med.pkl')

ds = pd.read_pickle('Processed/discharge_separated.pkl') 
merged = pd.merge(data, ds, on=["subject_id", "hadm_id"],   how="inner", suffixes=("_df1", "_df2"))
print(merged.head(10))
print(merged.head(5).to_string())

merged.to_pickle('Processed/mimic_combined.pkl')