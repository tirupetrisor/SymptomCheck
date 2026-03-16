# knowledge_base/populate_db.py

import pandas as pd
import sqlite3
import os
import sys

# File paths and database configuration (relative to the execution folder)
DB_PATH = 'symptomcheck.db'
SCHEMA_PATH = 'schema.sql'
DATA_DIR = 'data'

def clean_text(text):
    """Cleans text: removes leading/trailing spaces, converts to lowercase, and fixes typos."""
    if pd.isna(text):
        return text
    
    cleaned = str(text).strip().lower()
    # Correcting a famous typo in the dataset to ensure proper description mapping
    cleaned = cleaned.replace("hemmorhoids", "hemorrhoids")
    return cleaned

def standardize_symp(x):
    """Standardizes symptom names (replaces spaces with underscores)."""
    if pd.isna(x):
        return x
    return str(x).strip().lower().replace(' ', '_')

def main():
    print("Starting the SymptomCheck database population...")
    
    # 0. Verify existence of required data files
    required_files = [
        'dataset.csv', 
        'symptom_Description.csv', # Case-sensitive based on original dataset
        'symptom_precaution.csv', 
        'Symptom-severity.csv'     # Case-sensitive based on original dataset
    ]
    
    file_paths = {}
    for f in required_files:
        # Search case-insensitively in case the local file system has different casing
        found = False
        if os.path.exists(DATA_DIR):
            for file_in_dir in os.listdir(DATA_DIR):
                if file_in_dir.lower() == f.lower():
                    file_paths[f] = os.path.join(DATA_DIR, file_in_dir)
                    found = True
                    break
        
        if not found:
            print(f"[ERROR] File {f} is missing from the {DATA_DIR}/ directory! Process aborted.")
            sys.exit(1)
            
    # 1. Database Connection/Creation
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH) # Clear old DB if script is re-run
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 2. Execute SQL Schema
    if not os.path.exists(SCHEMA_PATH):
        print(f"[ERROR] Schema file {SCHEMA_PATH} is missing!")
        sys.exit(1)
        
    with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:
        cursor.executescript(f.read())
        
    try:
        # 3. Read files into DataFrames
        df_dataset = pd.read_csv(file_paths['dataset.csv'])
        df_desc = pd.read_csv(file_paths['symptom_Description.csv'])
        df_prec = pd.read_csv(file_paths['symptom_precaution.csv'])
        df_sev = pd.read_csv(file_paths['Symptom-severity.csv'])
        
        # General cleanup: drop identical duplicate rows in dataset.csv
        df_dataset.drop_duplicates(inplace=True)
        
        # Clean disease names for consistency
        df_dataset['Disease'] = df_dataset['Disease'].apply(clean_text)
        df_desc['Disease'] = df_desc['Disease'].apply(clean_text)
        df_prec['Disease'] = df_prec['Disease'].apply(clean_text)
        
        # --- TABLE: diseases ---
        # Calculate Prior Probability: P(disease) = disease_occurrences / total_rows
        total_rows = len(df_dataset)
        disease_counts = df_dataset['Disease'].value_counts()
        
        diseases_data = []
        for disease, count in disease_counts.items():
            prior = count / total_rows
            
            # Find the description from the corresponding file
            desc_row = df_desc[df_desc['Disease'] == disease]
            description = desc_row['Description'].values[0] if not desc_row.empty else None
            
            diseases_data.append((disease, prior, description))
            
        cursor.executemany("INSERT INTO diseases (name, prior_probability, description) VALUES (?, ?, ?)", diseases_data)
        conn.commit()
        
        # Keep a dictionary for quick access to IDs mapped by name
        cursor.execute("SELECT name, id FROM diseases")
        disease_map = dict(cursor.fetchall())
        
        # --- TABLE: symptoms ---
        symptom_cols = [col for col in df_dataset.columns if col.startswith('Symptom_')]
        
        # Extract all unique symptoms (ignoring NaN) from the dataset matrix
        all_symptoms_raw = pd.Series(df_dataset[symptom_cols].values.ravel()).dropna().unique()
        all_symptoms_std = set([standardize_symp(x) for x in all_symptoms_raw])
        
        # Clean and retrieve severity
        df_sev['Symptom'] = df_sev['Symptom'].apply(standardize_symp)
        sev_dict = dict(zip(df_sev['Symptom'], df_sev['weight']))
        
        symptoms_data = []
        for symp in all_symptoms_std:
            weight = sev_dict.get(symp, None)
            # Normalize 1-7 range to 0-1. Default to 0.5 if missing.
            weight_norm = weight / 7.0 if weight is not None else 0.5
            symptoms_data.append((symp, weight_norm))
            
        cursor.executemany("INSERT INTO symptoms (name, severity_weight) VALUES (?, ?)", symptoms_data)
        conn.commit()
        
        # Map symptom names to IDs
        cursor.execute("SELECT name, id FROM symptoms")
        symptom_map = dict(cursor.fetchall())
        
        # --- TABLE: precautions ---
        precautions_data = []
        for _, row in df_prec.iterrows():
            d_name = row['Disease']
            d_id = disease_map.get(d_name)
            
            if d_id:
                for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
                    prec = row[col]
                    # Ignore NaN precautions
                    if pd.notna(prec) and str(prec).strip() != '':
                        precautions_data.append((d_id, str(prec).strip()))
                        
        cursor.executemany("INSERT INTO precautions (disease_id, precaution_text) VALUES (?, ?)", precautions_data)
        conn.commit()
        
        # --- TABLE: symptom_probabilities ---
        # Reshape dataset.csv: from wide to long format ignoring empty rows
        melted = df_dataset.melt(id_vars=['Disease'], value_vars=symptom_cols, value_name='Symptom').dropna()
        melted['Symptom'] = melted['Symptom'].apply(standardize_symp)
        
        disease_totals = df_dataset['Disease'].value_counts().to_dict()
        symp_disease_counts = melted.groupby(['Disease', 'Symptom']).size().reset_index(name='count')
        
        prob_data = []
        unique_diseases = list(disease_map.keys())
        unique_symptoms = list(symptom_map.keys())
        
        for d_name in unique_diseases:
            d_id = disease_map[d_name]
            d_cases = disease_totals[d_name]
            not_d_cases = total_rows - d_cases
            
            # Frequencies for current disease
            d_symp_data = symp_disease_counts[symp_disease_counts['Disease'] == d_name]
            d_symp_dict = dict(zip(d_symp_data['Symptom'], d_symp_data['count']))
            
            # Frequencies for ALL other diseases ('NOT disease')
            not_d_symp_data = symp_disease_counts[symp_disease_counts['Disease'] != d_name]
            not_d_symp_grouped = not_d_symp_data.groupby('Symptom')['count'].sum().to_dict()
            
            for s_name in unique_symptoms:
                s_id = symptom_map[s_name]
                
                cases_with_symp = d_symp_dict.get(s_name, 0)
                cases_not_d_with_symp = not_d_symp_grouped.get(s_name, 0)
                
                # Laplace smoothing (alpha=1, k=2 for binary features)
                p_given_disease = (cases_with_symp + 1) / (d_cases + 2)
                p_given_no_disease = (cases_not_d_with_symp + 1) / (not_d_cases + 2)
                
                prob_data.append((d_id, s_id, p_given_disease, p_given_no_disease))
                
        cursor.executemany("""
            INSERT INTO symptom_probabilities 
            (disease_id, symptom_id, p_given_disease, p_given_no_disease) 
            VALUES (?, ?, ?, ?)
        """, prob_data)
        conn.commit()
        
        # --- FINAL STATISTICS ---
        cursor.execute("SELECT COUNT(*) FROM diseases")
        n_diseases = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM symptoms")
        n_symptoms = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM precautions")
        n_precautions = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM symptom_probabilities")
        n_probs = cursor.fetchone()[0]
        
        print("\n" + "-" * 50)
        print("FINAL KNOWLEDGE BASE IMPORT STATISTICS:")
        print(f"Diseases imported:          {n_diseases}")
        print(f"Symptoms imported:          {n_symptoms}")
        print(f"Precautions imported:       {n_precautions}")
        print(f"Probabilities calculated:   {n_probs}")
        print("-" * 50 + "\n")
        
    except pd.errors.EmptyDataError:
        print("[ERROR] One of the CSV files is empty.")
    except Exception as e:
        print(f"[UNEXPECTED ERROR] During data population: {e}")
    finally:
        conn.close()

if __name__ == '__main__':
    main()