# knowledge_base/validate_db.py

import sqlite3
import os
import sys

def main():
    if not os.path.exists('symptomcheck.db'):
        print("[ERROR] Database symptomcheck.db does not exist! Run populate_db.py first.")
        sys.exit(1)
        
    conn = sqlite3.connect('symptomcheck.db')
    cursor = conn.cursor()
    
    print("=== SYMPTOMCHECK DATABASE VALIDATION ===\n")
    
    # 1. Total record counts
    cursor.execute("SELECT COUNT(*) FROM diseases")
    n_diseases = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM symptoms")
    n_symptoms = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM precautions")
    n_precautions = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM symptom_probabilities")
    n_probs = cursor.fetchone()[0]
    
    # 2. Probability range check (must be between 0 and 1)
    cursor.execute('''SELECT COUNT(*) FROM symptom_probabilities 
                      WHERE p_given_disease < 0 OR p_given_disease > 1 
                      OR p_given_no_disease < 0 OR p_given_no_disease > 1''')
    invalid_probs = cursor.fetchone()[0]
    if invalid_probs == 0:
        print("[OK] All probabilities are within the correct mathematical range [0, 1].")
    else:
        print(f"[ERROR] Found {invalid_probs} invalid probability values.")
        
    # 3. Disease integrity check (Existence of description + at least 1 precaution)
    cursor.execute('''SELECT COUNT(*) FROM diseases 
                      WHERE description IS NULL OR description = '' ''')
    no_desc = cursor.fetchone()[0]
    
    cursor.execute('''SELECT d.id FROM diseases d
                      LEFT JOIN precautions p ON d.id = p.disease_id
                      GROUP BY d.id HAVING COUNT(p.id) = 0''')
    no_prec = len(cursor.fetchall())
    
    if no_desc == 0 and no_prec == 0:
        print("[OK] All diseases have an associated description and at least one precaution.")
    else:
        print(f"[WARNING] Diseases missing description: {no_desc}, Diseases missing precautions: {no_prec}")
        
    # 4. Check `severity_weight` for symptoms
    cursor.execute("SELECT COUNT(*) FROM symptoms WHERE severity_weight IS NULL")
    null_weight = cursor.fetchone()[0]
    if null_weight == 0:
        print("[OK] All symptoms have the `severity_weight` parameter set.")
    else:
        print(f"[ERROR] Found {null_weight} symptoms without a severity_weight.")
        
    # 5. Display check samples (3 random diseases)
    print("\n--- DATA SAMPLES (3 RANDOM DISEASES) ---")
    cursor.execute("SELECT id, name, prior_probability, description FROM diseases ORDER BY RANDOM() LIMIT 3")
    sample_diseases = cursor.fetchall()
    
    for d_id, d_name, d_prior, d_desc in sample_diseases:
        print(f"\nDISEASE: {d_name.upper()} (Prior Prob: {d_prior:.4f})")
        desc_short = d_desc[:90] + '...' if d_desc and len(d_desc) > 90 else str(d_desc)
        print(f"  Description: {desc_short}")
        
        cursor.execute("SELECT precaution_text FROM precautions WHERE disease_id = ?", (d_id,))
        precs = [row[0] for row in cursor.fetchall()]
        print(f"  Precautions: {', '.join(precs)}")
        
        # Top 5 symptoms most specific to this disease:
        cursor.execute('''SELECT s.name, sp.p_given_disease 
                          FROM symptom_probabilities sp
                          JOIN symptoms s ON s.id = sp.symptom_id
                          WHERE sp.disease_id = ?
                          ORDER BY sp.p_given_disease DESC LIMIT 5''', (d_id,))
        top_symps = cursor.fetchall()
        print("  Top 5 most frequently associated symptoms (P(symptom|disease)):")
        for s_name, p_val in top_symps:
            print(f"    - {s_name} (Laplace Prob: {p_val:.4f})")
            
    # Exit message
    print(f"\nKnowledge base validated: {n_diseases} diseases, {n_symptoms} symptoms, {n_precautions} precautions")
    
    conn.close()

if __name__ == '__main__':
    main()