import math
import os
import re
import sqlite3
from typing import Dict, List, Optional, Tuple


class BayesEngine:
    DB_PATH = os.path.join(
        os.path.dirname(__file__), '..', 'knowledge_base', 'symptomcheck.db'
    )

    def __init__(self, db_path: Optional[str] = None):
        self._db_path = db_path or self.DB_PATH

        # {disease_id: {'name': str, 'log_prior': float, 'description': str, 'precautions': list}}
        self.diseases: Dict[int, dict] = {}
        # {disease_name: disease_id}
        self.disease_name_to_id: Dict[str, int] = {}

        # {symptom_id: {'name': str, 'severity_weight': float}}
        self.symptoms: Dict[int, dict] = {}
        # {symptom_name: symptom_id}
        self.symptom_name_to_id: Dict[str, int] = {}

        # {disease_id: {symptom_id: (log_p_given_disease, log_1_minus_p_given_disease)}}
        self.log_probs: Dict[int, Dict[int, Tuple[float, float]]] = {}

        self._load_all_data()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_all_data(self) -> None:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        cur = conn.cursor()

        # Diseases + priors
        for row in cur.execute(
            "SELECT id, name, prior_probability, description FROM diseases"
        ):
            d_id, name, prior, description = row
            log_prior = math.log(prior) if prior and prior > 0 else math.log(1e-10)
            self.diseases[d_id] = {
                'name': name,
                'log_prior': log_prior,
                'description': description or '',
                'precautions': [],
            }
            self.disease_name_to_id[name] = d_id
            self.log_probs[d_id] = {}

        # Precautions
        for row in cur.execute(
            "SELECT disease_id, precaution_text FROM precautions ORDER BY disease_id"
        ):
            d_id, text = row
            if d_id in self.diseases and text:
                self.diseases[d_id]['precautions'].append(text)

        # Symptoms
        for row in cur.execute(
            "SELECT id, name, severity_weight FROM symptoms"
        ):
            s_id, name, severity = row
            self.symptoms[s_id] = {
                'name': name,
                'severity_weight': severity if severity is not None else 0.5,
            }
            self.symptom_name_to_id[name] = s_id

        # Probabilities — derivăm (log_p, log_1mp) din p_given_disease
        for row in cur.execute(
            "SELECT disease_id, symptom_id, p_given_disease FROM symptom_probabilities"
        ):
            d_id, s_id, p = row
            # Laplace smoothing garantează 0 < p < 1, dar clampăm defensiv
            p = max(1e-9, min(1 - 1e-9, p))
            self.log_probs[d_id][s_id] = (math.log(p), math.log(1.0 - p))

        conn.close()

    # ------------------------------------------------------------------
    # Inferenţă Bayesiană
    # ------------------------------------------------------------------

    def compute_posteriors(self, observed: Dict[str, int]) -> Dict[str, float]:
        """
        Calculează P(boală | simptome_observate) pentru toate bolile.

        observed: {'high_fever': 1, 'fatigue': 0}
          1 = simptom prezent, 0 = absent
          Simptomele "Nu știu" NU apar în observed (ignorate complet).

        Returnează: {'dengue': 0.45, 'malaria': 0.30, ...} — sumă = 1.0
        """
        log_scores: Dict[str, float] = {}

        for d_id, d_data in self.diseases.items():
            score = d_data['log_prior']

            for symptom_name, value in observed.items():
                s_id = self.symptom_name_to_id.get(symptom_name)
                if s_id is None:
                    continue
                sym_probs = self.log_probs[d_id].get(s_id)
                if sym_probs is None:
                    continue
                log_p, log_1mp = sym_probs
                score += log_p if value == 1 else log_1mp

            log_scores[d_data['name']] = score

        # Softmax numeric stabil
        max_score = max(log_scores.values())
        exp_scores = {d: math.exp(s - max_score) for d, s in log_scores.items()}
        total = sum(exp_scores.values())
        return {d: v / total for d, v in exp_scores.items()}

    # ------------------------------------------------------------------
    # Rezultate formatate
    # ------------------------------------------------------------------

    def get_top_n_diagnoses(
        self, posteriors: Dict[str, float], n: int = 5
    ) -> List[dict]:
        """
        Returnează top N diagnostice sortate descrescător, cu toate datele necesare
        pentru raportul final (description, precautions incluse).
        """
        sorted_diags = sorted(posteriors.items(), key=lambda x: x[1], reverse=True)
        result = []
        for name, prob in sorted_diags[:n]:
            d_id = self.disease_name_to_id.get(name)
            if d_id is None:
                continue
            d_data = self.diseases[d_id]
            result.append({
                'name': name,
                'display': self._sanitize_display_name(name),
                'probability': prob,
                'description': d_data['description'],
                'precautions': d_data['precautions'],
            })
        return result

    # ------------------------------------------------------------------
    # Acces date pentru InformationGainSelector și API
    # ------------------------------------------------------------------

    def get_symptom_display(self, symptom_name: str) -> str:
        """'high_fever' → 'High fever'"""
        return symptom_name.replace('_', ' ').capitalize()

    def get_all_symptom_names(self) -> List[str]:
        return [s['name'] for s in self.symptoms.values()]

    def get_symptom_severity(self, symptom_name: str) -> float:
        s_id = self.symptom_name_to_id.get(symptom_name)
        if s_id is None:
            return 0.5
        return self.symptoms[s_id]['severity_weight']

    def get_p_given_disease(self, symptom_name: str, disease_name: str) -> float:
        """
        Returnează P(simptom=1 | boală).
        Fallback 0.5 dacă datele lipsesc (neutru în calcul).
        """
        s_id = self.symptom_name_to_id.get(symptom_name)
        d_id = self.disease_name_to_id.get(disease_name)
        if s_id is None or d_id is None:
            return 0.5
        log_p, _ = self.log_probs[d_id].get(s_id, (math.log(0.5), math.log(0.5)))
        return math.exp(log_p)

    def get_disease_description(self, disease_name: str) -> str:
        d_id = self.disease_name_to_id.get(disease_name)
        if d_id is None:
            return ''
        return self.diseases[d_id]['description']

    def get_disease_precautions(self, disease_name: str) -> List[str]:
        d_id = self.disease_name_to_id.get(disease_name)
        if d_id is None:
            return []
        return self.diseases[d_id]['precautions']

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sanitize_display_name(self, name: str) -> str:
        """Curăță numele bolilor pentru display: spații duble, title case."""
        cleaned = re.sub(r'\s+', ' ', name).strip()
        return cleaned.title()
