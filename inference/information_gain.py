import math
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .bayes_engine import BayesEngine


class InformationGainSelector:
    MAX_CANDIDATES = 20

    def __init__(self, engine: 'BayesEngine'):
        self.engine = engine
        # Simptome pre-sortate descrescător după severity_weight.
        # La IG egal, simptomele grave sunt preferate — mai relevant medical.
        self._ordered_symptoms: List[str] = sorted(
            engine.get_all_symptom_names(),
            key=lambda s: engine.get_symptom_severity(s),
            reverse=True,
        )

    def select_next_symptom(
        self,
        posteriors: Dict[str, float],
        observed: Dict[str, int],
        asked_symptoms: List[str],
    ) -> Optional[str]:
        """
        Selectează simptomul cu Information Gain maxim (ponderat de severitate).

        asked_symptoms conține TOATE simptomele întrebate, inclusiv cele cu "Nu știu".
        """
        excluded = set(asked_symptoms)
        candidates = [
            s for s in self._ordered_symptoms if s not in excluded
        ][:self.MAX_CANDIDATES]

        if not candidates:
            return None

        ig_scores: Dict[str, float] = {}
        for sym in candidates:
            ig = self._compute_ig(sym, posteriors, observed)
            severity = self.engine.get_symptom_severity(sym)
            # Ponderare: simptomele grave sunt preferate la IG egal.
            # severity ∈ [0,1] → factor ∈ [1,2], nu inversează ordonarea IG.
            ig_scores[sym] = ig * (1.0 + severity)

        return max(ig_scores, key=ig_scores.get)

    def _compute_ig(
        self,
        symptom_name: str,
        posteriors: Dict[str, float],
        observed: Dict[str, int],
    ) -> float:
        """
        IG(S) = H(curent) - [P(S=1)*H(post|S=1) + P(S=0)*H(post|S=0)]
        """
        h_current = self._entropy(posteriors)

        p_s1 = self._estimate_p_symptom_present(symptom_name, posteriors)
        p_s0 = 1.0 - p_s1

        post_yes = self.engine.compute_posteriors({**observed, symptom_name: 1})
        post_no  = self.engine.compute_posteriors({**observed, symptom_name: 0})

        ig = h_current - (p_s1 * self._entropy(post_yes) + p_s0 * self._entropy(post_no))
        return max(0.0, ig)  # float precision safeguard

    def _entropy(self, probs: Dict[str, float]) -> float:
        """Entropia Shannon în biți (log2)."""
        h = 0.0
        for p in probs.values():
            if p > 1e-15:
                h -= p * math.log2(p)
        return h

    def _estimate_p_symptom_present(
        self,
        symptom_name: str,
        posteriors: Dict[str, float],
    ) -> float:
        """
        P(simptom=1) = Σ_d P(d|observate) * P(simptom=1|d)

        Folosește distribuția curentă de credință (posteriors), nu prevalența brută.
        """
        return sum(
            p_d * self.engine.get_p_given_disease(symptom_name, d_name)
            for d_name, p_d in posteriors.items()
        )
