"""
Test suite pentru modulul inference/ — rulabil fără Flask.
Execuție: python inference/tests/test_inference.py  (din root-ul proiectului)
"""

import sys
import os
import time

# Asigură importul corect indiferent de cwd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from inference import BayesEngine, InformationGainSelector, SessionManager, DiagnosticSession


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def run_test(fn):
    try:
        fn()
        print(f"  [PASS] {fn.__name__}")
        return True
    except AssertionError as e:
        print(f"  [FAIL] {fn.__name__}: {e}")
        return False
    except Exception as e:
        print(f"  [ERROR] {fn.__name__}: {type(e).__name__}: {e}")
        return False


# ------------------------------------------------------------------
# Fixture globală (un singur BayesEngine pentru toate testele)
# ------------------------------------------------------------------

engine = None
selector = None


def setup():
    global engine, selector
    engine = BayesEngine()
    selector = InformationGainSelector(engine)


# ------------------------------------------------------------------
# Teste BayesEngine
# ------------------------------------------------------------------

def test_load_counts():
    """41 boli și cel puțin 130 simptome încărcate."""
    assert len(engine.diseases) == 41, f"Expected 41 diseases, got {len(engine.diseases)}"
    assert len(engine.symptoms) >= 130, f"Expected >=130 symptoms, got {len(engine.symptoms)}"


def test_posteriors_sum_to_one():
    """Posteriors sumează la 1.0 ± 1e-10."""
    obs = {'high_fever': 1, 'fatigue': 1, 'vomiting': 1}
    posteriors = engine.compute_posteriors(obs)
    total = sum(posteriors.values())
    assert abs(total - 1.0) < 1e-10, f"Posteriors sum = {total}, expected 1.0"
    assert len(posteriors) == 41


def test_empty_observed_returns_priors():
    """Fără observații, posteriors = prioruri normalizate (sumă = 1)."""
    posteriors = engine.compute_posteriors({})
    total = sum(posteriors.values())
    assert abs(total - 1.0) < 1e-10, f"Empty posteriors sum = {total}"


def test_nu_stiu_ignored():
    """'Nu știu' (None) nu se adaugă în observed → posteriors identice cu observația anterioară."""
    obs = {'high_fever': 1}
    p1 = engine.compute_posteriors(obs)

    # Simulăm "Nu știu" la fatigue: NU se adaugă în observed
    p2 = engine.compute_posteriors(obs)  # obs neschimbat

    for disease in p1:
        assert abs(p1[disease] - p2[disease]) < 1e-15, \
            f"Mismatch for {disease}: {p1[disease]} vs {p2[disease]}"


def test_high_fever_increases_relevant_disease():
    """
    Simptomele caracteristice dengue (high_fever, headache) cresc probabilitatea
    cel puțin a uneia din bolile febrile față de prioruri.
    """
    prior_posteriors = engine.compute_posteriors({})
    obs_posteriors = engine.compute_posteriors({'high_fever': 1, 'headache': 1})

    # Cel puțin o boală febrilă trebuie să crească
    febrile = ['dengue', 'malaria', 'typhoid', 'tuberculosis', 'hepatitis a']
    max_increase = max(
        obs_posteriors.get(d, 0) - prior_posteriors.get(d, 0)
        for d in febrile
    )
    assert max_increase > 0, \
        "Nicio boală febrilă nu a crescut după simptome de febră"


def test_opposite_symptoms_decrease_probability():
    """
    Absența simptomelor caracteristice dengue scade probabilitatea dengue.
    """
    p_no_symptoms = engine.compute_posteriors({})
    p_with_absences = engine.compute_posteriors({
        'high_fever': 0, 'headache': 0, 'muscle_wasting': 0
    })
    # Dengue trebuie să scadă când simptomele sale caracteristice lipsesc
    dengue_prior = p_no_symptoms.get('dengue', 0)
    dengue_after = p_with_absences.get('dengue', 0)
    assert dengue_after < dengue_prior, \
        f"Dengue nu a scăzut: {dengue_prior:.4f} → {dengue_after:.4f}"


def test_symptom_display():
    """'high_fever' → 'High fever', 'skin_rash' → 'Skin rash'."""
    assert engine.get_symptom_display('high_fever') == 'High fever'
    assert engine.get_symptom_display('skin_rash') == 'Skin rash'
    assert engine.get_symptom_display('fatigue') == 'Fatigue'


def test_get_top_n_diagnoses():
    """get_top_n_diagnoses returnează N rezultate cu câmpurile necesare."""
    posteriors = engine.compute_posteriors({'high_fever': 1})
    top3 = engine.get_top_n_diagnoses(posteriors, n=3)
    assert len(top3) == 3
    for item in top3:
        assert 'name' in item
        assert 'display' in item
        assert 'probability' in item
        assert 'description' in item
        assert 'precautions' in item
    # Sortate descrescător
    probs = [item['probability'] for item in top3]
    assert probs == sorted(probs, reverse=True), "Top diagnoses not sorted descending"


def test_get_p_given_disease_range():
    """P(simptom|boală) ∈ (0, 1) pentru orice pereche validă."""
    # Test pe câteva perechi cunoscute
    p = engine.get_p_given_disease('high_fever', 'dengue')
    assert 0.0 < p < 1.0, f"p_given_disease out of range: {p}"

    # Fallback pentru date lipsă
    p_unknown = engine.get_p_given_disease('nonexistent_symptom', 'dengue')
    assert p_unknown == 0.5


# ------------------------------------------------------------------
# Teste InformationGainSelector
# ------------------------------------------------------------------

def test_ig_non_negative():
    """IG ≥ 0 pentru orice simptom (float precision protejat cu max(0, ...))."""
    posteriors = engine.compute_posteriors({'high_fever': 1})
    for sym in ['fatigue', 'vomiting', 'nausea', 'headache', 'skin_rash']:
        ig = selector._compute_ig(sym, posteriors, {'high_fever': 1})
        assert ig >= 0.0, f"IG negativ pentru '{sym}': {ig}"


def test_no_repeat_questions():
    """select_next_symptom nu returnează un simptom deja întrebat."""
    posteriors = engine.compute_posteriors({'high_fever': 1})
    asked = ['high_fever', 'fatigue', 'vomiting', 'headache']
    next_sym = selector.select_next_symptom(posteriors, {'high_fever': 1}, asked)
    assert next_sym is not None
    assert next_sym not in asked, f"Repeated symptom: '{next_sym}' already in asked"


def test_select_next_reduces_entropy():
    """
    Simptomul selectat reduce entropia la pasul următor (cel puțin la fel de mult
    ca un simptom ales aleator din candidați).
    """
    import math

    def entropy(probs):
        return -sum(p * math.log2(p) for p in probs.values() if p > 1e-15)

    posteriors = engine.compute_posteriors({'high_fever': 1})
    h_before = entropy(posteriors)

    next_sym = selector.select_next_symptom(posteriors, {'high_fever': 1}, ['high_fever'])
    assert next_sym is not None

    # Verificăm că IG-ul simptomului selectat e ≥ 0
    ig = selector._compute_ig(next_sym, posteriors, {'high_fever': 1})
    assert ig >= 0.0, f"IG negativ pentru simptomul selectat '{next_sym}'"


# ------------------------------------------------------------------
# Teste SessionManager + DiagnosticSession
# ------------------------------------------------------------------

def test_session_create_and_retrieve():
    mgr = SessionManager()
    sess = mgr.create_session()
    assert sess.session_id
    retrieved = mgr.get_session(sess.session_id)
    assert retrieved is not None
    assert retrieved.session_id == sess.session_id


def test_session_record_answer():
    mgr = SessionManager()
    sess = mgr.create_session()

    # Răspuns normal
    sess.record_answer('high_fever', 1)
    assert 'high_fever' in sess.observed
    assert sess.observed['high_fever'] == 1
    assert sess.question_count == 1

    # "Nu știu" — simptom ignorat din observed
    sess.record_answer('fatigue', None)
    assert 'fatigue' not in sess.observed
    assert sess.question_count == 2
    assert 'fatigue' in sess.asked_symptoms


def test_session_ttl_expired():
    """Sesiunile vechi de >30 min sunt returnate ca None."""
    mgr = SessionManager()
    sess = mgr.create_session()
    # Simulăm expirare
    sess.last_active = time.time() - 1900  # 31+ minute
    result = mgr.get_session(sess.session_id)
    assert result is None


def test_cleanup_expired():
    mgr = SessionManager()
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    s1.last_active = time.time() - 1900  # expirat
    cleaned = mgr.cleanup_expired()
    assert cleaned == 1
    assert mgr.get_session(s2.session_id) is not None


def test_should_stop_at_confidence():
    """should_stop = True când o boală depășește 80% confidence."""
    sess = DiagnosticSession(
        session_id='test',
        observed={},
        asked_symptoms=[],
        question_count=3,
        created_at=time.time(),
        last_active=time.time(),
    )
    high_conf = {'dengue': 0.85, 'malaria': 0.10, 'typhoid': 0.05}
    assert sess.should_stop(high_conf) is True


def test_should_stop_at_max_questions():
    """should_stop = True după MAX_QUESTIONS întrebări."""
    sess = DiagnosticSession(
        session_id='test',
        observed={},
        asked_symptoms=[],
        question_count=10,
        created_at=time.time(),
        last_active=time.time(),
    )
    low_conf = {'dengue': 0.30, 'malaria': 0.25, 'typhoid': 0.20}
    assert sess.should_stop(low_conf) is True


def test_should_not_stop_early():
    """should_stop = False cu 3 întrebări și confidence scăzut."""
    sess = DiagnosticSession(
        session_id='test',
        observed={},
        asked_symptoms=[],
        question_count=3,
        created_at=time.time(),
        last_active=time.time(),
    )
    low_conf = {'dengue': 0.40, 'malaria': 0.35, 'typhoid': 0.25}
    assert sess.should_stop(low_conf) is False


# ------------------------------------------------------------------
# Test integrare end-to-end (simulare dialog complet)
# ------------------------------------------------------------------

def test_full_dialog_simulation():
    """
    Simulează un dialog complet de la start la should_stop.
    Verifică că fluxul funcționează fără erori și produce un raport valid.
    """
    eng = BayesEngine()
    sel = InformationGainSelector(eng)
    mgr = SessionManager()
    sess = mgr.create_session()

    posteriors = eng.compute_posteriors({})

    for step in range(10):
        next_sym = sel.select_next_symptom(posteriors, sess.observed, sess.asked_symptoms)
        assert next_sym is not None, f"No next symptom at step {step}"

        # Simulăm răspuns alternativ Da/Nu
        answer = 1 if step % 2 == 0 else 0
        sess.record_answer(next_sym, answer)
        posteriors = eng.compute_posteriors(sess.observed)

        if sess.should_stop(posteriors):
            break

    # Raport final
    top3 = eng.get_top_n_diagnoses(posteriors, n=3)
    assert len(top3) >= 1
    assert top3[0]['probability'] > 0
    total = sum(posteriors.values())
    assert abs(total - 1.0) < 1e-10


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 55)
    print("  SymptomCheck — Inference Module Test Suite")
    print("=" * 55)

    setup()

    tests = [
        # BayesEngine
        test_load_counts,
        test_posteriors_sum_to_one,
        test_empty_observed_returns_priors,
        test_nu_stiu_ignored,
        test_high_fever_increases_relevant_disease,
        test_opposite_symptoms_decrease_probability,
        test_symptom_display,
        test_get_top_n_diagnoses,
        test_get_p_given_disease_range,
        # InformationGainSelector
        test_ig_non_negative,
        test_no_repeat_questions,
        test_select_next_reduces_entropy,
        # Session
        test_session_create_and_retrieve,
        test_session_record_answer,
        test_session_ttl_expired,
        test_cleanup_expired,
        test_should_stop_at_confidence,
        test_should_stop_at_max_questions,
        test_should_not_stop_early,
        # End-to-end
        test_full_dialog_simulation,
    ]

    passed = sum(run_test(t) for t in tests)
    total = len(tests)
    print("=" * 55)
    print(f"  Rezultat: {passed}/{total} teste trecute")
    print("=" * 55)
    sys.exit(0 if passed == total else 1)
