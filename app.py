from flask import Flask, render_template, request, redirect, url_for, session
from inference import BayesEngine, InformationGainSelector, SessionManager

app = Flask(__name__)
app.secret_key = "o_cheie_foarte_secreta_si_sigura"

engine = BayesEngine()
session_manager = SessionManager()


@app.route('/', methods=['GET', 'POST'])
def index():
    # 1. Preluăm sau creăm sesiunea
    if 'session_id' not in session:
        diag_session = session_manager.create_session()
        session['session_id'] = diag_session.session_id
    else:
        diag_session = session_manager.get_session(session['session_id'])
        if diag_session is None:
            diag_session = session_manager.create_session()
            session['session_id'] = diag_session.session_id

    # Preluăm toate simptomele din baza de date pentru bara de căutare
    all_symptoms = engine.get_all_symptom_names()
    # Le sortăm alfabetic pentru a fi mai ușor de găsit în listă
    all_symptoms.sort()

    # 2. Dacă utilizatorul a căutat și adăugat un simptom
    if request.method == 'POST':
        symptom_name = request.form.get('symptom_name')

        # Ne asigurăm că simptomul există în baza de date și nu a fost deja adăugat
        if symptom_name in all_symptoms and symptom_name not in diag_session.observed:
            # Înregistrăm simptomul ca fiind PREZENT (valoarea 1)
            diag_session.record_answer(symptom_name, 1)

        return redirect(url_for('index'))

    # 3. Calculăm diagnosticul în timp real bazat pe simptomele introduse până acum
    top_diagnoses = []
    if diag_session.observed:
        posteriors = engine.compute_posteriors(diag_session.observed)
        top_diagnoses = engine.get_top_n_diagnoses(posteriors, n=3)

    return render_template(
        'index.html',
        all_symptoms=all_symptoms,
        observed_symptoms=diag_session.observed,
        diagnoses=top_diagnoses
    )


@app.route('/reset')
def reset():
    # Ștergem sesiunea curentă pentru a o lua de la capăt
    if 'session_id' in session:
        session_manager.delete_session(session['session_id'])
        session.pop('session_id', None)
    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run()