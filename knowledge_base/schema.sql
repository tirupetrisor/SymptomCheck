-- knowledge_base/schema.sql

CREATE TABLE IF NOT EXISTS diseases(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE,
    prior_probability REAL,
    description TEXT
);

CREATE TABLE IF NOT EXISTS symptoms(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE,
    severity_weight REAL
);

CREATE TABLE IF NOT EXISTS symptom_probabilities(
    disease_id INTEGER REFERENCES diseases(id),
    symptom_id INTEGER REFERENCES symptoms(id),
    p_given_disease REAL,
    p_given_no_disease REAL,
    PRIMARY KEY (disease_id, symptom_id)
);

CREATE TABLE IF NOT EXISTS precautions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    disease_id INTEGER REFERENCES diseases(id),
    precaution_text TEXT
);