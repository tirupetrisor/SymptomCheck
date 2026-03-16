# Module Documentation: Knowledge Base
**Medical Expert System: SymptomCheck**
**Module Lead:** Țîru Petrișor-Gabriel-Daniel

## 1. General Description

This document presents the architecture, theoretical foundation, and usage instructions for the Knowledge Base module of the SymptomCheck expert system. The primary role of this module is to manage the Extract, Transform, Load (ETL) process of raw medical data (CSV format) and to generate a relational database optimized for rapid querying. The resulting database provides the statistical and descriptive parameters required by the inference engine and the graphical user interface.

## 2. Theoretical Foundation

The system was designed based on a probabilistic model using the Naive Bayes classifier, replacing the traditional deterministic rule-based approach (Forward/Backward Chaining). This architectural decision reflects the inherent uncertainty of medical diagnosis, where the presence of a symptom indicates a probability rather than an absolute certainty.

The module processes and stores two fundamental types of probabilities:
* **Prior Probability:** The frequency of a disease's occurrence relative to the total number of cases in the historical dataset.
* **Likelihood:** The conditional probability that a symptom is present given a specific diagnosis. To ensure the mathematical stability of the classifier and to avoid "zero probability" errors (which would completely nullify calculations in the Bayes formula), the algorithm integrates the Laplace Smoothing method (using the constant alpha = 1).

## 3. Directory Structure

The module is isolated within its own directory, structured as follows:

* `data/` - Directory containing the original datasets in .csv format (the main dataset, disease descriptions, symptom severity indices, and medical precautions).
* `schema.sql` - The Data Definition Language (DDL) script that establishes the relational schema (tables, data types, primary keys, and foreign keys).
* `populate_db.py` - The main data processing script. It cleans the textual data, performs probabilistic calculations, and populates the tables.
* `validate_db.py` - The automated testing script for data quality and structural integrity.
* `symptomcheck.db` - The final SQLite database, automatically generated following the execution of the scripts, representing the final product of this module.

## 4. Database Architecture (symptomcheck.db)

The database adheres to relational normalization principles and consists of 4 main tables:

### 4.1. The `diseases` Table
Stores the nomenclature of medical conditions recognized by the system.
* `id` (INTEGER, Primary Key): Unique numeric identifier.
* `name` (TEXT): Standardized name of the disease.
* `prior_probability` (REAL): The prior probability of the condition calculated based on its recurrence in the dataset.
* `description` (TEXT): Detailed medical description intended for display to the end user.

### 4.2. The `symptoms` Table
Manages the complete list of symptoms identifiable by the system.
* `id` (INTEGER, Primary Key): Unique numeric identifier.
* `name` (TEXT): Name of the symptom, standardized format (lowercase, spaces replaced by underscores).
* `severity_weight` (REAL): Severity index associated with the symptom, mathematically normalized to a continuous interval of [0, 1].

### 4.3. The `symptom_probabilities` Table
Represents the probabilistic matrix correlating each disease with every symptom. This is the core data for the inference engine.
* `disease_id` (INTEGER, Foreign Key): Reference to the diseases table.
* `symptom_id` (INTEGER, Foreign Key): Reference to the symptoms table.
* `p_given_disease` (REAL): The probability of the symptom being present if the disease is confirmed.
* `p_given_no_disease` (REAL): The probability of the symptom being present in the absence of the respective disease.

### 4.4. The `precautions` Table
Contains medical recommendations and first aid measures specific to each diagnosis.
* `id` (INTEGER, Primary Key): Unique identifier.
* `disease_id` (INTEGER, Foreign Key): Reference to the diseases table.
* `precaution_text` (TEXT): The descriptive text of the recommended measure.

## 5. Operating Procedures (Generation and Testing)

Should any modifications, corrections, or updates occur in the raw datasets within the `data/` directory, the database must be regenerated. This process is fully automated and requires the sequential execution of two scripts directly from the command line, within the `knowledge_base` directory.

### 5.1. Generation Phase
Execute the command in the terminal:

    python populate_db.py

This operation will initiate the following processes: it will delete the previous version of the database (if it exists), execute the instructions in schema.sql to recreate the empty structure, read the CSV files, standardize the data (resolving formatting discrepancies and identified typographical errors), calculate the probability indices, and populate the relational tables.

### 5.2. Validation and Quality Assurance Phase
After populating the database, execute the command in the terminal:

    python validate_db.py

This script constitutes an in-depth integrity test (Unit Test) that certifies the validity of the knowledge base, ensuring the following:
1. All calculated probabilistic values fall strictly within the mathematically valid interval of [0, 1].
2. No condition is registered without a textual description and without at least one precautionary measure (thus ensuring the user interface will not generate blank screens).
3. All symptoms present in the system have an accurately assigned severity index.
4. The data structure consistently responds to complex queries by extracting a sample of conditions and displaying the symptoms most strongly correlated with them.

