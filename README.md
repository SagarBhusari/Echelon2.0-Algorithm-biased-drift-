# DriftSafe
### Monitoring Algorithmic Bias and Fairness Drift in Loan Approval Systems

DriftSafe is a machine learning fairness-monitoring project that examines how group-level disparities in automated loan approval decisions can evolve after model deployment.

The project simulates changes in applicant financial characteristics over successive time periods while keeping the underlying approval model fixed. It then evaluates how those changes affect approval outcomes across demographic and financial groups.

The objective is to demonstrate why fairness assessments should not stop at model deployment: a model that appears acceptably fair at launch may produce widening disparities as input data and applicant conditions change.

---

## Project Overview

The system is organised around two regional loan-approval scenarios:

- **India:** Uses a CSV-based loan application dataset and evaluates fairness across multiple sensitive attributes.
- **United States:** Uses an Excel-based loan application dataset and provides a corresponding fairness-monitoring backend and dashboard.

For each scenario, the workflow divides chronologically ordered applications into four periods:

| Period | Interpretation |
|---|---|
| T0 | Baseline / Model Deployment |
| T1 | Early Post-Deployment Drift |
| T2 | Intermediate Drift |
| T3 | Later Post-Deployment Drift |

A Logistic Regression classifier is trained on the baseline period (T0) and kept frozen during subsequent evaluations. Drift is then introduced into later periods to examine how group-wise approval outcomes change without retraining the model.

## Key Features

- **Temporal Fairness Monitoring:** Evaluates changes in group-level approval outcomes across four time periods.
- **Frozen Model Architecture:** Keeps the baseline Logistic Regression model unchanged after deployment.
- **Probabilistic Drift Simulation:** Introduces progressively stronger changes to selected applicant financial characteristics.
- **Multi-Dimensional Fairness Analysis:** Examines four demographic and financial group attributes.
- **Regional Analysis:** Includes separate India and US loan approval scenarios.
- **Interactive Dashboards:** Presents fairness indicators, approval rates, and trends through web interfaces.

## Fairness Dimensions

| Sensitive Attribute | Group Comparison |
|---|---|
| Age Group | Young vs. Middle-aged applicants |
| Income Segment | Low-income vs. Medium-income applicants |
| Product Type | Credit Card vs. Personal Loan applicants |
| Credit Score Group | Lower vs. Medium credit-score applicants |

Group definitions and available categories may differ between the regional datasets.

## Methodology

The project follows a sequential monitoring workflow:

1. **Data Preparation:** Loads loan application records, processes dates, prepares model features, and derives group attributes.
2. **Temporal Segmentation:** Sorts records chronologically and divides them into four sequential periods.
3. **Baseline Model Training:** Fits a StandardScaler and Logistic Regression model using T0 data.
4. **Drift Simulation:** Introduces progressively stronger, probabilistic changes to selected applicant characteristics.
5. **Frozen-Model Inference:** Applies the original model and scaler to subsequent periods without retraining.
6. **Fairness Evaluation:** Compares overall and group-level approval outcomes.
7. **Dashboard Presentation:** Displays fairness indicators and trends through regional dashboards.

## Fairness Metrics

### 1. Approval Rate

The proportion of applicants receiving a positive approval prediction.

\[
Approval\ Rate = \frac{Approved\ Applicants}{Total\ Applicants}
\]

### 2. Disparate Impact Ratio

Measures the ratio of the approval rate for a selected protected group relative to its reference group.

\[
DI = \frac{Protected\ Group\ Approval\ Rate}{Reference\ Group\ Approval\ Rate}
\]

A ratio below 0.80 is commonly used as a screening signal for potential adverse impact. It is a heuristic, not a universal legal or statistical test of fairness.

### 3. Approval Gap

Measures the absolute difference between approval rates across two groups.

\[
Approval\ Gap = |Protected\ Group\ Rate - Reference\ Group\ Rate|
\]

These metrics are evaluated across T0–T3 to identify changes in group-level outcomes over time.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Data Visualisation | Chart.js |
| Data Formats | CSV, XLSX |

## Repository Structure

```text
.
├── app.py
├── india.py
├── usa_model.py
├── Indiamodel.py
├── IndianData_final.csv
├── Dated Loan Approval Data.xlsx
├── WEB.html
├── dashboard.html
├── india.html
├── usa.html
└── assets/
```

### Core Files

- `india.py` — India-focused fairness monitoring pipeline with four sensitive attributes and probabilistic drift simulation.
- `usa_model.py` — US-focused modelling pipeline and fairness metrics backend.
- `Indiamodel.py` — Earlier India-specific implementation.
- `app.py` — Flask application with regional dashboard routes and a US metrics API endpoint.
- `india.html` and `usa.html` — Regional fairness dashboard interfaces.
- `WEB.html` and `dashboard.html` — Landing and dashboard interface pages.
- `IndianData_final.csv` and `Dated Loan Approval Data.xlsx` — Input datasets used by the regional pipelines.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/SagarBhusari/Echelon2.0-Algorithm-biased-drift-.git

cd Echelon2.0-Algorithm-biased-drift-
```

### 2. Install Dependencies

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install numpy pandas scikit-learn flask openpyxl
```

### 3. Run the Modelling Pipelines

For India:

```bash
python india.py
```

For the United States:

```bash
python usa_model.py
```

Ensure the corresponding dataset files are available at the paths expected by each script.

### 4. Launch the Flask Application

```bash
python app.py
```

Available routes:

- `http://127.0.0.1:5000/`
- `http://127.0.0.1:5000/india`
- `http://127.0.0.1:5000/usa`

The US metrics endpoint is available at:

```text
http://127.0.0.1:5000/api/usa?dimension=age_group
```

Supported dimensions include:

- `age_group`
- `income_segment`
- `product_type`
- `credit_score_group`

**Note:** Flask's default template configuration expects HTML files inside a `templates/` directory. The repository currently lists these HTML files at its root, so they must be placed in the expected directory for the Flask routes to render successfully.

## Scope and Limitations

- **Simulation-based analysis:** Post-deployment drift is introduced programmatically. The experiment does not establish actual discrimination by a real lending institution.
- **Proxy approval target:** The modelling scripts derive a binary approval label using credit-score and debt-to-income thresholds. This is a constructed target rather than necessarily an observed historical lending decision.
- **Synthetic drift assumptions:** Results depend on the selected drift parameters, affected-group selection, and random seed.
- **US dashboard:** The current US HTML dashboard uses hardcoded demonstration metrics rather than dynamically consuming the Flask API.
- **Fairness metrics:** Disparate impact and approval gaps capture selected aspects of group-level outcomes but do not establish individual fairness, causality, or regulatory compliance.
- **Dataset dependency:** Results depend on dataset quality, group definitions, preprocessing, and sample sizes.

DriftSafe is an exploratory fairness-monitoring prototype and simulation framework, not a production-ready credit decisioning or regulatory compliance system.

## Research Motivation

Automated lending decisions operate in environments where applicant profiles, financial conditions, and population distributions change over time. Monitoring only aggregate model performance can conceal changes in how different groups experience those decisions.

This project explores a central responsible-ML question:

> Can a model's group-level fairness profile deteriorate after deployment even when the model itself remains unchanged?

By holding the baseline model fixed and examining successive periods under simulated drift, DriftSafe provides a practical starting point for studying temporal fairness, model monitoring, and responsible machine learning.
