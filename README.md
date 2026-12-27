# Federated Healthcare AI
### Hospital Readmission Prediction with Federated Averaging

A reproducible machine-learning research project by Jaid Shaikh, CSE (AI & ML), D.Y. Patil College of Engineering & Technology, Kolhapur. This is a refined version of the earlier college research prototype.

**Research question:** Can three simulated clients collaboratively train a logistic regression model with performance comparable to training one centralized model, without exchanging raw records during the model-training loops?

> This is an educational experiment on historical, de-identified data, not a clinical decision system or a privacy guarantee.

![Centralized and federated held-out performance](reports/test_metrics.png)

## What the project demonstrates

- Data cleaning and consistent one-hot encoding fitted **only on training data**.
- Patient-disjoint train, validation and test splits to avoid repeated-patient leakage.
- Logistic regression implemented in NumPy (sigmoid, gradient descent, binary classification).
- Three non-IID simulated clients with different class proportions, and sample-weighted Federated Averaging (FedAvg).
- A controlled centralized vs. federated comparison, an uninformative constant baseline, a subgroup audit, and reproducible reports.
- A local, responsive HTML dashboard (`reports/index.html`) that opens in a browser without installing a web server.

## Architecture

```mermaid
flowchart TD
    A[UCI historical hospital encounters] --> B[Split by patient ID]
    B --> C[Training: fit preprocessing]
    B --> D[Validation and held-out test]
    C --> E[Centralized logistic regression]
    C --> F[Non-IID client partitions]
    F --> G[Client 1 local training]
    F --> H[Client 2 local training]
    F --> I[Client 3 local training]
    G --> J[Server: weighted FedAvg]
    H --> J
    I --> J
    J --> K[Global model: next round]
    K --> G
    K --> H
    K --> I
    E --> L[Same held-out test evaluation]
    K --> L
    D --> L
    L --> M[Metrics, charts and subgroup audit]
```

### How it works

Each of three simulated clients starts with the server's global weights, computes gradients using its own training partition, then returns its updated weights and bias. The server averages these by client sample count: w_global = sum(n_k × w_k) / sum(n_k). The cycle repeats for 20 rounds. The original project used the same number of clients, rounds and local epochs. Both models use five full-batch updates per cycle, for a central budget of 100 epochs and a federated budget of 20 × 5 local epochs per client. These are aligned iteration budgets, not a guarantee of identical compute or communication cost.

The preprocessing step is shared and learned centrally from the training subset in this simulation. No test records are involved in fitting it. During local gradient computations, the simulated server aggregates model updates rather than raw input rows. This single-process implementation does **not** provide real distributed storage or privacy.

## Dataset and target

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), UCI Machine Learning Repository, DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0. The historical dataset contains 101,766 encounters.

Target: `readmitted = NO` maps to 0, and both `<30` and `>30` map to 1. This is **any recorded readmission**, not 30-day-only readmission. The original 16 input features include age, race, gender, admission categories, hospital stay, laboratory and medication counts, previous visits and treatment indicators. Patient identifiers are used only for split grouping, never as model inputs.

| Split | Encounters | Unique patient IDs |
|---|---:|---:|
| Training | 65,243 | 45,771 |
| Validation | 16,370 | 11,443 |
| Test | 20,153 | 14,304 |

The train/validation/test patient groups do not overlap. Encounter proportions only approximately follow 64/16/20 because whole patient groups are assigned together. Validation is used to display the learning trajectory; the test set is used once after the default run. All settings are fixed in advance; do not tune thresholds or rounds on the test results.

## Reproduced experiment results

The corrected implementation was run on the full official dataset with seed 42, learning rate 0.05, Dirichlet alpha 0.5, and threshold 0.5. These are fresh results from this repository, not copied from the original paper.

| Held-out test metric | Centralized | Federated | Constant baseline |
|---|---:|---:|---:|
| Accuracy | 61.96% | 61.93% | 54.65% |
| Precision | 64.09% | 64.34% | 0.00% |
| Recall | 36.62% | 35.98% | 0.00% |
| F1 | 0.4661 | 0.4615 | 0.0000 |
| ROC-AUC | 0.6503 | 0.6502 | 0.5000 |
| Average precision | 0.6119 | 0.6118 | 0.4535 |

The federated and centralized models had comparable discrimination on this particular split. Accuracy exceeds the constant baseline, but recall is only around 36%; many readmitted encounters are missed. Neither model is clinically validated. No confidence intervals, multiple-seed stability or external validation were performed, so this is an observed comparison, not proof of statistical equivalence.

![Confusion matrices](reports/confusion_matrices.png)
![Validation trajectory](reports/validation_curve.png)
![Non-IID client distributions](reports/client_distribution.png)

Client positive rates differ substantially: approximately 34.2%, 97.1% and 23.4%. They are synthetic label-based partitions, not the actual 130 hospitals. Training encounters for the same patient may appear in different simulated clients. No patient overlap exists across train, validation and test.

The descriptive subgroup audit in [subgroups.csv](reports/subgroups.csv) reports accuracy, recall and false-positive rate for race, gender and age; rates are suppressed when their denominator has fewer than 30 encounters. For example, federated recall is about 34.6% for AfricanAmerican and 36.6% for Caucasian encounters. These differences are not causal or proof of bias/fairness, and sample sizes differ. Sensitive attributes are included to preserve the original experimental feature set; evaluating their removal and impact is future work.

## Run locally (Windows / PowerShell)

Install Python 3.10–3.12 and open the extracted folder in VS Code. Use the integrated terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No activation is necessary, so these commands avoid PowerShell execution-policy issues. If `python` is not recognized, use `py -3` for the first line. If automatic download fails, download the ZIP from the official UCI page, extract `diabetic_data.csv` into `data/`, and continue with training.

On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python` in subsequent commands.

Optional: run an alternate experiment in a **separate** output directory so the default reports are preserved.

```bash
python train.py --data data/diabetic_data.csv --rounds 10 --alpha 1.0 --out reports_experiment
```

Open `reports/index.html` in a web browser to see the dashboard. It contains aggregate data only. View `reports/metrics.json` for full settings, dataset hash, counts and metrics. Dependencies and exact versions used for this run are in `requirements.txt` and `requirements-tested.txt`.

## Repository layout

```text
federated-healthcare-ai/
├── model.py                 # Preprocessing, gradient descent, client split, FedAvg
├── train.py                 # Training, evaluation and report generation
├── download_data.py         # Official dataset downloader
├── requirements.txt
├── requirements-tested.txt
├── data/README.md           # Dataset provenance (raw CSV not committed)
├── reports/                 # Actual aggregate metrics, charts, subgroup CSV, dashboard
├── tests/test_model.py      # 8 automated tests; no dataset download required
├── INTERVIEW_GUIDE.md       # Plain-English explanations and practice questions
├── GITHUB_GUIDE.md          # Steps to publish the repository
└── README.md
```

## Limitations and next steps

1. No secure aggregation, differential privacy or encrypted network protocol; model parameters can also leak information. Shared preprocessing is centralized in the simulation.
2. Synthetic clients do not validate generalization across real hospitals. The historical dataset may not match current clinical practice.
3. Model discrimination and recall are limited. More advanced models, validation-based calibration/threshold selection, patient-group-aware multi-seed testing and confidence intervals are sensible next steps.
4. Subgroup differences are descriptive only. This experiment makes no medical recommendation and should not be deployed for decisions about real patients.
5. The project uses an encounter-level outcome that depends on what is recorded in the historical dataset, not an independently verified future readmission.

## Testing and attribution

The unit and end-to-end tests cover group separation, target mapping, training-only preprocessing, partition integrity, FedAvg, gradient descent, small-group suppression and report creation. The real-data run was completed separately using the official UCI source. See [dataset attribution](data/README.md). The original project was built for an academic research demonstration; this revision improves reproducibility and documentation.
