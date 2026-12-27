# Understand your project before presenting it

## 30-second introduction

I created a research prototype that compares centralized logistic regression with Federated Averaging for hospital readmission prediction. I use a public UCI dataset and simulate three clients with different readmission distributions. Each client trains on its own partition, and the server combines their parameter updates. I evaluated both models on the same held-out patients. Their accuracy and ROC-AUC were very similar, but their recall remains limited. This is an educational simulation, not a clinical tool or a guarantee of privacy.

## Explain the pipeline in five steps

1. Load the dataset and convert any recorded readmission into a binary label.
2. Split by patient ID to prevent a repeated patient appearing in both train and test; fit imputation, encoding and scaling only on training.
3. Centralized model learns from all training encounters.
4. Simulated clients train separately for five epochs; the server takes a sample-weighted average; repeat 20 rounds.
5. Evaluate both models on the same unseen test patients and review performance and subgroup results.

## Likely interview questions

- **What is logistic regression?** It outputs a probability using a weighted sum of inputs passed through a sigmoid; a threshold gives a binary class.
- **What is FedAvg?** Weighted averaging of clients' updated model parameters, with clients that have more local examples given proportionally more weight.
- **What does non-IID mean?** Clients do not have identical data distributions; the three client partitions here have intentionally different positive-label rates.
- **Why use patient IDs for splitting?** Encounters can repeat for one patient. Splitting patients prevents the same patient's records appearing in both training and evaluation.
- **What was wrong with the previous pipeline?** Fitting category encoding and imputation before the split could expose held-out information. The corrected version fits transformations only on training records and splits by patient.
- **What does 61.93% mean?** It is the fraction of test encounters classified correctly by the federated model in one fixed-split experiment.
- **Why not use only accuracy?** Class imbalance and false negatives matter. Federated recall is 35.98%, meaning it identified only about 36% of actual positive cases at the default threshold.
- **Does federated learning guarantee privacy?** No. The simulation uses centrally fitted preprocessing; updates can leak information, and there is no secure aggregation or differential privacy.
- **Is the model suitable for doctors?** No, it is an educational experiment with limited recall on historical data and no clinical validation.
- **Why are the models' results close?** Both use the same processed data and a simple linear model. Similar measured results are evidence from this split, not proof of equivalence.
- **What would you improve next?** Tune using validation only, repeat across seeds, use more realistic patient-grouped client partitions, test additional privacy mechanisms and compare stronger models.

## Practice independently

Start with model.py: write your own sigmoid function, explain each line in train_model, and calculate FedAvg by hand for tiny example clients. Next, run train.py and trace one round. Try changing alpha in a separate report directory, then compare client distributions. Don't claim you understand a feature until you can explain it or reproduce it without copying.

## Suggested résumé bullet (only use after understanding and verifying)

Developed a simulated three-client federated logistic regression experiment on 101,766 historical encounters, implementing sample-weighted FedAvg and patient-disjoint evaluation; observed 61.93% held-out accuracy and 0.6502 ROC-AUC with documented limitations.
