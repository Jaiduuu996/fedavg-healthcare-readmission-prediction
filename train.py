"""Run the experiment and produce reproducible, aggregate-only reports."""
import argparse
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from model import (load_data, patient_splits, preprocessor, partition_clients,
                   train_model, fedavg, probabilities, metrics, subgroup_metrics)


def experiment(path, out, rounds=20, local_epochs=5, alpha=.5, lr=.05, seed=42,
               dataset_label="UCI Diabetes 130-US Hospitals"):
    if rounds < 1 or local_epochs < 1 or lr <= 0:
        raise ValueError("Rounds, epochs and learning rate must be positive.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, groups = load_data(path)
    tr, va, te = patient_splits(groups, seed)
    assert not set(groups[tr]) & set(groups[te])
    assert not set(groups[va]) & set(groups[te])
    assert not set(groups[tr]) & set(groups[va])
    for split in (tr, va, te):
        if len(set(y[split])) < 2:
            raise ValueError("Each split needs both target classes.")
    # Shared feature schema learned only from training data in this simulation.
    prep = preprocessor()
    A = prep.fit_transform(X.iloc[tr])
    V = prep.transform(X.iloc[va])
    T = prep.transform(X.iloc[te])
    yt, yv, ye = y[tr], y[va], y[te]
    clients = partition_clients(yt, alpha=alpha, seed=seed)
    dist = [{"client": i+1, "n": len(idx), "negative": int((yt[idx]==0).sum()),
             "positive": int((yt[idx]==1).sum())} for i, idx in enumerate(clients)]
    client_data = [(A[idx], yt[idx]) for idx in clients]
    wc, wf = np.zeros(A.shape[1]), np.zeros(A.shape[1])
    bc = bf = 0.
    history = []
    for r in range(1, rounds+1):
        wc, bc = train_model(A, yt, wc, bc, lr, local_epochs)
        updates = [train_model(a, b, wf, bf, lr, local_epochs) for a, b in client_data]
        wf, bf = fedavg(updates, [len(idx) for idx in clients])
        for name, w, b in [("Centralized", wc, bc), ("Federated", wf, bf)]:
            m = metrics(yv, probabilities(V, w, b))
            history.append({"round": r, "model": name, "f1": m["f1"], "roc_auc": m["roc_auc"]})
        print(f"Round {r:02}/{rounds}: {len(clients)} local updates aggregated")
    pred = {"Centralized": probabilities(T, wc, bc),
            "Federated": probabilities(T, wf, bf),
            "Constant baseline": np.full(len(te), yt.mean())}
    results = {k: metrics(ye, v) for k, v in pred.items()}
    group = subgroup_metrics(X.iloc[te], ye, {k:v for k,v in pred.items() if k!="Constant baseline"})
    group.to_csv(out / "subgroups.csv", index=False)
    pd.DataFrame(history).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(dist).to_csv(out / "client_distribution.csv", index=False)
    report = {
        "dataset": dataset_label, "dataset_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "settings": {"seed": seed, "rounds": rounds, "local_epochs": local_epochs,
                     "central_epochs": rounds*local_epochs, "learning_rate": lr, "dirichlet_alpha": alpha,
                     "threshold": .5},
        "splits": {k: {"encounters": len(idx), "patients": len(np.unique(groups[idx])),
                        "readmitted_fraction": float(y[idx].mean())}
                   for k, idx in [("train",tr),("validation",va),("test",te)]},
        "feature_count": int(A.shape[1]), "test_metrics": results,
    }
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    make_charts(results, history, dist, out)
    make_report(report, out)
    for k, m in results.items():
        print(f"{k}: accuracy={m['accuracy']:.4f}, F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}")
    return report


def make_charts(results, history, dist, out):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    colors = ["#146c94","#da8548","#a5a9b0"]
    names = ["accuracy","precision","recall","f1","roc_auc","average_precision"]
    fig, ax = plt.subplots(figsize=(10,4.5))
    x = np.arange(len(names))
    for i,(k,m) in enumerate(results.items()):
        ax.bar(x+(i-1)*.25,[m[n] or 0 for n in names],.23,label=k,color=colors[i])
    ax.set_xticks(x,["Accuracy","Precision","Recall","F1","ROC-AUC","Avg precision"])
    ax.set_ylim(0,1.05); ax.set_title("Held-out test performance"); ax.legend(loc="upper right")
    ax.grid(axis="y",alpha=.2); fig.tight_layout(); fig.savefig(out/"test_metrics.png",dpi=160);plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(8,4))
    for ax, (name,m) in zip(axes, list(results.items())[:2]):
        cm = np.asarray(m["confusion_matrix"])
        ax.imshow(cm,cmap="Blues")
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#173047")
        ax.set_xticks([0,1],["No","Yes"]);ax.set_yticks([0,1],["No","Yes"])
        ax.set_title(name);ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
    fig.suptitle("Held-out test confusion matrices");fig.tight_layout();fig.savefig(out/"confusion_matrices.png",dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.5))
    h=pd.DataFrame(history)
    for i,(name,g) in enumerate(h.groupby("model")):
        ax.plot(g["round"],g["roc_auc"],label=name,color=colors[i],marker="o",markersize=3)
    ax.set(xlabel="Round / equivalent central epoch batch",ylabel="Validation ROC-AUC",title="Validation learning trajectory",ylim=(0,1));ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"validation_curve.png",dpi=160);plt.close(fig)
    fig, ax=plt.subplots(figsize=(7,4.5))
    d=pd.DataFrame(dist); labels=[f"Client {x}" for x in d.client]
    ax.bar(labels,d.negative,color=colors[0],label="No readmission")
    ax.bar(labels,d.positive,bottom=d.negative,color=colors[1],label="Readmitted")
    ax.set(ylabel="Training encounters",title="Non-IID simulated client distributions")
    ax.legend();fig.tight_layout();fig.savefig(out/"client_distribution.png",dpi=160);plt.close(fig)


def make_report(r, out):
    import html
    rows="".join(f"<tr><td>{html.escape(k)}</td>" + "".join(f"<td>{m[n]:.3f}</td>" for n in ("accuracy","precision","recall","f1","roc_auc","average_precision"))+"</tr>" for k,m in r["test_metrics"].items())
    imgs="".join(f'<figure><img src="{name}.png" alt="{name.replace("_"," ")}"><figcaption>{title}</figcaption></figure>' for name,title in [
       ("test_metrics","Held-out evaluation"),("confusion_matrices","Errors by class"),
       ("validation_curve","Training progress measured on validation data"),("client_distribution","Simulated client heterogeneity")])
    (out/"index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Federated Healthcare AI | Experiment dashboard</title>
<style>*{{box-sizing:border-box}}body{{font:16px system-ui;color:#182d40;background:#eef3f7;margin:0}}main{{max-width:1100px;margin:auto;padding:32px 20px}}header{{background:#12384d;color:white;padding:30px;border-radius:16px}}h1{{margin:0}}.badge{{color:#a4e6dd;font-weight:700;letter-spacing:.08em}}section,figure{{background:white;border-radius:12px;padding:16px;margin:16px 0;box-shadow:0 2px 12px #16384a10}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}}figure{{margin:0}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:right;padding:10px;border-bottom:1px solid #dbe5ef}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow-x:auto}}small{{color:#49677a}}a{{color:#166b85}}</style>
<main><header><div class="badge">RESEARCH PROTOTYPE • SIMULATED FEDERATION</div><h1>Federated Healthcare AI</h1><p>Hospital readmission prediction: centralized vs. federated logistic regression</p><p>{html.escape(r['dataset'])} | {r['splits']['test']['encounters']:,} held-out test encounters</p></header>
<section><h2>Test results</h2><div class="scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Avg precision</th></tr></thead><tbody>{rows}</tbody></table></div><small>Threshold 0.5. Both models use identical patient-disjoint splits; preprocessing fit on training data only.</small></section>
<div class="grid">{imgs}</div><section><h2>Limitations and audit</h2><p>Educational simulation; not a clinical decision tool. Shared train-only preprocessing is fitted centrally, not privacy-preserving. FedAvg alone does not guarantee privacy. No secure aggregation or differential privacy. Clients are synthetic partitions, not actual named hospitals.</p><p><a href="metrics.json">Metrics and settings</a> · <a href="subgroups.csv">Subgroup audit CSV</a> · <a href="validation_history.csv">Validation history</a></p></section></main></html>""",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/diabetic_data.csv")
    p.add_argument("--out", default="reports")
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--local-epochs",type=int,default=5)
    p.add_argument("--alpha",type=float,default=.5)
    p.add_argument("--lr",type=float,default=.05)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--dataset-label",default="UCI Diabetes 130-US Hospitals")
    a=p.parse_args()
    experiment(a.data,a.out,a.rounds,a.local_epochs,a.alpha,a.lr,a.seed,a.dataset_label)
