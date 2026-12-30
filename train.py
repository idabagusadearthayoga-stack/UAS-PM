import json, joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)

cfg = json.load(open("config.json"))
df = pd.read_csv("data/diabetes.csv")          # data MENTAH, agar tidak bocor
X, y = df.drop(columns="Outcome"), df["Outcome"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg["test_size"],
                                      random_state=cfg["seed"], stratify=y)

def buat_pipeline():
    imputasi = ColumnTransformer(
        [("median", SimpleImputer(missing_values=0, strategy="median"), cfg["kolom_nol_hilang"])],
        remainder="passthrough")
    return Pipeline([("imputasi", imputasi), ("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=1000, random_state=cfg["seed"]))])

cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
grid = GridSearchCV(buat_pipeline(), cfg["grid"], cv=cv, scoring=cfg["scoring"]).fit(Xtr, ytr)
baseline = buat_pipeline().fit(Xtr, ytr)
model = grid.best_estimator_

def evaluasi(m, A, b):
    prob = m.predict_proba(A)[:, 1]; p = (prob >= cfg["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(b, p).ravel()
    return dict(recall=recall_score(b, p), precision=precision_score(b, p), f1=f1_score(b, p),
                accuracy=accuracy_score(b, p), roc_auc=roc_auc_score(b, prob),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

hasil = dict(parameter_terbaik=grid.best_params_, recall_cv=grid.best_score_,
             n_train=len(Xtr), n_test=len(Xte),
             baseline_test=evaluasi(baseline, Xte, yte),
             final_train=evaluasi(model, Xtr, ytr), final_test=evaluasi(model, Xte, yte))

t = Xte.copy(); t["Aktual"] = yte
t["Prob"] = model.predict_proba(Xte)[:, 1]; t["Prediksi"] = (t.Prob >= cfg["threshold"]).astype(int)
# satu contoh TP, FN, FP (baris pertama tiap jenis, tidak dipilih-pilih)
contoh = pd.concat([t[(t.Aktual == a) & (t.Prediksi == p)].head(1).assign(Jenis=j)
                    for j, a, p in [("TP", 1, 1), ("FN", 1, 0), ("FP", 0, 1)]])
contoh.to_csv("hasil/contoh_prediksi.csv", index_label="Index")
koef = pd.Series(model["model"].coef_[0],
    index=cfg["kolom_nol_hilang"] + [c for c in X if c not in cfg["kolom_nol_hilang"]]).sort_values()
hasil["koefisien"] = koef.to_dict()
json.dump(hasil, open("hasil/metrik.json", "w"), indent=2)

ConfusionMatrixDisplay.from_predictions(yte, t.Prediksi, display_labels=["Negatif", "Positif"],
                                        cmap="Blues", colorbar=False)
plt.title("Confusion Matrix (data uji)"); plt.tight_layout(); plt.savefig("hasil/confusion_matrix.png", dpi=180); plt.close()
koef.plot.barh(); plt.title("Koefisien Logistic Regression"); plt.tight_layout()
plt.savefig("hasil/koefisien.png", dpi=180)
joblib.dump(model, "model/pipeline_diabetes.joblib")
print(json.dumps(hasil, indent=2)); print(contoh.to_string())
