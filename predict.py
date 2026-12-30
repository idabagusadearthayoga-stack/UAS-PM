import sys, joblib, pandas as pd
model = joblib.load("model/pipeline_diabetes.joblib")
data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/contoh_data_baru.csv")
data = data[list(model.feature_names_in_)].fillna(0)   # kosong/0 -> diimputasi median train
data["Probabilitas"] = model.predict_proba(data)[:, 1].round(3)
data["Prediksi"] = (data.Probabilitas >= 0.5).map({True: "Berisiko", False: "Tidak berisiko"})
print(data.to_string(index=False))
