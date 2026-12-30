# UAS Pembelajaran Mesin: Prediksi Risiko Diabetes
Ida Bagus Ade Artha Yoga (2413231022). Logistic Regression.

## Cara menjalankan (Python 3.12)
    pip install -r requirements.txt
    python train.py          # training, evaluasi, simpan model
    python predict.py        # prediksi data/contoh_data_baru.csv
  
## Isi
- config.json: seed 42, split, grid parameter
- data/: diabetes.csv (dipakai training), diabetes_preprocessed.csv (arsip UTS)
- model/pipeline_diabetes.joblib: preprocessing + model
- hasil/: metrik, contoh prediksi, grafik
- Presentasi_UAS_PM.pptx

## Data
https://www.kaggle.com/code/mrinmoykarmoker/diabetes-datasetdecision-tree-classifier

## Catatan
Muat file joblib hanya dari sumber tepercaya, dengan versi scikit-learn yang sama.
Penggunaan AI: kode, laporan, dan slide disusun dengan bantuan Claude (Anthropic).
