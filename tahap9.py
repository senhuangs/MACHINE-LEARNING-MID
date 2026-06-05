import pandas as pd
import sklearn
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 0. CONFIG MLFLOW
# ==========================================
RANDOM_STATE = 42

# Gunakan local MLflow UI sesuai dengan direktori Anda sebelumnya
mlflow.set_experiment("Preprocessed_Balanced")

import pandas as pd
import urllib.request
import os

# ==========================================
# 1. LOAD DATA
# ==========================================
url = "https://data.mendeley.com/public-files/datasets/7m58kxs742/files/4d57de6a-a140-4607-bf38-146899f1a723/file_downloaded"
file_name = "Preprocessed_Balanced_dataset.csv"

# Otomatis unduh dataset jika belum ada di folder lokal
if not os.path.exists(file_name):
    print("Mendownload dataset dari Mendeley...")
    urllib.request.urlretrieve(url, file_name)
    print("✅ Download selesai!")

# Baca file csv
df = pd.read_csv(file_name)

# ⚠️ PENTING: Sesuaikan nama kolom target ini dengan nama kolom di dataset Mendeley.
# Biasanya bernama 'Target' atau 'Status'

X = df.drop(['Label', 'Attack_Category', 'Attack_sub_category'], axis=1)
y = df['Label']

# Membagi data untuk evaluasi metrik akhir
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

# ... (lanjutkan ke bagian preprocessor seperti sebelumnya) ...


# ==========================================
# 2. PARAMETER TERBAIK (STATIS)
# ==========================================
# ⚠️ PENTING: Ganti nilai ini dengan output asli dari Notebook Tahap 7 Anda
best_params = {
    'feature_selection__max_features': 5,
    'model__n_estimators': 150,
    'model__max_depth': 10
}

# ==========================================
# 3. TRAINING & LOGGING MLFLOW
# ==========================================
if __name__ == "__main__":
    print("🚀 Memulai proses MLflow Tracking (Latih Ulang Statis)...")
    
    # Semua proses dilatih dan dicatat di dalam blok mlflow.start_run()
    with mlflow.start_run(run_name="Final_Retrain_Classification"):
        
        # 1. Log Parameter
        mlflow.log_params(best_params)
        print("Mencatat parameter terbaik ke MLflow...")
        
        # 2. Bangun Pipeline secara Statis
        pipeline_final = Pipeline([
            ('preprocessor', preprocessor),
            ('feature_selection', SelectFromModel(
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                max_features=best_params['feature_selection__max_features']
            )),
            ('model', RandomForestClassifier(
                n_estimators=best_params['model__n_estimators'],
                max_depth=best_params['model__max_depth'],
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
        
        # 3. Latih Ulang (Retrain) Pipeline
        print("Melatih ulang model menggunakan data training...")
        pipeline_final.fit(X_train, y_train)
        
        # 4. Prediksi & Hitung Metrik
        y_pred = pipeline_final.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score_macro": f1_score(y_test, y_pred, average='macro')
        }
        
        # 5. Log Metrik (Akurasi / F1-Score)
        mlflow.log_metrics(metrics)
        print("\n=== METRIK FINAL ===")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
            
        # 6. Log Artifact Model
        mlflow.sklearn.log_model(
            sk_model=pipeline_final,
            artifact_path="model_output",
            serialization_format="cloudpickle"
        )
        
        print("\n✅ Proses selesai! Parameter, metrik (Accuracy & F1), dan artifact model berhasil disimpan ke environment MLflow.")