import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
import joblib
import os
from pathlib import Path

# Path to the dataset
BASE_DIR = Path(__file__).parent.parent.absolute()
data_path = BASE_DIR / "genome_firewall_data_ecoli" / "summaries" / "amr_gene_feature_matrix.csv"
model_output_path = BASE_DIR / "pretrained" / "rf_model.joblib"
features_output_path = BASE_DIR / "pretrained" / "feature_cols.joblib"

# Ensure pretrained directory exists
os.makedirs(BASE_DIR / "pretrained", exist_ok=True)

if not os.path.exists(data_path):
    print(f"Error: File not found at {data_path}")
    exit(1)

# Load the dataset
print(f"Loading data from {data_path}...")
df = pd.read_csv(data_path)

# Cleaning logic consistent with agent_orchestrator.py
cols_to_drop = ['genome_id', 'Genome Name', 'gene_id', 'gene_symbol', 'scope', 'drug_class', 'drug_subclass']
df_cleaned = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Drop columns that are not numeric or to be encoded
non_numeric_cols = df_cleaned.select_dtypes(exclude=['number', 'bool']).columns.tolist()
to_encode = ['Antibiotic', 'is_cluster_representative']
to_drop = [c for c in non_numeric_cols if c not in to_encode and c != 'Resistant Phenotype']
df_cleaned = df_cleaned.drop(columns=to_drop)

y = df_cleaned['Resistant Phenotype']
X = df_cleaned.drop(columns=['Resistant Phenotype'])

# Encode categorical
X = pd.get_dummies(X, columns=[c for c in to_encode if c in X.columns], drop_first=True)

# Ensure feature names are plain strings, not pandas string objects that might cause issues in older versions
# although here we are likely in a newer version.
feature_cols = X.columns.astype(object)
print(f"Training ensemble model (RF, DT, Bagging, ExtraTrees) with {len(feature_cols)} features...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
dt = DecisionTreeClassifier(random_state=42)
bc = BaggingClassifier(random_state=42)
et = ExtraTreesClassifier(n_estimators=100, random_state=42)

ensemble_model = VotingClassifier(
    estimators=[('rf', rf), ('dt', dt), ('bc', bc), ('et', et)],
    voting='soft'
)
ensemble_model.fit(X, y)

# Save the model and the feature columns
print(f"Saving model to {model_output_path}...")
joblib.dump(ensemble_model, model_output_path)
print(f"Saving feature columns to {features_output_path}...")
joblib.dump(feature_cols, features_output_path)

print("Extraction complete.")
