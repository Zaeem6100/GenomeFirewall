import os
import sys
import json

import pandas as pd
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier

# Import existing modules
from . import bakta
from . import LLM


class GenomeAgent:
    def __init__(self, data_dir="./data", db_dir="./bakta_db/db-light"):
        self.src_dir = Path(__file__).parent.absolute()
        self.base_dir = self.src_dir.parent.absolute()
        self.data_dir = Path(data_dir).absolute()
        self.db_dir = Path(db_dir).absolute()
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Paths for ML model - corrected for new structure
        self.training_data_path = self.base_dir / "genome_firewall_data_ecoli" / "amr_gene_feature_matrix.csv"
        self.model_path = self.base_dir / "pretrained" / "rf_model.joblib"
        self.feature_cols_path = self.base_dir / "pretrained" / "feature_cols.joblib"
        self.rf_model = None
        self.feature_cols = None

    def run(self, input_sequence, input_name="562_97311"):
        print(f"--- Starting Agentic Process for {input_name} ---")

        # 1. Input handling
        fasta_path = self._prepare_input(input_sequence, input_name)
        output_prefix = input_name

        # 2. Bakta Annotation
        print("\n[Step 1/4] Running Bakta Annotation...")
        bakta.run_bakta(fasta_path.name, output_prefix)
        bakta_features = self._load_bakta_features(output_prefix)

        # 3. Feature Selection using LLM
        print("\n[Step 2/4] Selecting AMR features using LLM...")
        feature_selection_result = LLM.select_amr_features(bakta_features)
        selected_genes = feature_selection_result.parsed if feature_selection_result.ok else []
        print(f"Selected {len(selected_genes)} features: {selected_genes}")

        # 4. ML Prediction (RandomForest) using LLM-selected features
        print("\n[Step 3/4] Running ML Prediction (RandomForest)...")
        ml_predictions = self._run_ml_prediction(selected_genes)

        # 5. LLM Synthesis
        print("\n[Step 4/4] Final LLM Synthesis...")
        final_report = self._call_llm(bakta_features, ml_predictions, selected_genes)

        return final_report

    def _prepare_input(self, input_data, name):
        """Converts text or ensures file is in the right place."""
        target_path = self.data_dir / f"{name}.fasta"
        # Check if input_data is a file path and exists
        if isinstance(input_data, str) and len(input_data) < 1000 and os.path.exists(input_data):
            # If it's a file path, copy or symlink it to data_dir
            import shutil
            shutil.copy(input_data, target_path)
        else:
            # If it's a raw sequence string
            with open(target_path, "w") as f:
                if not input_data.startswith(">"):
                    f.write(f">{name}\n")
                f.write(input_data)

        # AMRFinderPlus in AMRFINDER.py specifically looks for .fna files
        fna_path = self.data_dir / f"{name.replace('.', '_')}.fna"
        import shutil
        shutil.copy(target_path, fna_path)

        return target_path

    def _load_bakta_features(self, prefix):
        json_path = self.data_dir / f"{prefix}_results" / f"{prefix}.json"
        if not json_path.exists():
            print(f"Warning: Bakta JSON not found at {json_path}")
            return []
        with open(json_path, 'r') as f:
            data = json.load(f)
        return bakta._extract_features(data)

    def _load_rf_model(self):
        """Loads the pre-trained ensemble model and feature columns."""
        if not self.model_path.exists() or not self.feature_cols_path.exists():
            print("Warning: Pre-trained model or feature columns not found. Attempting to train...")
            self._train_rf_model()
            return

        print("Loading pre-trained ensemble model...")
        try:
            self.rf_model = joblib.load(self.model_path)
            self.feature_cols = joblib.load(self.feature_cols_path)
            print("Model loaded successfully.")
        except Exception as e:
            # Catch the StringDtype.__init__() error or any other load issues
            print(f"Error loading model: {e}. Falling back to training.")
            self._train_rf_model()

    def _train_rf_model(self):
        """Trains an ensemble model if not already trained."""
        if not self.training_data_path.exists():
            print("Error: Training data not found for ML model.")
            return None

        print("Training ensemble model (RF, DT, Bagging, ExtraTrees) on the fly...")
        df = pd.read_csv(self.training_data_path)
        # Simplified cleaning similar to lazy_predict_amr.py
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

        # Use object type for feature columns to avoid StringDtype issues
        self.feature_cols = X.columns.astype(object)

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        dt = DecisionTreeClassifier(random_state=42)
        bc = BaggingClassifier(random_state=42)
        et = ExtraTreesClassifier(n_estimators=100, random_state=42)

        self.rf_model = VotingClassifier(
            estimators=[('rf', rf), ('dt', dt), ('bc', bc), ('et', et)],
            voting='soft'
        )
        self.rf_model.fit(X, y)
        print("Model trained.")

    def _run_ml_prediction(self, selected_genes):
        if self.rf_model is None:
            self._load_rf_model()

        if self.rf_model is None:
            return "ML Prediction unavailable"

        # 1. Standardize selected genes to lowercase
        detected_bakta_genes = [g.lower() for g in selected_genes]

        # 2. Align with training columns
        antibiotics = ['ampicillin', 'cefotaxime', 'ceftazidime', 'ciprofloxacin', 'gentamicin']
        predictions = {}

        for abx in antibiotics:
            # Create a feature row for this antibiotic
            row = pd.DataFrame(0, index=[0], columns=self.feature_cols)

            # Set AMR gene flags if detected in Bakta
            for gene in detected_bakta_genes:
                # We need to find if this gene (or its symbol) is in our feature columns
                # The training matrix used AMRFinder gene symbols as column names
                if gene in row.columns:
                    row.loc[0, gene] = 1
                else:
                    # Check for partial matches or common prefixes if needed
                    # e.g. 'blaTEM-1' in Bakta vs 'blaTEM' in matrix
                    # For now, exact match
                    pass

            # Set Antibiotic flag (get_dummies style)
            abx_col = f"Antibiotic_{abx.lower()}"
            matched_col = next((c for c in row.columns if c.lower() == abx_col), None)
            if matched_col:
                row.loc[0, matched_col] = 1

            # Predict
            pred = self.rf_model.predict(row)[0]
            prob = self.rf_model.predict_proba(row)[0]
            confidence = max(prob)
            predictions[abx] = {"verdict": str(pred), "confidence": float(confidence)}

        return predictions

    def _call_llm(self, bakta_features, ml_predictions, selected_genes=[]):
        # Prepare context for LLM
        context = {
            "bakta_feature_count": len(bakta_features),
            "llm_selected_genes": selected_genes,
            "ml_predictions": ml_predictions
        }

        # We can use LLM.analyze_bakta_json or a more custom one
        # Let's create a custom payload
        payload = json.dumps(context, indent=2)

        print("Sending context to LLM...")
        # Re-using the antibiotic efficacy prompt logic from LLM.py
        from .LLM import run_llm, SYSTEM_PROMPT_ANTIBIOTIC_PREDICTION, parse_antibiotic_prediction

        result = run_llm(
            system_prompt=SYSTEM_PROMPT_ANTIBIOTIC_PREDICTION,
            user_payload=f"Genome Context (Bakta + ML):\n{payload}",
            output_parser=parse_antibiotic_prediction
        )

        if result.ok:
            return result.parsed
        else:
            return f"LLM Error: {result.error}"


if __name__ == "__main__":
    agent = GenomeAgent()
    # Test with a dummy sequence if no arguments provided
    if len(sys.argv) > 1:
        input_data = sys.argv[1]
        name = sys.argv[2] if len(sys.argv) > 2 else "query_genome"
    else:
        # Just a short sequence for testing if Bakta/AMRFinder can handle it (might fail if too short)
        input_data = ">test_seq\nATGCATGCATGCATGCATGCATGCATGCATGCATGCATGC"
        name = "test_genome"

    report = agent.run(input_data, name)
    print("\n=== FINAL AGENT REPORT ===")
    print(report)
