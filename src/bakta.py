import subprocess
import json
import os
from pathlib import Path

# Use absolute paths because Docker requires them for volume mounting
base_dir = Path(__file__).parent.parent.absolute()
db_dir = base_dir / "bakta_db" / "db-light"
data_dir = base_dir / "data"

# If running inside Docker, we need to use the HOST paths for volume mounting
# because the Docker daemon (reachable via socket) is on the host.
HOST_PROJECT_PATH = os.environ.get("HOST_PROJECT_PATH")

def run_bakta(fasta_filename: str, output_prefix: str):
    """Triggers the Bakta Docker container via subprocess."""
    # Check if output already exists (demo mode)
    json_path = data_dir / f"{output_prefix}_results" / f"{output_prefix}.json"
    if json_path.exists():
        print(f"Using existing Bakta annotation from {json_path}")
        return

    print(f"Annotating {fasta_filename}...")

    # Map container paths to host paths if HOST_PROJECT_PATH is provided
    if HOST_PROJECT_PATH:
        host_db_dir = Path(HOST_PROJECT_PATH) / "bakta_db" / "db-light"
        host_data_dir = Path(HOST_PROJECT_PATH) / "data"
    else:
        host_db_dir = db_dir
        host_data_dir = data_dir

    cmd = [
        "docker", "run", "--rm",
        "-v", f"{host_db_dir}:/db",
        "-v", f"{host_data_dir}:/data",
        "oschwengers/bakta",
        "--db", "/db",
        "--prefix", output_prefix,
        "--output", f"/data/{output_prefix}_results",
        "--force",
        f"/data/{fasta_filename}"
    ]

    try:
        subprocess.run(cmd, check=True)
        print("Annotation complete!")
    except subprocess.CalledProcessError as e:
        print(f"Error running Bakta: {e}")


def _extract_features(data: dict) -> list:
    """
    Bakta's JSON schema stores the annotated feature list at the top
    level under 'features'. Some older/alternate exports nest features
    under each entry in 'sequences' instead. Check both so this works
    either way.
    """
    if 'features' in data and data['features']:
        return data['features']

    features = []
    for seq in data.get('sequences', []):
        features.extend(seq.get('features', []))
    return features


def predict_antibiotic_efficacy(output_prefix: str):
    """Parses Bakta JSON to predict resistance for specific antibiotics."""
    json_path = data_dir / f"{output_prefix}_results" / f"{output_prefix}.json"

    if not json_path.exists():
        print(f"Error: JSON output not found at {json_path}")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    # 1. Map antibiotics to their resistance gene keywords
    resistance_markers = {
        "Ampicillin": ["blatem", "blashv", "ampc"],
        "Cefotaxime": ["blactx", "blaoxym", "ndm", "kpc"],
        "Ceftazidime": ["blactx", "blaveb", "blaper", "ndm", "kpc"],
        "Ciprofloxacin": ["qnr", "aac(6')-ib-cr"],  # Bakta can only find these plasmid genes
        "Gentamicin": ["aac(3)", "aada", "aph"]
    }

    # 2. Initialize results with honest baselines based on tool limitations
    results = {}
    for abx in resistance_markers:
        if abx == "Ciprofloxacin":
            # Downgrade confidence because Bakta cannot see gyrA mutations
            results[abx] = "Likely to work (WARNING: Tool cannot detect mutation-based resistance)"
        else:
            results[abx] = "Will work (No resistance genes detected)"

    found_genes = {abx: [] for abx in resistance_markers}

    # 3. Pull the feature list from wherever it actually lives in the JSON
    features = _extract_features(data)
    total_features = len(features)

    # 4. Scan through all annotated features in the genome
    for feature in features:
        # Extract gene name and product description, converting to lowercase
        # Use `or ''` because Bakta sometimes stores these as null rather
        # than an empty string, which would otherwise crash .lower()
        gene_name = (feature.get('gene') or '').lower()
        product = (feature.get('product') or '').lower()

        # Check against our resistance markers
        for abx, markers in resistance_markers.items():
            for marker in markers:
                # If the marker is found in the gene name or product description
                if marker in gene_name or marker in product:
                    results[abx] = "Will NOT work (Resistant)"
                    # Save the actual gene name found for the report
                    actual_name = feature.get('gene') or feature.get('product')
                    found_genes[abx].append(actual_name)

    # 5. Handle the "no features found" scenario
    if total_features == 0:
        print("\n--- Antibiotic Efficacy Prediction ---")
        for abx in resistance_markers:
            print(f"{abx}: No data (No genetic features found in JSON)")
        return

    # 6. Print the final clinical prediction report
    genome_id = data.get('genome', {}).get('id')
    if genome_id and genome_id.lower() != 'unknown':
        print(f"\nGenome ID: {genome_id}")
    
    print(f"Total features scanned: {total_features}")
    print("\n--- Antibiotic Efficacy Prediction ---")

    for abx in resistance_markers:
        print(f"[{abx}]: {results[abx]}")
        if found_genes[abx]:
            # Remove duplicates using set()
            unique_genes = list(set(found_genes[abx]))
            print(f"    -> Detected markers: {', '.join(unique_genes)}")


def predict_antibiotic_efficacy_llm(output_prefix: str):
    """Parses Bakta JSON and calls LLM for prediction."""
    json_path = data_dir / f"{output_prefix}_results" / f"{output_prefix}.json"

    if not json_path.exists():
        print(f"Error: JSON output not found at {json_path}")
        return

    with open(json_path, 'r') as f:
        bakta_json_text = f.read()

    from LLM import analyze_bakta_json
    
    print(f"Calling LLM for prediction on {output_prefix}...")
    result = analyze_bakta_json(bakta_json_text)
    
    if result.ok and result.parsed:
        print("\n--- LLM Antibiotic Efficacy Prediction ---")
        if result.parsed.genome_id and result.parsed.genome_id.lower() != 'unknown':
            print(f"Genome ID: {result.parsed.genome_id}")
        for pred in result.parsed.predictions:
            print(f"[{pred.antibiotic}]: {pred.verdict} (Confidence: {pred.confidence}%)")
            print(f"    Evidence: {pred.evidence_tier}")
            if pred.detected_markers:
                print(f"    Markers: {', '.join(pred.detected_markers)}")
            if pred.ml_classifier_info:
                print(f"    ML Class: {pred.ml_classifier_info.predicted_class}, Threshold: {pred.ml_classifier_info.threshold}")
            print(f"    Reasoning: {pred.reasoning}")
        print(f"\nSummary: {result.parsed.overall_summary}")
    else:
        print(f"LLM Prediction failed: {result.error}")


if __name__ == "__main__":
    # Example execution (optional)
    # run_bakta("BVBRC_genome_sequence.fasta", "BVBRC_genome_sequence")
    # predict_antibiotic_efficacy("BVBRC_genome_sequence")
    predict_antibiotic_efficacy_llm("BVBRC_genome_sequence")
