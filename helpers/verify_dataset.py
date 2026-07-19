import os
import shutil
import pandas as pd

base_dir = "./data/GenomeSeqAAA"

files = os.listdir(base_dir)

print(f"Found {len(files)} files in the directory.")

data_frame = pd.read_csv(
    "./data/csv/BVBRC_genome_amr_full.csv",
    low_memory=False,
    dtype={"Genome ID": str}
)

data_frame["Genome ID"] = data_frame["Genome ID"].str.strip()
data_frame["Antibiotic"] = data_frame["Antibiotic"].astype(str).str.lower().str.strip()

if "Resistant Phenotype" not in data_frame.columns:
    raise KeyError(
        f"'Resistant Phenotype' column not found. "
        f"Available columns: {list(data_frame.columns)}"
    )

data_frame["Resistant Phenotype"] = (
    data_frame["Resistant Phenotype"].astype(str).str.lower().str.strip()
)

genome_ids = set(data_frame["Genome ID"])

# Antibiotics of interest
antibiotics = [
    "ciprofloxacin",
    "ceftazidime",
    "cefotaxime"
]

# Phenotypes of interest (lowercase, to match normalized column above)
resistant = [
    "susceptible",
    "resistant"
]

# --- Debug: sanity-check ID formats before running the full loop ---
sample_ids = list(genome_ids)[:5]
sample_fna_files = [f for f in files if f.endswith(".fna")][:5]
sample_fixed = [f.replace(".fna", "").replace("_", ".") for f in sample_fna_files]

print("Sample Genome IDs from CSV:      ", sample_ids)
print("Sample .fna filenames found:     ", sample_fna_files)
print("Sample fixed filenames (lookup): ", sample_fixed)
print()

# Output directory
selected_dir = os.path.join("./data/SelectedGenomeSeq")
os.makedirs(selected_dir, exist_ok=True)

# Collect matched rows in a list, concat once at the end (faster than
# repeated pd.concat in a loop, and avoids the empty-DataFrame concat
# warning in newer pandas versions)
matched_rows_list = []

counter = 0

limit_cipr = 200
limit_ceftaz = 200
limit_cefotax = 200

counter_r_cipr = 0
counter_r_ceftaz = 0
counter_r_cefotax = 0

counter_s_cipr = 0
counter_s_ceftaz = 0
counter_s_cefotax = 0

for file in files:
    if file.endswith(".fna"):

        # Convert filename to Genome ID format
        fixed_filename = (
            file
            .replace(".fna", "")
            .replace("_", ".")
        )

        if fixed_filename not in genome_ids:
            counter += 1
            continue

        # Get all rows for this genome
        matched_row = data_frame[
            data_frame["Genome ID"] == fixed_filename
        ]

        selected_rows = matched_row[
            matched_row["Antibiotic"].isin(antibiotics)
            & matched_row["Resistant Phenotype"].isin(resistant)
        ]

        if not selected_rows.empty:

            if "susceptible" in selected_rows["Resistant Phenotype"].values:
                if counter_s_cipr >= limit_cipr:
                    continue
                counter_s_cipr += 1

            if "susceptible" in selected_rows["Resistant Phenotype"].values:
                if counter_s_ceftaz >= limit_ceftaz:
                    continue
                counter_s_ceftaz += 1

            if "susceptible" in selected_rows["Resistant Phenotype"].values:
                if counter_s_cefotax >= limit_cefotax:
                    continue
                counter_s_cefotax += 1

            if "resistant" in selected_rows["Resistant Phenotype"].values:
                if counter_r_cipr >= limit_cipr:
                    continue
                counter_r_cipr += 1

            if "resistant" in selected_rows["Resistant Phenotype"].values:
                if counter_r_ceftaz >= limit_ceftaz:
                    continue
                counter_r_ceftaz += 1

            if "resistant" in selected_rows["Resistant Phenotype"].values:
                if counter_r_cefotax >= limit_cefotax:
                    continue
                counter_r_cefotax += 1

            matched_rows_list.append(selected_rows)

            shutil.copy2(
                os.path.join(base_dir, file),
                os.path.join(selected_dir, file)
            )

            print(
                f"Selected: {file} | "
                f"{selected_rows['Antibiotic'].tolist()} | "
                f"{selected_rows['Resistant Phenotype'].tolist()}"
            )

if matched_rows_list:
    matched_records = pd.concat(matched_rows_list, ignore_index=True)
else:
    matched_records = pd.DataFrame(columns=data_frame.columns)

print("\n================================")
print(f"Total files without entries: {counter}")
print(f"Total selected genomes: {matched_records['Genome ID'].nunique()}")
print("================================")

print("\nMatched records:")
print(matched_records)

if "Evidence" in matched_records.columns:
    print("\nEvidence:")
    print(matched_records["Evidence"])

matched_records.to_csv(
    "./data/csv/matched_genome_records.csv",
    index=False
)

print("\nSaved metadata to ./data/csv/matched_genome_records.csv")