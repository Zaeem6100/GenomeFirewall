import pandas as pd

data_frame = pd.read_csv("./data/csv/BVBRC_genome_amr.csv")

selected_antibiotics = [
    "ciprofloxacin",
    "gentamicin",
    "ampicillin",
    "cefotaxime",
    "ceftazidime"
]

filtered_data = data_frame[
    data_frame["Antibiotic"].isin(selected_antibiotics)
]

filtered_data.to_csv(
    "./data/csv/filtered_BVBRC_genome_amr.csv",
    index=False
)

print(filtered_data["Antibiotic"].value_counts())