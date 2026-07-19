import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("./data/GenomeSeqReduced/BVBRC_genome_amr.csv")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())


print("\nUnique genomes:")
print(df["Genome ID"].nunique())

print("\nUnique organisms:")
print(df["Genome Name"].nunique())

print("\nUnique antibiotics:")
print(df["Antibiotic"].nunique())

print("\nAntibiotics:")
print(df["Antibiotic"].value_counts())

print("\nResistance phenotype counts:")
print(df["Resistant Phenotype"].value_counts())


resistance_percentage = (
    df["Resistant Phenotype"]
    .value_counts(normalize=True)
    * 100
)

print("\nResistance percentage:")
print(resistance_percentage)


antibiotic_resistance = (
    df.groupby(["Antibiotic", "Resistant Phenotype"])
    .size()
    .unstack(fill_value=0)
)

print("\nResistance per antibiotic:")
print(antibiotic_resistance)


if "resistant" in antibiotic_resistance.columns:
    antibiotic_resistance["Resistance %"] = (
        antibiotic_resistance["resistant"]
        /
        antibiotic_resistance.sum(axis=1)
        * 100
    )

print("\nAntibiotic resistance percentage:")
print(
    antibiotic_resistance.sort_values(
        "Resistance %",
        ascending=False
    )
)


print("\nAntibiotic resistance percentage:")
print(
    antibiotic_resistance.sort_values(
        "Resistance %",
        ascending=False
    )
)

print("\nTop organisms:")
print(
    df["Genome Name"]
    .value_counts()
    .head(20)
)

resistant_orgs = (
    df[df["Resistant Phenotype"] == "Resistant"]
    ["Genome Name"]
    .value_counts()
)

print("\nMost resistant organisms:")
print(resistant_orgs.head(20))


print("\nMeasurement units:")
print(df["Measurement Unit"].value_counts())


print("\nMeasurement value statistics:")
print(
    df["Measurement Value"]
    .describe()
)


df["Measurement Value"] = pd.to_numeric(
    df["Measurement Value"],
    errors="coerce"
)


plt.figure(figsize=(8,5))
df["Measurement Value"].dropna().hist(bins=50)

plt.xlabel("Measurement Value")
plt.ylabel("Frequency")
plt.title("MIC / Measurement Distribution")

plt.show()


print("\nLaboratory methods:")
print(
    df["Laboratory Typing Method"]
    .value_counts()
)


print("\nTesting standards:")
print(
    df["Testing Standard"]
    .value_counts()
)


antibiotic_resistance.to_csv(
    "./data/log/antibiotic_resistance_summary.csv"
)

print("\nAnalysis complete.")