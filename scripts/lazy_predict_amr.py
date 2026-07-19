import pandas as pd
from lazypredict.Supervised import LazyClassifier
from sklearn.model_selection import train_test_split
import os

# Path to the dataset
data_path = "/Users/zaeemasghar/Documents/AppRocket/hackthon/genome_firewall_data_ecoli/summaries/amr_gene_feature_matrix.csv"

if not os.path.exists(data_path):
    print(f"Error: File not found at {data_path}")
    exit(1)

# Load the dataset
print(f"Loading data from {data_path}...")
df = pd.read_csv(data_path)

# 1. Drop the columns gene_id (treating genome_id as gene_id based on instruction)
# Also dropping other non-feature columns that are metadata
# The user wants to KEEP 'Antibiotic' as it is a core feature.
cols_to_drop = ['genome_id', 'Genome Name']
# Checking if 'gene_id' exists as well, just in case
if 'gene_id' in df.columns:
    cols_to_drop.append('gene_id')

df_cleaned = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# 2. make sure that my y is the Resistant Phenotype and others are x
y = df_cleaned['Resistant Phenotype']
X = df_cleaned.drop(columns=['Resistant Phenotype'])

# 3. further you have to make in count for the gnome clusters
# genome_cluster_id, genome_cluster_size, is_cluster_representative, representative_genome_id
# These are already in X if they were not dropped. 

# Convert categorical to numeric for LazyClassifier.
# We need to encode 'Antibiotic' and 'is_cluster_representative'.
categorical_cols = ['Antibiotic', 'is_cluster_representative']
X = pd.get_dummies(X, columns=[c for c in categorical_cols if c in X.columns], drop_first=True)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize LazyClassifier
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)

# Fit and predict
print("Starting LazyClassifier evaluation...")
models, predictions = clf.fit(X_train, X_test, y_train, y_test)

# Display results
print("\nClassification Model Results:")
print(models)

# Optionally save results to CSV
models.to_csv("lazy_predict_results.csv")
print("\nResults saved to 'lazy_predict_results.csv'")
