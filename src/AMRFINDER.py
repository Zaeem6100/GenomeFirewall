"""
Genome Firewall — Module 01: AMRFinderPlus via Docker (+ genome clustering)
==========================================================================

Runs NCBI's AMRFinderPlus (the ncbi/amr Docker image) against every
downloaded E. coli genome FASTA from genome_firewall_dataset.csv, then
parses the per-genome AMRFinderPlus output into feature matrices.

Genome clustering / strain typing (NEW & PARALLELIZED & CHECKPOINTED)
---------------------------------------------------------------------
Near-identical / clonal genomes are grouped into clusters by estimated ANI.
Parallel execution now utilizes all CPU cores for rapid MinHash sketching
and all-vs-all Jaccard distance calculation.

Checkpointing allows you to stop and restart the script without losing progress.
"""

import concurrent.futures as cf
import math
import multiprocessing
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG -- edit these values directly, no command-line flags needed
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent.absolute()
DATA_ECOLI_DIR = BASE_DIR / "genome_firewall_data_ecoli"

DATASET_CSV = DATA_ECOLI_DIR / "filtered_BVBRC_genome_amr.csv"
FASTA_DIR = BASE_DIR / "data"
AMRFINDER_OUT_DIR = DATA_ECOLI_DIR / "amrfinder_out"

FEATURE_MATRIX_CSV = DATA_ECOLI_DIR / "summaries" / "amr_gene_feature_matrix.csv"
FEATURE_MATRIX_CORE_CSV = DATA_ECOLI_DIR / "summaries" / "amr_gene_feature_matrix_core.csv"
FEATURE_MATRIX_PLUS_CSV = DATA_ECOLI_DIR / "summaries" / "amr_gene_feature_matrix_plus.csv"
GENE_REFERENCE_CSV = DATA_ECOLI_DIR / "summaries" / "amr_gene_reference.csv"
CLASS_SUMMARY_CSV = DATA_ECOLI_DIR / "summaries" / "amr_class_summary.csv"
CLASS_SUMMARY_CORE_CSV = DATA_ECOLI_DIR / "summaries" / "amr_class_summary_core.csv"
RUN_LOG_CSV = DATA_ECOLI_DIR / "amrfinder_run_log.csv"

DOCKER_IMAGE = "ncbi/amr"
ORGANISM = "Escherichia"
USE_PLUS = True
MAX_PARALLEL_CONTAINERS = 4
DOCKER_TIMEOUT_SEC = 600

MAX_CORES = 6                  # Max CPU cores for clustering operations
USE_CHECKPOINTS = True         # If True, loads existing cluster tables instead of recalculating
SKIP_EXISTING = True           # Checkpoints Docker runs (skips genomes that already have a .tsv)
PRINT_DATABASE_VERSION = True

SEQUENCE_MODE = "length"       # "none" | "length" | "path" | "full"

# >>> genome clustering / strain typing --------------------------------------
GENOME_CLUSTERING = True         # group near-identical genomes into clusters
GENOME_CLUSTER_ACTION = "annotate"  # "annotate" -> keep ALL genomes, tag each with its cluster (analysis mode)
                                    # "drop"     -> collapse each cluster to one representative (dedup mode)
CLUSTER_BACKEND = "minhash"      # "minhash" (built-in, no deps) | "mash" (needs `mash` on PATH)
                                 #   | "external" (dRep/skDER output; supports "drop" only)
CLUSTER_ANI_THRESHOLD = 0.999    # genomes with estimated ANI >= this go in the same cluster.
                                 #   0.999  -> ANI >= 99.9% (Mash dist <= 0.001): clonal-level types
                                 #   0.9999 -> only near-exact replicates
                                 #   0.95   -> species-level (dRep's default): far too loose here; it
                                 #             would lump genuinely different E. coli strains together.
CLUSTER_KMER_SIZE = 21           # Mash's default k; good for bacterial genomes
CLUSTER_SKETCH_SIZE = 2000       # bottom-K MinHash sketch size (bigger = more accurate, slower)
CLUSTER_REPRESENTATIVE = "longest"  # which genome represents a cluster:
                                    #   "longest"     -> most complete assembly (most bp)
                                    #   "most_labels" -> the one tested against the most antibiotics
                                    #                    (usually better if you'll "drop")
CLUSTER_EXTERNAL_DIR = DATA_ECOLI_DIR / "drep_out" / "dereplicated_genomes"  # only for backend="external"
GENOME_CLUSTER_TABLE_CSV = DATA_ECOLI_DIR / "genome_cluster_table.csv"
GENOME_CLUSTER_SUMMARY_CSV = DATA_ECOLI_DIR / "genome_cluster_summary.csv"


# ---------------------------------------------------------------------------
# Step 0: Docker sanity checks
# ---------------------------------------------------------------------------

def check_docker() -> None:
    if shutil.which("docker") is None:
        raise RuntimeError(
            "Docker CLI not found on PATH. Install Docker Desktop (or the "
            "docker engine) and make sure `docker` is runnable."
        )
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=30)
    except Exception as e:
        raise RuntimeError(
            f"Docker CLI found but the daemon doesn't seem to be running: {e}. "
            f"Start Docker Desktop and try again."
        )

def ensure_image_present() -> None:
    result = subprocess.run(["docker", "image", "inspect", DOCKER_IMAGE], capture_output=True)
    if result.returncode != 0:
        print(f"Docker image '{DOCKER_IMAGE}' not found locally -- pulling now...")
        subprocess.run(["docker", "pull", DOCKER_IMAGE], check=True)
    else:
        print(f"Docker image '{DOCKER_IMAGE}' already present locally.")

def print_database_version() -> None:
    print("\nAMRFinderPlus database version baked into this image:")
    subprocess.run(
        ["docker", "run", "--rm", DOCKER_IMAGE, "amrfinder", "--database_version"],
        check=False,
    )


# ---------------------------------------------------------------------------
# Step 0.5: Load + normalize the dataset CSV
# ---------------------------------------------------------------------------

def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"Genome ID": str})

    if "genome_id" not in df.columns:
        candidates = {c.strip().lower(): c for c in df.columns}
        if "genome id" in candidates:
            df = df.rename(columns={candidates["genome id"]: "genome_id"})
        else:
            raise KeyError(
                f"Could not find a 'genome_id' (or 'Genome ID') column in "
                f"{csv_path}. Columns found: {list(df.columns)}"
            )

    df["genome_id"] = df["genome_id"].astype(str).str.strip()
    return df


# ---------------------------------------------------------------------------
# Step 0.75: sequence helper + feature-matrix augmentation
# ---------------------------------------------------------------------------

def fasta_for(gid: str) -> Path:
    """Resolve a genome_id to its FASTA path (the '.' -> '_' filename convention)."""
    return FASTA_DIR / f"{gid.replace('.', '_')}.fna"


def read_fasta_sequence(fasta_path: Path) -> str:
    """Concatenate all sequence lines (dropping '>' headers) into one string."""
    if not fasta_path.exists():
        return ""
    parts = []
    with open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                continue
            parts.append(line.strip())
    return "".join(parts)


def augment_feature_matrix(gene_all: pd.DataFrame, dataset_df: pd.DataFrame,
                           cluster_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Append label/metadata columns (Genome Name, Antibiotic, Resistant Phenotype),
    the genome cluster columns (if cluster_df is given), and optionally a
    sequence column to the per-genome gene feature matrix.

    Since the BV-BRC labels are one row per (genome, antibiotic), merging turns
    the per-genome matrix into one row per (genome, antibiotic).

    IMPORTANT (drop-mode interaction): this LEFT-merges starting from
    `dataset_df`'s label rows, so in "drop" mode main() must filter `dataset_df`
    down to the kept representatives first, or dropped genomes would reappear
    here as all-zero gene vectors.
    """
    if gene_all.empty:
        return gene_all

    label_cols = [c for c in ["Genome Name", "Antibiotic", "Resistant Phenotype"]
                  if c in dataset_df.columns]
    labels = dataset_df[["genome_id"] + label_cols].copy()
    labels["genome_id"] = labels["genome_id"].astype(str).str.strip()

    gene_all = gene_all.copy()
    gene_all["genome_id"] = gene_all["genome_id"].astype(str).str.strip()

    merged = labels.merge(gene_all, on="genome_id", how="left")
    gene_cols = [c for c in gene_all.columns if c != "genome_id"]
    merged[gene_cols] = merged[gene_cols].fillna(0).astype(int)

    # Cluster columns (strain-typing view), placed right after the labels.
    cluster_cols = []
    if cluster_df is not None and not cluster_df.empty:
        cluster_cols = ["genome_cluster_id", "genome_cluster_size",
                        "is_cluster_representative", "representative_genome_id"]
        csub = cluster_df[["genome_id"] + cluster_cols].copy()
        csub["genome_id"] = csub["genome_id"].astype(str).str.strip()
        merged = merged.merge(csub, on="genome_id", how="left")

    # Optional sequence column, computed once per genome then mapped.
    seq_cols = []
    if SEQUENCE_MODE != "none":
        unique_ids = merged["genome_id"].unique()
        if SEQUENCE_MODE == "path":
            mapping = {gid: str(fasta_for(gid)) for gid in unique_ids}
            merged["fasta_path"] = merged["genome_id"].map(mapping)
            seq_cols = ["fasta_path"]
        elif SEQUENCE_MODE == "length":
            mapping = {gid: len(read_fasta_sequence(fasta_for(gid))) for gid in unique_ids}
            merged["sequence_length_bp"] = merged["genome_id"].map(mapping)
            seq_cols = ["sequence_length_bp"]
        elif SEQUENCE_MODE == "full":
            print("\n" + "!" * 70)
            print("SEQUENCE_MODE='full': embedding whole genomes in every row. This CSV")
            print("can reach 100+ GB and be unopenable. Consider 'length' or 'path'.")
            print("!" * 70 + "\n")
            mapping = {gid: read_fasta_sequence(fasta_for(gid)) for gid in unique_ids}
            merged["sequence"] = merged["genome_id"].map(mapping)
            seq_cols = ["sequence"]
        else:
            raise ValueError(f"Unknown SEQUENCE_MODE: {SEQUENCE_MODE!r}")

    ordered = ["genome_id"] + label_cols + cluster_cols + seq_cols + gene_cols
    return merged[ordered]


# ---------------------------------------------------------------------------
# Step 0.8: Genome clustering (strain typing by ANI)
#
# Full all-vs-all alignment doesn't scale, so the standard substitute is
# Mash-style ANI: sketch each genome's canonical k-mers, estimate ANI from the
# shared fraction, single-linkage cluster anything above CLUSTER_ANI_THRESHOLD.
# The clustering + representative selection + table format below are shared
# across backends; only the step that produces the above-threshold pairs differs
# (built-in MinHash vs. external `mash`), or is skipped (external dereplicator).
# ---------------------------------------------------------------------------

_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _b, _v in zip(b"ACGT", (0, 1, 2, 3)):
    _BASE_LUT[_b] = _v
for _b, _v in zip(b"acgt", (0, 1, 2, 3)):
    _BASE_LUT[_b] = _v
_HASH_MULT = np.uint64(0x9E3779B97F4A7C15)  # odd multiplicative-hash constant (bijective mod 2^64)


def minhash_sketch(seq: str, k: int, sketch_size: int) -> np.ndarray:
    """Bottom-`sketch_size` MinHash of the genome's *canonical* k-mers.

    Canonical = min(forward, reverse-complement) so contig orientation doesn't
    matter. Returns a sorted uint64 array (the sketch)."""
    if len(seq) < k:
        return np.empty(0, dtype=np.uint64)
    codes = _BASE_LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    if codes.size < k:
        return np.empty(0, dtype=np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(codes, k)
    win = win[(win >= 0).all(axis=1)].astype(np.int64)  # drop windows containing N/other non-ACGT
    if win.size == 0:
        return np.empty(0, dtype=np.uint64)
    w_be = 4 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    w_le = 4 ** np.arange(k, dtype=np.int64)
    canon = np.minimum(win @ w_be, (3 - win) @ w_le).astype(np.uint64)  # forward vs rev-comp code
    hashed = canon * _HASH_MULT
    return np.unique(hashed)[:sketch_size]


def _sketch_jaccard(a: np.ndarray, b: np.ndarray, sketch_size: int) -> float:
    """Mash bottom-sketch Jaccard estimator between two sketches."""
    if a.size == 0 or b.size == 0:
        return 0.0
    union = np.union1d(a, b)
    s = min(sketch_size, union.size)
    bottom = union[:s]
    shared = np.isin(bottom, a, assume_unique=True) & np.isin(bottom, b, assume_unique=True)
    return float(np.count_nonzero(shared)) / s


def _jaccard_to_ani(j: float, k: int) -> float:
    """Convert a k-mer Jaccard to an ANI estimate via the Mash distance formula."""
    if j <= 0.0:
        return 0.0
    return max(0.0, 1.0 - (-1.0 / k * math.log(2.0 * j / (1.0 + j))))


def _sketch_worker(gid):
    """Worker function for parallel MinHash sketching."""
    seq = read_fasta_sequence(fasta_for(gid))
    sk = minhash_sketch(seq, CLUSTER_KMER_SIZE, CLUSTER_SKETCH_SIZE)
    return gid, len(seq), sk

def _jaccard_chunk_worker(args):
    """Worker function for calculating pairwise Jaccard/ANI in chunks."""
    chunk_indices, comparable, sketches, sketch_size, kmer_size, threshold = args
    local_edges = []
    best_anis = {}

    for i in chunk_indices:
        gi = comparable[i]
        si = sketches[gi]
        best_gi = 0.0
        for j in range(i + 1, len(comparable)):
            gj = comparable[j]
            ani = _jaccard_to_ani(_sketch_jaccard(si, sketches[gj], sketch_size), kmer_size)
            if ani > best_gi: best_gi = ani
            if gj not in best_anis or ani > best_anis[gj]: best_anis[gj] = ani
            if ani >= threshold: local_edges.append((gi, gj))
        if gi not in best_anis or best_gi > best_anis[gi]: best_anis[gi] = best_gi
    return local_edges, best_anis

# --- Parallel Backend Functions ---

def _sketch_all_minhash(genome_ids: list) -> tuple:
    """Sketch genomes utilizing all available CPU cores."""
    sketches, lengths, no_sketch = {}, {}, []

    with cf.ProcessPoolExecutor(max_workers=MAX_CORES) as pool:
        futures = {pool.submit(_sketch_worker, gid): gid for gid in genome_ids}
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Sketching (MinHash Parallel)"):
            gid, length, sk = fut.result()
            lengths[gid] = length
            if sk.size == 0: no_sketch.append(gid)
            else: sketches[gid] = sk
    return sketches, lengths, no_sketch

def _edges_minhash(sketches: dict) -> tuple:
    comparable = list(sketches)
    n = len(comparable)
    edges, best_ani = [], {g: 0.0 for g in comparable}

    chunk_size = max(1, n // (MAX_CORES * 4))
    indices = list(range(n))
    chunks = [indices[x:x+chunk_size] for x in range(0, n, chunk_size)]
    args = [(chunk, comparable, sketches, CLUSTER_SKETCH_SIZE, CLUSTER_KMER_SIZE, CLUSTER_ANI_THRESHOLD) for chunk in chunks]

    with cf.ProcessPoolExecutor(max_workers=MAX_CORES) as pool:
        for local_edges, local_best in tqdm(pool.map(_jaccard_chunk_worker, args), total=len(chunks), desc="Pairwise ANI Parallel"):
            edges.extend(local_edges)
            for g, a in local_best.items():
                if a > best_ani[g]:
                    best_ani[g] = a

    return edges, best_ani


def _genome_lengths(genome_ids: list) -> tuple:
    """Measure each genome's length; split into present vs. missing-FASTA."""
    lengths, present, missing = {}, [], []
    for gid in tqdm(genome_ids, desc="Measuring genomes"):
        p = fasta_for(gid)
        if not p.exists():
            lengths[gid] = 0; missing.append(gid); continue
        lengths[gid] = len(read_fasta_sequence(p))
        present.append(gid)
    return lengths, present, missing

def _edges_mash(present_ids: list) -> tuple:
    path_to_gid, paths = {}, []
    for gid in present_ids:
        p = str(fasta_for(gid))
        path_to_gid[p] = gid
        path_to_gid[os.path.basename(p)] = gid
        paths.append(p)

    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "combined")
        subprocess.run(["mash", "sketch", "-p", str(MAX_CORES), "-k", str(CLUSTER_KMER_SIZE), "-s", str(CLUSTER_SKETCH_SIZE), "-o", msh] + paths, check=True, capture_output=True, text=True)
        dist = subprocess.run(["mash", "dist", "-p", str(MAX_CORES), msh + ".msh", msh + ".msh"], check=True, capture_output=True, text=True)

    edges, best_ani = [], {g: 0.0 for g in present_ids}
    for line in dist.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3: continue
        gi = path_to_gid.get(parts[0]) or path_to_gid.get(os.path.basename(parts[0]))
        gj = path_to_gid.get(parts[1]) or path_to_gid.get(os.path.basename(parts[1]))
        if gi is None or gj is None or gi == gj: continue
        ani = 1.0 - float(parts[2])
        if ani > best_ani[gi]: best_ani[gi] = ani
        if ani > best_ani[gj]: best_ani[gj] = ani
        if ani >= CLUSTER_ANI_THRESHOLD and gi < gj: edges.append((gi, gj))
    return edges, best_ani

def _cluster_and_choose(comparable, edges, best_ani, lengths, label_counts, no_sketch, backend) -> pd.DataFrame:
    parent = {g: g for g in comparable}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[rx] = ry

    for a, b in edges: union(a, b)

    clusters = {}
    for g in comparable: clusters.setdefault(find(g), []).append(g)

    def _rep(members):
        if CLUSTER_REPRESENTATIVE == "most_labels": return max(members, key=lambda g: (label_counts.get(g, 0), lengths.get(g, 0), g))
        return max(members, key=lambda g: (lengths.get(g, 0), label_counts.get(g, 0), g))

    rows = []
    for cid, (_root, members) in enumerate(clusters.items()):
        rep = _rep(members)
        for g in members:
            rows.append({
                "genome_id": g, "genome_cluster_id": cid, "genome_cluster_size": len(members),
                "is_cluster_representative": g == rep, "representative_genome_id": rep,
                "sequence_length_bp": lengths.get(g, 0), "n_antibiotic_labels": label_counts.get(g, 0),
                "max_ani_to_other": round(best_ani.get(g, 0.0), 5), "cluster_backend": backend,
            })

    next_cid = len(clusters)
    for g in no_sketch:
        rows.append({
            "genome_id": g, "genome_cluster_id": next_cid, "genome_cluster_size": 1,
            "is_cluster_representative": True, "representative_genome_id": g,
            "sequence_length_bp": lengths.get(g, 0), "n_antibiotic_labels": label_counts.get(g, 0),
            "max_ani_to_other": None, "cluster_backend": backend,
        })
        next_cid += 1

    return pd.DataFrame(rows).sort_values(["genome_cluster_size", "genome_cluster_id", "is_cluster_representative"], ascending=[False, True, False]).reset_index(drop=True)

def cluster_genomes(genome_ids: list, dataset_df: pd.DataFrame) -> pd.DataFrame:
    """Dispatch to the configured clustering backend.
    Returns a one-row-per-genome cluster table."""
    backend = CLUSTER_BACKEND.lower().strip()
    label_counts = dataset_df.groupby("genome_id").size().to_dict()

    if backend == "external":
        if not CLUSTER_EXTERNAL_DIR.exists(): raise FileNotFoundError("CLUSTER_BACKEND='external' but dir doesn't exist.")
        survivors = set(p.name for ext in ("*.fna", "*.fasta", "*.fa") for p in CLUSTER_EXTERNAL_DIR.glob(ext))
        rows, cid = [], 0
        for gid in genome_ids:
            is_kept = any(f"{gid.replace('.', '_')}.{e}" in survivors for e in ("fna", "fasta", "fa"))
            rows.append({"genome_id": gid, "genome_cluster_id": cid if is_kept else pd.NA, "genome_cluster_size": 1 if is_kept else pd.NA, "is_cluster_representative": is_kept, "representative_genome_id": gid if is_kept else "", "sequence_length_bp": pd.NA, "n_antibiotic_labels": label_counts.get(gid, 0), "max_ani_to_other": None, "cluster_backend": "external"})
            if is_kept: cid += 1
        return pd.DataFrame(rows).sort_values(["is_cluster_representative", "genome_id"], ascending=[False, True]).reset_index(drop=True)

    if backend == "minhash":
        sketches, lengths, no_sketch = _sketch_all_minhash(genome_ids)
        edges, best_ani = _edges_minhash(sketches)
        return _cluster_and_choose(list(sketches), edges, best_ani, lengths, label_counts, no_sketch, backend)

    if backend == "mash":
        lengths, present, missing = _genome_lengths(genome_ids)
        edges, best_ani = _edges_mash(present)
        return _cluster_and_choose(present, edges, best_ani, lengths, label_counts, missing, backend)


def build_cluster_summary(cluster_df: pd.DataFrame) -> pd.DataFrame:
    if cluster_df.empty or "genome_cluster_id" not in cluster_df.columns: return pd.DataFrame()
    rows = []
    for cid, sub in cluster_df.dropna(subset=["genome_cluster_id"]).groupby("genome_cluster_id"):
        rep = sub.loc[sub["is_cluster_representative"], "genome_id"]
        rows.append({"genome_cluster_id": cid, "cluster_size": len(sub), "representative_genome_id": rep.iloc[0] if len(rep) else "", "member_genome_ids": ";".join(sorted(sub["genome_id"].astype(str)))})
    return pd.DataFrame(rows).sort_values(["cluster_size", "genome_cluster_id"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 1: Run AMRFinderPlus (one Docker container per genome)
# ---------------------------------------------------------------------------

# If running inside Docker, we need to use the HOST paths for volume mounting
# because the Docker daemon (reachable via socket) is on the host.
HOST_PROJECT_PATH = os.environ.get("HOST_PROJECT_PATH")

def run_amrfinder_one(genome_id: str) -> dict:
    genome_file_name = genome_id.replace(".", "_")
    fasta_path = FASTA_DIR / f"{genome_file_name}.fna"
    out_path = AMRFINDER_OUT_DIR / f"{genome_file_name}_amrfinder.tsv"

    if not fasta_path.exists():
        return {"genome_id": genome_id, "status": "missing_fasta", "out_path": None, "stderr": ""}

    if SKIP_EXISTING and out_path.exists() and out_path.stat().st_size > 0:
        return {"genome_id": genome_id, "status": "skipped_existing", "out_path": str(out_path), "stderr": ""}

    # Map container paths to host paths if HOST_PROJECT_PATH is provided
    if HOST_PROJECT_PATH:
        host_fasta_dir = Path(HOST_PROJECT_PATH) / "data"
        host_amrfinder_out_dir = Path(HOST_PROJECT_PATH) / "genome_firewall_data_ecoli" / "amrfinder_out"
    else:
        host_fasta_dir = FASTA_DIR
        host_amrfinder_out_dir = AMRFINDER_OUT_DIR

    cmd = ["docker", "run", "--rm", "-v", f"{host_fasta_dir}:/data/fasta:ro", "-v", f"{host_amrfinder_out_dir}:/data/out", DOCKER_IMAGE, "amrfinder", "-n", f"/data/fasta/{genome_file_name}.fna", "-O", ORGANISM]
    if USE_PLUS: cmd.append("--plus")
    cmd += ["-o", f"/data/out/{genome_file_name}_amrfinder.tsv", "--threads", "2"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=DOCKER_TIMEOUT_SEC)
    except subprocess.TimeoutExpired: return {"genome_id": genome_id, "status": "timeout", "out_path": None, "stderr": ""}

    if result.returncode != 0: return {"genome_id": genome_id, "status": "failed", "out_path": None, "stderr": (result.stderr or "")[-2000:]}
    return {"genome_id": genome_id, "status": "ok", "out_path": str(out_path), "stderr": ""}

def run_amrfinder_batch(genome_ids: list) -> pd.DataFrame:
    AMRFINDER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    with cf.ThreadPoolExecutor(max_workers=MAX_PARALLEL_CONTAINERS) as ex:
        futures = {ex.submit(run_amrfinder_one, gid): gid for gid in genome_ids}
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Running AMRFinderPlus (Docker)"):
            results.append(fut.result())
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Step 2: Parse AMRFinderPlus TSV outputs into feature matrices
# ---------------------------------------------------------------------------

def _read_amrfinder_tsv(tsv_path: Path) -> pd.DataFrame:
    try: df = pd.read_csv(tsv_path, sep="\t")
    except: return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    return df

def build_feature_matrices(run_log_df: pd.DataFrame) -> dict:
    long_rows = []
    for _, row in run_log_df.iterrows():
        if row["status"] not in {"ok", "skipped_existing"} or not row["out_path"]: continue
        df = _read_amrfinder_tsv(Path(row["out_path"]))
        if df.empty: continue

        gene_col = "Gene symbol" if "Gene symbol" in df.columns else "Element symbol"
        elem_type_col = "Element type" if "Element type" in df.columns else "Type"
        if elem_type_col in df.columns: df = df[df[elem_type_col].str.upper() == "AMR"]
        if df.empty or gene_col not in df.columns: continue

        for _, r in df.iterrows():
            long_rows.append({"genome_id": row["genome_id"], "gene_symbol": r.get(gene_col), "scope": (r.get("Scope") or "unknown").strip().lower() if "Scope" in df.columns else "unknown", "drug_class": r.get("Class"), "drug_subclass": r.get("Subclass")})

    def _pivot(long_df: pd.DataFrame, feature_col: str) -> pd.DataFrame:
        if long_df.empty: return pd.DataFrame()
        long_df = long_df[["genome_id", feature_col]].dropna().drop_duplicates()
        long_df["present"] = 1
        return long_df.pivot_table(index="genome_id", columns=feature_col, values="present", fill_value=0, aggfunc="max").reset_index()

    long_df = pd.DataFrame(long_rows)
    return {
        "gene_all": _pivot(long_df, "gene_symbol"),
        "gene_core": _pivot(long_df[long_df["scope"] == "core"], "gene_symbol") if not long_df.empty else pd.DataFrame(),
        "gene_plus": _pivot(long_df[long_df["scope"] == "plus"], "gene_symbol") if not long_df.empty else pd.DataFrame(),
        "gene_reference": long_df[["gene_symbol", "scope", "drug_class", "drug_subclass"]].dropna(subset=["gene_symbol"]).drop_duplicates(subset=["gene_symbol"]).sort_values(["scope", "drug_class", "gene_symbol"]).reset_index(drop=True) if not long_df.empty else pd.DataFrame(),
        "class_all": _pivot(long_df, "drug_class"),
        "class_core": _pivot(long_df[long_df["scope"] == "core"], "drug_class") if not long_df.empty else pd.DataFrame(),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main():
    check_docker()
    ensure_image_present()
    if PRINT_DATABASE_VERSION: print_database_version()

    if not DATASET_CSV.exists(): raise FileNotFoundError(f"{DATASET_CSV} not found.")

    dataset_df = load_dataset(DATASET_CSV)
    genome_ids = sorted(dataset_df["genome_id"].dropna().tolist())

    # --- cluster genomes into strain types (and optionally drop duplicates) ---
    cluster_df = None
    if GENOME_CLUSTERING:
        action = GENOME_CLUSTER_ACTION.lower().strip()

        # --- PHASE 1 CHECKPOINT ---
        if USE_CHECKPOINTS and GENOME_CLUSTER_TABLE_CSV.exists():
            print(f"\n=== Loading Genome Clusters from Checkpoint ===")
            print(f"Skipping parallel calculations. Reading from {GENOME_CLUSTER_TABLE_CSV}")
            cluster_df = pd.read_csv(GENOME_CLUSTER_TABLE_CSV)

            # Ensure "genome_id" stays string type to prevent bugs
            cluster_df["genome_id"] = cluster_df["genome_id"].astype(str)
            n_clusters = int(cluster_df["genome_cluster_id"].dropna().nunique())

            print(f"  Loaded {len(cluster_df)} genomes across {n_clusters} clusters.")
        else:
            print(f"\n=== Genome clustering (backend={CLUSTER_BACKEND}, ANI >= {CLUSTER_ANI_THRESHOLD:.4f}, action={action}) ===")
            cluster_df = cluster_genomes(genome_ids, dataset_df)
            GENOME_CLUSTER_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
            cluster_df.to_csv(GENOME_CLUSTER_TABLE_CSV, index=False)

            cluster_summary = build_cluster_summary(cluster_df)
            cluster_summary.to_csv(GENOME_CLUSTER_SUMMARY_CSV, index=False)

        if action == "drop":
            kept_ids = sorted(cluster_df.loc[cluster_df["is_cluster_representative"], "genome_id"].tolist())
            n_dropped = len(genome_ids) - len(kept_ids)
            print(f"  action=drop: keeping {len(kept_ids)} representatives, dropping {n_dropped} near-duplicate genomes")
            genome_ids = kept_ids
            dataset_df = dataset_df[dataset_df["genome_id"].isin(kept_ids)].copy()

    # --- PHASE 2 CHECKPOINT (Handled natively by SKIP_EXISTING) ---
    print(f"\n=== Running AMRFinderPlus on {len(genome_ids)} genomes (plus={USE_PLUS}) ===")
    if SKIP_EXISTING:
        print("  (SKIP_EXISTING=True: Checkpointing enabled. Will skip previously processed genomes.)")

    run_log_df = run_amrfinder_batch(genome_ids)
    run_log_df.to_csv(RUN_LOG_CSV, index=False)
    print(f"\nRun status counts:\n{run_log_df['status'].value_counts()}")

    failed = run_log_df[run_log_df["status"] == "failed"]
    if not failed.empty:
        print(f"\nWARNING: {len(failed)} genomes failed. First failure stderr:\n{failed.iloc[0]['stderr']}")

    print("\n=== Parsing AMRFinderPlus outputs into feature matrices ===")
    matrices = build_feature_matrices(run_log_df)

    # Append labels + cluster columns (+ sequence) to the main all-scope matrix.
    matrices["gene_all"] = augment_feature_matrix(matrices["gene_all"], dataset_df, cluster_df)

    def _save(df, path, label):
        if df.empty: return
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"{label} -> {path} (shape: {df.shape[0]} rows x {df.shape[1]-1} other columns)")

    _save(matrices["gene_all"], FEATURE_MATRIX_CSV, "Gene matrix (all) + labels + clusters")
    _save(matrices["gene_core"], FEATURE_MATRIX_CORE_CSV, "Gene matrix (core)")
    _save(matrices["gene_plus"], FEATURE_MATRIX_PLUS_CSV, "Gene matrix (plus)")
    _save(matrices["gene_reference"], GENE_REFERENCE_CSV, "Gene reference lookup")
    _save(matrices["class_all"], CLASS_SUMMARY_CSV, "Drug-class summary (all)")
    _save(matrices["class_core"], CLASS_SUMMARY_CORE_CSV, "Drug-class summary (core)")

    print("\nDone. Every genome is tagged with its cluster (genome_cluster_id), so the "
          "main amr_gene_feature_matrix.csv supports both training (features -> "
          "Resistant/Susceptible) and analysis: group by genome_cluster_id to compare "
          "AMR profiles across strain types, or filter to is_cluster_representative to "
          "get one genome per type. genome_cluster_summary.csv lists the types and their "
          "members; genome_cluster_table.csv is the full per-genome mapping.")


if __name__ == "__main__":
    main()