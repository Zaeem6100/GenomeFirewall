"""
Genome Firewall — Module 01B: Build AMR feature matrices from EXISTING
AMRFinderPlus outputs (NO Docker, NO AMRFinderPlus re-run)
======================================================================

Drop-in replacement for the Docker-driven pipeline. AMRFinderPlus has already
been run and its per-genome `*.tsv` outputs are sitting in AMRFINDER_OUT_DIR.
This script:

  1. DISCOVERS which genomes already have an AMRFinderPlus `.tsv`
     (replaces the "one Docker container per genome" step; skips the rest).
  2. (Optional) CLUSTERS those genomes into strain types by estimated ANI —
     identical logic to before; degrades gracefully / self-skips if the FASTAs
     and a cluster checkpoint are both absent.
  3. PARSES every existing `.tsv` into the same feature matrices as before.
  4. AUGMENTS the main matrix with BV-BRC labels (+ cluster columns, + optional
     whole-genome sequence column, + the ACTUAL nucleotide sequence of each
     detected AMR gene, sliced out of the genome FASTA at the coordinates
     AMRFinderPlus reports).

Nothing here launches Docker or AMRFinderPlus. The only two things it needs on
disk are the dataset CSV (for labels) and the folder of `.tsv` outputs. FASTAs
are only touched if GENOME_CLUSTERING is on (for sketching), SEQUENCE_MODE is
"length"/"full"/"path", or EXTRACT_AMR_SEQUENCES is on (to pull the AMR gene
nucleotide sequences).
"""

import concurrent.futures as cf
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG -- edit these values directly, no command-line flags needed
# ---------------------------------------------------------------------------

DATASET_CSV = Path("/Users/zaeemasghar/Documents/AppRocket/hackthon/genome_firewall_data_ecoli/filtered_BVBRC_genome_amr.csv")
FASTA_DIR = Path("/Users/zaeemasghar/Documents/AppRocket/GenomeSeq").resolve()

# >>> The folder that ALREADY contains your AMRFinderPlus .tsv outputs. <<<
AMRFINDER_OUT_DIR = Path("./genome_firewall_data_ecoli/amrfinder_out").resolve()

# Filename convention of the existing outputs. The original runner wrote
#   <genome_id with '.' -> '_'> + AMRFINDER_TSV_SUFFIX
# e.g. genome_id "511145.12"  ->  "511145_12_amrfinder.tsv".
# If your files are named differently, change ONLY this suffix.
AMRFINDER_TSV_SUFFIX = "_amrfinder.tsv"

FEATURE_MATRIX_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_gene_feature_matrix.csv")
FEATURE_MATRIX_CORE_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_gene_feature_matrix_core.csv")
FEATURE_MATRIX_PLUS_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_gene_feature_matrix_plus.csv")
GENE_REFERENCE_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_gene_reference.csv")
CLASS_SUMMARY_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_class_summary.csv")
CLASS_SUMMARY_CORE_CSV = Path("./genome_firewall_data_ecoli/summaries/amr_class_summary_core.csv")
RUN_LOG_CSV = Path("./genome_firewall_data_ecoli/amrfinder_discovery_log.csv")

# If True, only genomes that actually have a .tsv are carried downstream. Keep
# this True: otherwise unprocessed genomes reappear in the matrix as misleading
# all-zero gene vectors (can't tell "no AMR genes" from "never processed").
RESTRICT_TO_AVAILABLE = True

MAX_CORES = 6                  # Max CPU cores for clustering operations
USE_CHECKPOINTS = True         # If True, loads existing cluster tables instead of recalculating
PRINT_DISCOVERY_ORPHANS = True # List .tsv files that don't map to a dataset genome_id

SEQUENCE_MODE = "length"       # "none" | "length" | "path" | "full"
                               #   "length"/"full"/"path" read the FASTAs; set "none"
                               #   if you no longer have the FASTAs on disk.

# >>> AMR feature sequence extraction ----------------------------------------
# Pull the ACTUAL nucleotide sequence of every detected AMR gene out of the
# genome FASTA, using the AMRFinderPlus coordinates (Contig id / Start / Stop /
# Strand), and add it to the main matrix so the classifier can see the sequence
# alongside the 0/1 gene columns. Needs the FASTAs on disk (FASTA_DIR).
EXTRACT_AMR_SEQUENCES = True
AMR_SEQ_DELIMITER = ""           # how to join multiple AMR gene sequences in the
                                 # concatenated column. "" = plain concat; use e.g.
                                 # "N" if you want a spacer between adjacent genes
                                 # (avoids spurious junction k-mers when you vectorize).
AMR_SEQUENCE_INCLUDE_MAP = True  # also emit a 'gene:sequence;...' column so you can
                                 # recover per-gene sequences later if needed.

# >>> genome clustering / strain typing --------------------------------------
GENOME_CLUSTERING = True         # group near-identical genomes into clusters
GENOME_CLUSTER_ACTION = "annotate"  # "annotate" -> keep ALL genomes, tag each with its cluster (analysis mode)
                                    # "drop"     -> collapse each cluster to one representative (dedup mode)
CLUSTER_BACKEND = "minhash"      # "minhash" (built-in, no deps) | "mash" (needs `mash` on PATH)
                                 #   | "external" (dRep/skDER output; supports "drop" only)
CLUSTER_ANI_THRESHOLD = 0.999    # genomes with estimated ANI >= this go in the same cluster.
CLUSTER_KMER_SIZE = 21           # Mash's default k; good for bacterial genomes
CLUSTER_SKETCH_SIZE = 2000       # bottom-K MinHash sketch size (bigger = more accurate, slower)
CLUSTER_REPRESENTATIVE = "longest"  # "longest" | "most_labels"
CLUSTER_EXTERNAL_DIR = Path("./genome_firewall_data_ecoli/drep_out/dereplicated_genomes")  # only for backend="external"
GENOME_CLUSTER_TABLE_CSV = Path("./genome_firewall_data_ecoli/genome_cluster_table.csv")
GENOME_CLUSTER_SUMMARY_CSV = Path("./genome_firewall_data_ecoli/genome_cluster_summary.csv")


# ---------------------------------------------------------------------------
# Step 0: Load + normalize the dataset CSV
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
# Step 0.5: sequence helpers + feature-matrix augmentation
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


# --- AMR gene sequence extraction helpers -----------------------------------

# Reverse-complement, IUPAC-aware so ambiguity codes survive the flip.
_COMPLEMENT = str.maketrans(
    "ACGTNRYSWKMBDHVacgtnryswkmbdhv",
    "TGCANYRSWMKVHDBtgcanyrswmkvhdb",
)


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def read_fasta_contigs(fasta_path: Path) -> dict:
    """Parse a FASTA into {contig_id: sequence}.

    The contig_id is the first whitespace-delimited token of each header, which
    is exactly what AMRFinderPlus records in its 'Contig id' column, so the two
    line up for coordinate-based slicing.
    """
    contigs = {}
    if not fasta_path.exists():
        return contigs
    cid, parts = None, []
    with open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cid is not None:
                    contigs[cid] = "".join(parts)
                header = line[1:].strip()
                cid = header.split()[0] if header else ""
                parts = []
            else:
                parts.append(line.strip())
    if cid is not None:
        contigs[cid] = "".join(parts)
    return contigs


def extract_feature_sequence(contigs: dict, contig_id, start, stop, strand) -> str:
    """Slice one AMR feature's nucleotide sequence out of its contig.

    AMRFinderPlus uses 1-based, inclusive coordinates with Start <= Stop; the
    Strand column tells us orientation, so minus-strand features are
    reverse-complemented. Returns "" if the contig or coords can't be resolved.
    """
    seq = contigs.get(str(contig_id))
    if not seq:
        return ""
    try:
        s, e = int(start), int(stop)
    except (TypeError, ValueError):
        return ""
    if s > e:
        s, e = e, s
    sub = seq[s - 1:e]  # 1-based inclusive -> 0-based slice
    if not sub:
        return ""
    return revcomp(sub) if str(strand).strip() == "-" else sub


def summarize_amr_sequences(amr_seq_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-feature AMR sequences into one row per genome.

    Columns produced:
      - n_amr_gene_hits      : how many AMR features had an extractable sequence
      - amr_gene_symbols     : ';'-joined gene symbols, in genomic order
      - amr_gene_sequence    : the concatenated nucleotide sequence of those
                               AMR genes (joined with AMR_SEQ_DELIMITER)
      - amr_gene_sequence_map: 'gene:seq;gene:seq;...' (only if
                               AMR_SEQUENCE_INCLUDE_MAP), so per-gene sequences
                               can be recovered later.
    """
    if amr_seq_df is None or amr_seq_df.empty:
        return pd.DataFrame()

    rows = []
    for gid, sub in amr_seq_df.groupby("genome_id"):
        genes = sub["gene_symbol"].astype(str).tolist()
        seqs = sub["sequence"].astype(str).tolist()
        rec = {
            "genome_id": gid,
            "n_amr_gene_hits": len(seqs),
            "amr_gene_symbols": ";".join(genes),
            "amr_gene_sequence": AMR_SEQ_DELIMITER.join(seqs),
        }
        if AMR_SEQUENCE_INCLUDE_MAP:
            rec["amr_gene_sequence_map"] = ";".join(
                f"{g}:{s}" for g, s in zip(genes, seqs)
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def augment_feature_matrix(gene_all: pd.DataFrame, dataset_df: pd.DataFrame,
                           cluster_df: pd.DataFrame = None,
                           amr_seq_summary: pd.DataFrame = None) -> pd.DataFrame:
    """
    Append label/metadata columns (Genome Name, Antibiotic, Resistant Phenotype),
    the genome cluster columns (if cluster_df is given), an optional whole-genome
    sequence column, and the extracted AMR gene sequence columns (if
    amr_seq_summary is given) to the per-genome gene feature matrix.

    Since the BV-BRC labels are one row per (genome, antibiotic), merging turns
    the per-genome matrix into one row per (genome, antibiotic). The AMR sequence
    columns are per-genome, so they broadcast across that genome's antibiotic rows.

    IMPORTANT: this LEFT-merges starting from `dataset_df`'s label rows, so
    main() must have already filtered `dataset_df` down to genomes that actually
    have output (RESTRICT_TO_AVAILABLE) / to the kept representatives (drop mode),
    otherwise unprocessed genomes reappear here as all-zero gene vectors.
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

    # Optional whole-genome sequence column, computed once per genome then mapped.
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

    # AMR gene sequence columns (the actual DNA behind each detected feature).
    amr_seq_cols = []
    if amr_seq_summary is not None and not amr_seq_summary.empty:
        amr_seq_cols = [c for c in amr_seq_summary.columns if c != "genome_id"]
        asum = amr_seq_summary.copy()
        asum["genome_id"] = asum["genome_id"].astype(str).str.strip()
        merged = merged.merge(asum, on="genome_id", how="left")
        # Genomes with no detected AMR genes get 0 hits / empty sequence strings
        # rather than NaN, so the column stays clean for training.
        if "n_amr_gene_hits" in merged.columns:
            merged["n_amr_gene_hits"] = merged["n_amr_gene_hits"].fillna(0).astype(int)
        for c in (col for col in amr_seq_cols if col != "n_amr_gene_hits"):
            merged[c] = merged[c].fillna("")

    ordered = (["genome_id"] + label_cols + cluster_cols
               + seq_cols + amr_seq_cols + gene_cols)
    return merged[ordered]


# ---------------------------------------------------------------------------
# Step 0.8: Genome clustering (strain typing by ANI) -- unchanged from original
# ---------------------------------------------------------------------------

_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _b, _v in zip(b"ACGT", (0, 1, 2, 3)):
    _BASE_LUT[_b] = _v
for _b, _v in zip(b"acgt", (0, 1, 2, 3)):
    _BASE_LUT[_b] = _v
_HASH_MULT = np.uint64(0x9E3779B97F4A7C15)  # odd multiplicative-hash constant (bijective mod 2^64)


def minhash_sketch(seq: str, k: int, sketch_size: int) -> np.ndarray:
    """Bottom-`sketch_size` MinHash of the genome's *canonical* k-mers."""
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
            if ani > best_gi:
                best_gi = ani
            if gj not in best_anis or ani > best_anis[gj]:
                best_anis[gj] = ani
            if ani >= threshold:
                local_edges.append((gi, gj))
        if gi not in best_anis or best_gi > best_anis[gi]:
            best_anis[gi] = best_gi
    return local_edges, best_anis


# --- Parallel backend functions ---

def _sketch_all_minhash(genome_ids: list) -> tuple:
    """Sketch genomes utilizing all available CPU cores."""
    sketches, lengths, no_sketch = {}, {}, []

    with cf.ProcessPoolExecutor(max_workers=MAX_CORES) as pool:
        futures = {pool.submit(_sketch_worker, gid): gid for gid in genome_ids}
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Sketching (MinHash Parallel)"):
            gid, length, sk = fut.result()
            lengths[gid] = length
            if sk.size == 0:
                no_sketch.append(gid)
            else:
                sketches[gid] = sk
    return sketches, lengths, no_sketch


def _edges_minhash(sketches: dict) -> tuple:
    comparable = list(sketches)
    n = len(comparable)
    edges, best_ani = [], {g: 0.0 for g in comparable}

    chunk_size = max(1, n // (MAX_CORES * 4))
    indices = list(range(n))
    chunks = [indices[x:x + chunk_size] for x in range(0, n, chunk_size)]
    args = [(chunk, comparable, sketches, CLUSTER_SKETCH_SIZE, CLUSTER_KMER_SIZE, CLUSTER_ANI_THRESHOLD)
            for chunk in chunks]

    with cf.ProcessPoolExecutor(max_workers=MAX_CORES) as pool:
        for local_edges, local_best in tqdm(pool.map(_jaccard_chunk_worker, args),
                                            total=len(chunks), desc="Pairwise ANI Parallel"):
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
            lengths[gid] = 0
            missing.append(gid)
            continue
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
        subprocess.run(["mash", "sketch", "-p", str(MAX_CORES), "-k", str(CLUSTER_KMER_SIZE),
                        "-s", str(CLUSTER_SKETCH_SIZE), "-o", msh] + paths,
                       check=True, capture_output=True, text=True)
        dist = subprocess.run(["mash", "dist", "-p", str(MAX_CORES), msh + ".msh", msh + ".msh"],
                              check=True, capture_output=True, text=True)

    edges, best_ani = [], {g: 0.0 for g in present_ids}
    for line in dist.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        gi = path_to_gid.get(parts[0]) or path_to_gid.get(os.path.basename(parts[0]))
        gj = path_to_gid.get(parts[1]) or path_to_gid.get(os.path.basename(parts[1]))
        if gi is None or gj is None or gi == gj:
            continue
        ani = 1.0 - float(parts[2])
        if ani > best_ani[gi]:
            best_ani[gi] = ani
        if ani > best_ani[gj]:
            best_ani[gj] = ani
        if ani >= CLUSTER_ANI_THRESHOLD and gi < gj:
            edges.append((gi, gj))
    return edges, best_ani


def _cluster_and_choose(comparable, edges, best_ani, lengths, label_counts, no_sketch, backend) -> pd.DataFrame:
    parent = {g: g for g in comparable}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for a, b in edges:
        union(a, b)

    clusters = {}
    for g in comparable:
        clusters.setdefault(find(g), []).append(g)

    def _rep(members):
        if CLUSTER_REPRESENTATIVE == "most_labels":
            return max(members, key=lambda g: (label_counts.get(g, 0), lengths.get(g, 0), g))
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

    return pd.DataFrame(rows).sort_values(
        ["genome_cluster_size", "genome_cluster_id", "is_cluster_representative"],
        ascending=[False, True, False]).reset_index(drop=True)


def cluster_genomes(genome_ids: list, dataset_df: pd.DataFrame) -> pd.DataFrame:
    """Dispatch to the configured clustering backend. One row per genome."""
    backend = CLUSTER_BACKEND.lower().strip()
    label_counts = dataset_df.groupby("genome_id").size().to_dict()

    if backend == "external":
        if not CLUSTER_EXTERNAL_DIR.exists():
            raise FileNotFoundError("CLUSTER_BACKEND='external' but dir doesn't exist.")
        survivors = set(p.name for ext in ("*.fna", "*.fasta", "*.fa")
                        for p in CLUSTER_EXTERNAL_DIR.glob(ext))
        rows, cid = [], 0
        for gid in genome_ids:
            is_kept = any(f"{gid.replace('.', '_')}.{e}" in survivors for e in ("fna", "fasta", "fa"))
            rows.append({
                "genome_id": gid, "genome_cluster_id": cid if is_kept else pd.NA,
                "genome_cluster_size": 1 if is_kept else pd.NA, "is_cluster_representative": is_kept,
                "representative_genome_id": gid if is_kept else "", "sequence_length_bp": pd.NA,
                "n_antibiotic_labels": label_counts.get(gid, 0), "max_ani_to_other": None,
                "cluster_backend": "external",
            })
            if is_kept:
                cid += 1
        return pd.DataFrame(rows).sort_values(
            ["is_cluster_representative", "genome_id"], ascending=[False, True]).reset_index(drop=True)

    if backend == "minhash":
        sketches, lengths, no_sketch = _sketch_all_minhash(genome_ids)
        edges, best_ani = _edges_minhash(sketches)
        return _cluster_and_choose(list(sketches), edges, best_ani, lengths, label_counts, no_sketch, backend)

    if backend == "mash":
        lengths, present, missing = _genome_lengths(genome_ids)
        edges, best_ani = _edges_mash(present)
        return _cluster_and_choose(present, edges, best_ani, lengths, label_counts, missing, backend)

    raise ValueError(f"Unknown CLUSTER_BACKEND: {CLUSTER_BACKEND!r}")


def build_cluster_summary(cluster_df: pd.DataFrame) -> pd.DataFrame:
    if cluster_df.empty or "genome_cluster_id" not in cluster_df.columns:
        return pd.DataFrame()
    rows = []
    for cid, sub in cluster_df.dropna(subset=["genome_cluster_id"]).groupby("genome_cluster_id"):
        rep = sub.loc[sub["is_cluster_representative"], "genome_id"]
        rows.append({
            "genome_cluster_id": cid, "cluster_size": len(sub),
            "representative_genome_id": rep.iloc[0] if len(rep) else "",
            "member_genome_ids": ";".join(sorted(sub["genome_id"].astype(str))),
        })
    return pd.DataFrame(rows).sort_values(
        ["cluster_size", "genome_cluster_id"], ascending=[False, True]).reset_index(drop=True)


def _count_available_fastas(genome_ids: list) -> int:
    return sum(1 for gid in genome_ids if fasta_for(gid).exists())


# ---------------------------------------------------------------------------
# Step 1 (REPLACES the Docker run): discover existing AMRFinderPlus outputs
# ---------------------------------------------------------------------------

def discover_amrfinder_outputs(genome_ids: list) -> pd.DataFrame:
    """Find already-computed AMRFinderPlus `.tsv` files. NO Docker, NO AMRFinderPlus.

    For each dataset genome_id we look for:
        AMRFINDER_OUT_DIR / (<genome_id with '.'->'_'> + AMRFINDER_TSV_SUFFIX)

    Returns a run-log DataFrame (genome_id, status, out_path) compatible with
    build_feature_matrices. status is "available" (tsv present & non-empty) or
    "missing_output" (no usable tsv). Also surfaces any `.tsv` in the directory
    that did NOT map to a dataset genome_id, so filename mismatches are obvious.
    """
    results = []
    matched_names = set()
    for gid in genome_ids:
        genome_file_name = gid.replace(".", "_")
        out_path = AMRFINDER_OUT_DIR / f"{genome_file_name}{AMRFINDER_TSV_SUFFIX}"
        if out_path.exists() and out_path.stat().st_size > 0:
            results.append({"genome_id": gid, "status": "available",
                            "out_path": str(out_path)})
            matched_names.add(out_path.name)
        else:
            results.append({"genome_id": gid, "status": "missing_output",
                            "out_path": None})

    # Report orphan TSVs (present on disk but not tied to a dataset genome_id).
    if PRINT_DISCOVERY_ORPHANS and AMRFINDER_OUT_DIR.exists():
        all_tsvs = {p.name for p in AMRFINDER_OUT_DIR.glob(f"*{AMRFINDER_TSV_SUFFIX}")}
        orphans = sorted(all_tsvs - matched_names)
        if orphans:
            print(f"\nNote: {len(orphans)} .tsv file(s) in {AMRFINDER_OUT_DIR} did NOT match "
                  f"any dataset genome_id (extra genomes or a naming mismatch):")
            for name in orphans[:10]:
                print(f"    {name}")
            if len(orphans) > 10:
                print(f"    ... and {len(orphans) - 10} more")

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Step 2: Parse AMRFinderPlus TSV outputs into feature matrices
# ---------------------------------------------------------------------------

def _read_amrfinder_tsv(tsv_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(tsv_path, sep="\t")
    except Exception:
        return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    return df


def _find_col(df: pd.DataFrame, candidates) -> str:
    """Return the first candidate column name present in df, else None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def build_feature_matrices(run_log_df: pd.DataFrame) -> dict:
    long_rows = []
    amr_seq_rows = []  # one record per detected AMR feature with an extractable sequence

    for _, row in run_log_df.iterrows():
        out_path = row.get("out_path")
        # Robust to status naming: parse anything that points at a real file.
        if not isinstance(out_path, str) or not out_path:
            continue
        tsv_path = Path(out_path)
        if not tsv_path.exists():
            continue

        df = _read_amrfinder_tsv(tsv_path)
        if df.empty:
            continue

        gene_col = "Gene symbol" if "Gene symbol" in df.columns else "Element symbol"
        elem_type_col = "Element type" if "Element type" in df.columns else "Type"
        if elem_type_col in df.columns:
            df = df[df[elem_type_col].astype(str).str.upper() == "AMR"]
        if df.empty or gene_col not in df.columns:
            continue

        has_scope = "Scope" in df.columns

        # --- Optional: resolve this genome's coordinate columns + FASTA once,
        #     so we can slice the actual AMR gene sequences out of the assembly.
        contigs = {}
        contig_col = start_col = stop_col = strand_col = None
        if EXTRACT_AMR_SEQUENCES:
            contig_col = _find_col(df, ["Contig id", "Contig", "Sequence name"])
            start_col = _find_col(df, ["Start"])
            stop_col = _find_col(df, ["Stop", "End"])
            strand_col = _find_col(df, ["Strand"])
            if contig_col and start_col and stop_col:
                contigs = read_fasta_contigs(fasta_for(row["genome_id"]))

        for _, r in df.iterrows():
            sc = r.get("Scope")
            scope = str(sc).strip().lower() if (has_scope and pd.notna(sc)) else "unknown"
            long_rows.append({
                "genome_id": row["genome_id"],
                "gene_symbol": r.get(gene_col),
                "scope": scope,
                "drug_class": r.get("Class"),
                "drug_subclass": r.get("Subclass"),
            })

            # Slice out the AMR gene's nucleotide sequence, if we have coords + FASTA.
            if EXTRACT_AMR_SEQUENCES and contigs and contig_col and start_col and stop_col:
                nt = extract_feature_sequence(
                    contigs,
                    r.get(contig_col),
                    r.get(start_col),
                    r.get(stop_col),
                    r.get(strand_col) if strand_col else "+",
                )
                if nt:
                    amr_seq_rows.append({
                        "genome_id": row["genome_id"],
                        "gene_symbol": r.get(gene_col),
                        "sequence": nt,
                    })

    def _pivot(long_df: pd.DataFrame, feature_col: str) -> pd.DataFrame:
        if long_df.empty:
            return pd.DataFrame()
        long_df = long_df[["genome_id", feature_col]].dropna().drop_duplicates()
        long_df["present"] = 1
        return long_df.pivot_table(index="genome_id", columns=feature_col, values="present",
                                   fill_value=0, aggfunc="max").reset_index()

    long_df = pd.DataFrame(long_rows)
    return {
        "gene_all": _pivot(long_df, "gene_symbol"),
        "gene_core": _pivot(long_df[long_df["scope"] == "core"], "gene_symbol") if not long_df.empty else pd.DataFrame(),
        "gene_plus": _pivot(long_df[long_df["scope"] == "plus"], "gene_symbol") if not long_df.empty else pd.DataFrame(),
        "gene_reference": long_df[["gene_symbol", "scope", "drug_class", "drug_subclass"]]
            .dropna(subset=["gene_symbol"]).drop_duplicates(subset=["gene_symbol"])
            .sort_values(["scope", "drug_class", "gene_symbol"]).reset_index(drop=True)
            if not long_df.empty else pd.DataFrame(),
        "class_all": _pivot(long_df, "drug_class"),
        "class_core": _pivot(long_df[long_df["scope"] == "core"], "drug_class") if not long_df.empty else pd.DataFrame(),
        "amr_sequences": pd.DataFrame(amr_seq_rows),  # per-feature AMR gene sequences
    }


# ---------------------------------------------------------------------------
# Orchestration (no Docker)
# ---------------------------------------------------------------------------

def main():
    # --- Preconditions (no Docker needed) ---
    if not DATASET_CSV.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {DATASET_CSV}")
    if not AMRFINDER_OUT_DIR.exists():
        raise FileNotFoundError(
            f"AMRFinderPlus output directory not found: {AMRFINDER_OUT_DIR}\n"
            "This script does NOT run AMRFinderPlus; it expects the .tsv outputs to "
            "already be there. Point AMRFINDER_OUT_DIR at the folder that holds them."
        )

    dataset_df = load_dataset(DATASET_CSV)
    genome_ids = sorted(dataset_df["genome_id"].dropna().unique().tolist())
    print(f"Dataset: {len(genome_ids)} unique genome_ids across {len(dataset_df)} label rows.")

    # --- Discover existing AMRFinderPlus outputs (replaces the Docker run) ---
    print(f"\n=== Discovering existing AMRFinderPlus .tsv outputs in {AMRFINDER_OUT_DIR} ===")
    run_log_df = discover_amrfinder_outputs(genome_ids)
    RUN_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    run_log_df.to_csv(RUN_LOG_CSV, index=False)

    n_available = int((run_log_df["status"] == "available").sum())
    n_missing = int((run_log_df["status"] == "missing_output").sum())
    print(f"  found output for {n_available} genomes; {n_missing} have no .tsv (skipped).")
    print(f"  discovery log -> {RUN_LOG_CSV}")

    if n_available == 0:
        raise RuntimeError(
            "No .tsv files matched any dataset genome_id.\n"
            f"  - Checked directory : {AMRFINDER_OUT_DIR}\n"
            f"  - Expected filename : <genome_id with '.'->'_'>{AMRFINDER_TSV_SUFFIX}\n"
            "Adjust AMRFINDER_OUT_DIR / AMRFINDER_TSV_SUFFIX to match your actual files."
        )

    available_ids = run_log_df.loc[run_log_df["status"] == "available", "genome_id"].tolist()

    # Only carry genomes we actually have output for. Otherwise unprocessed
    # genomes reappear later as misleading all-zero gene vectors.
    if RESTRICT_TO_AVAILABLE:
        genome_ids = sorted(available_ids)
        dataset_df = dataset_df[dataset_df["genome_id"].isin(available_ids)].copy()

    # --- Optional: genome clustering / strain typing (same logic as before) ---
    cluster_df = None
    if GENOME_CLUSTERING:
        action = GENOME_CLUSTER_ACTION.lower().strip()
        backend = CLUSTER_BACKEND.lower().strip()

        if USE_CHECKPOINTS and GENOME_CLUSTER_TABLE_CSV.exists():
            print("\n=== Loading genome clusters from checkpoint ===")
            print(f"  Reading {GENOME_CLUSTER_TABLE_CSV} (skipping recomputation).")
            cluster_df = pd.read_csv(GENOME_CLUSTER_TABLE_CSV)
            cluster_df["genome_id"] = cluster_df["genome_id"].astype(str)
            cluster_df = cluster_df[cluster_df["genome_id"].isin(genome_ids)].copy()
            n_clusters = int(cluster_df["genome_cluster_id"].dropna().nunique())
            print(f"  Loaded {len(cluster_df)} genomes across {n_clusters} clusters.")
        else:
            # Clustering needs FASTAs (except the 'external' backend). If they're
            # gone and there's no checkpoint, skip cleanly instead of producing
            # a table of all-singleton clusters.
            can_cluster = (backend == "external") or (_count_available_fastas(genome_ids) > 0)
            if not can_cluster:
                print(
                    "\nWARNING: GENOME_CLUSTERING=True but no FASTAs were found in "
                    f"{FASTA_DIR} and no cluster checkpoint exists.\n"
                    "  Skipping clustering -> no cluster columns will be added.\n"
                    "  (Set GENOME_CLUSTERING=False to silence this, restore the FASTAs, "
                    "or drop in a genome_cluster_table.csv checkpoint.)"
                )
            else:
                print(f"\n=== Genome clustering (backend={CLUSTER_BACKEND}, "
                      f"ANI >= {CLUSTER_ANI_THRESHOLD:.4f}, action={action}) ===")
                cluster_df = cluster_genomes(genome_ids, dataset_df)
                GENOME_CLUSTER_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
                cluster_df.to_csv(GENOME_CLUSTER_TABLE_CSV, index=False)
                build_cluster_summary(cluster_df).to_csv(GENOME_CLUSTER_SUMMARY_CSV, index=False)
                print(f"  cluster table   -> {GENOME_CLUSTER_TABLE_CSV}")
                print(f"  cluster summary -> {GENOME_CLUSTER_SUMMARY_CSV}")

        if cluster_df is not None and action == "drop":
            kept_ids = sorted(
                cluster_df.loc[cluster_df["is_cluster_representative"], "genome_id"].tolist()
            )
            print(f"  action=drop: keeping {len(kept_ids)} representatives, dropping "
                  f"{len(genome_ids) - len(kept_ids)} near-duplicate genomes.")
            genome_ids = kept_ids
            dataset_df = dataset_df[dataset_df["genome_id"].isin(kept_ids)].copy()
            run_log_df = run_log_df[run_log_df["genome_id"].isin(kept_ids)].copy()

    # --- Parse existing TSVs into feature matrices ---
    n_to_parse = int(run_log_df["out_path"].apply(lambda p: isinstance(p, str) and bool(p)).sum())
    print(f"\n=== Parsing {n_to_parse} AMRFinderPlus outputs into feature matrices ===")
    matrices = build_feature_matrices(run_log_df)

    # Collapse the per-feature AMR sequences to one row per genome.
    amr_seq_summary = summarize_amr_sequences(matrices.get("amr_sequences"))
    if EXTRACT_AMR_SEQUENCES:
        if amr_seq_summary.empty:
            print(
                "  [note] EXTRACT_AMR_SEQUENCES=True but no AMR gene sequences were "
                f"extracted.\n         Check that the FASTAs exist in {FASTA_DIR} and that "
                "the TSVs contain Contig id / Start / Stop columns."
            )
        else:
            total_hits = int(amr_seq_summary["n_amr_gene_hits"].sum())
            print(f"  extracted {total_hits} AMR gene sequences across "
                  f"{len(amr_seq_summary)} genomes.")

    # Attach labels (+ cluster columns, + whole-genome sequence, + AMR gene
    # sequences) to the main matrix.
    matrices["gene_all"] = augment_feature_matrix(
        matrices["gene_all"], dataset_df, cluster_df, amr_seq_summary
    )

    def _save(df, path, label):
        if df is None or df.empty:
            print(f"  [skip] {label}: nothing to write (empty).")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"  {label} -> {path}  ({df.shape[0]} rows x {df.shape[1] - 1} other cols)")

    print("\n=== Writing feature matrices ===")
    _save(matrices["gene_all"], FEATURE_MATRIX_CSV, "Gene matrix (all) + labels + clusters + AMR seq")
    _save(matrices["gene_core"], FEATURE_MATRIX_CORE_CSV, "Gene matrix (core)")
    _save(matrices["gene_plus"], FEATURE_MATRIX_PLUS_CSV, "Gene matrix (plus)")
    _save(matrices["gene_reference"], GENE_REFERENCE_CSV, "Gene reference lookup")
    _save(matrices["class_all"], CLASS_SUMMARY_CSV, "Drug-class summary (all)")
    _save(matrices["class_core"], CLASS_SUMMARY_CORE_CSV, "Drug-class summary (core)")

    print(
        "\nDone -- feature matrices built directly from existing AMRFinderPlus outputs "
        "(no Docker, no AMRFinderPlus re-run). The main matrix "
        f"({FEATURE_MATRIX_CSV.name}) is one row per (genome, antibiotic) with a 0/1 "
        "column per AMR gene, plus the actual AMR gene nucleotide sequence "
        "(amr_gene_sequence) for the classifier to learn from. Ready for training "
        "(features -> Resistant/Susceptible) or grouping by genome_cluster_id for "
        "strain-level analysis."
    )


if __name__ == "__main__":
    main()