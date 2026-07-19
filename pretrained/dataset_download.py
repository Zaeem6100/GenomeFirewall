"""
Genome Firewall — Data Acquisition Pipeline
=============================================

Pulls, for Escherichia coli (taxon_id 562), laboratory-confirmed AMR
phenotypes for a chosen antibiotic panel from BV-BRC, downloads the
matching quality-checked genome FASTA files from the BV-BRC FTP site,
and produces a single merged CSV that is the input to Module 01
(Genome Reader -> AMRFinderPlus) and Module 02 (Predictor).

Data source: BV-BRC (https://www.bv-brc.org), Data API docs:
https://www.bv-brc.org/api/doc/  |  FTP docs:
https://www.bv-brc.org/docs/quick_references/ftp.html

Requirements:
    pip install requests pandas tqdm --break-system-packages

Optional (for the de-duplication / genetic-similarity clustering step):
    Mash (https://github.com/marbl/Mash) installed and on PATH.

This is a plain script, not a CLI tool -- all settings are edited directly
in the CONFIG section below, then you just run:

    python genome_firewall_data_pipeline.py
"""

import concurrent.futures as cf
import subprocess
import time
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG -- edit these values directly, no command-line flags needed
# ---------------------------------------------------------------------------

TAXON_ID = 562  # NCBI/BV-BRC taxon id for Escherichia coli
                # (https://www.bv-brc.org/view/Taxonomy/562)

ANTIBIOTICS = ["Ciprofloxacin", "Gentamicin", "ampicillin", "cefotaxime", "ceftazidime"]

OUT_DIR = Path("./genome_firewall_data_ecoli")
FASTA_DIR = OUT_DIR / "fasta"

LAB_EVIDENCE_ONLY = True          # exclude BV-BRC's own computationally predicted phenotypes
MAX_GENOMES_PER_ANTIBIOTIC = None  # e.g. 3000 to cap for a quick first pass, or None for all
SKIP_DOWNLOAD = False              # True = only build the label table, skip FASTA download
RUN_MASH = False                   # True = run Mash all-vs-all clustering if installed
MAX_WORKERS = 8                    # thread pool size for FASTA downloads

# Basic genome QC thresholds (see apply_quality_filter)
MAX_CONTIGS = 500
MIN_COMPLETENESS = 95.0
MAX_CONTAMINATION = 5.0

# ---------------------------------------------------------------------------
# BV-BRC endpoints
# ---------------------------------------------------------------------------

BVBRC_API = "https://www.bv-brc.org/api"
BVBRC_FTP_GENOME_BASE = "https://ftp.bv-brc.org/genomes"

# Page size per request. BV-BRC will cap very large single requests, so we
# paginate using the documented "Range" header rather than one giant pull.
PAGE_SIZE = 5000


# ---------------------------------------------------------------------------
# Step 1: Query genome_amr collection for lab-confirmed AMR phenotypes
# ---------------------------------------------------------------------------

def _rql_in(field: str, values: Iterable[str]) -> str:
    quoted = ",".join(f'"{v}"' for v in values)
    return f"in({field},({quoted}))"


def fetch_amr_phenotypes(
    antibiotics: List[str],
    taxon_id: int = TAXON_ID,
    lab_evidence_only: bool = True,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """
    Query BV-BRC's genome_amr collection for genome/antibiotic AMR phenotype
    records. Restricts to laboratory-measured evidence by default (the brief
    is explicit: use organizer-pinned, lab-measured results, not
    model/computationally predicted phenotypes).
    """
    # BV-BRC's antibiotic field is stored lowercase -- normalize regardless
    # of how the caller capitalized it (e.g. "Ciprofloxacin" -> "ciprofloxacin").
    antibiotics_norm = [a.strip().lower() for a in antibiotics]

    filters = [
        f"eq(taxon_id,{taxon_id})",
        _rql_in("antibiotic", antibiotics_norm),
    ]
    if lab_evidence_only:
        # BV-BRC's evidence field distinguishes 'Laboratory Method' /
        # 'AMR Panel' from 'Computational Method' (ML-predicted) phenotypes.
        filters.append('ne(evidence,"Computational Method")')

    rql = "and(" + ",".join(filters) + ")"

    fields = [
        "genome_id",
        "genome_name",
        "taxon_id",
        "antibiotic",
        "resistant_phenotype",
        "measurement",
        "measurement_sign",
        "measurement_value",
        "measurement_unit",
        "laboratory_typing_method",
        "laboratory_typing_platform",
        "testing_standard",
        "evidence",
        "source",
    ]

    records = []
    start = 0
    with tqdm(desc="Fetching AMR phenotype records", unit="rec") as pbar:
        while True:
            end = start + PAGE_SIZE - 1
            headers = {
                "accept": "application/json",
                "Range": f"items={start}-{end}",
            }
            url = f"{BVBRC_API}/genome_amr/?{rql}&select({','.join(fields)})"
            resp = requests.get(url, headers=headers, timeout=120)
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            records.extend(batch)
            pbar.update(len(batch))
            start += PAGE_SIZE
            if max_records and len(records) >= max_records:
                records = records[:max_records]
                break
            if len(batch) < PAGE_SIZE:
                break
            time.sleep(0.2)  # be polite to the API

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError(
            "No AMR phenotype records returned. Check antibiotic spelling "
            "(BV-BRC uses lowercase full names, e.g. 'ciprofloxacin', "
            "'gentamicin', 'ampicillin', 'cefotaxime', 'ceftazidime') and "
            "that the taxon_id is correct."
        )

    # Normalize label field to a clean Resistant / Susceptible / Intermediate
    df["resistant_phenotype"] = df["resistant_phenotype"].str.strip().str.title()
    df = df[df["resistant_phenotype"].isin(["Resistant", "Susceptible", "Intermediate"])]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: Pull genome quality metadata so we only keep quality-checked genomes
# ---------------------------------------------------------------------------

def _fetch_genome_quality_chunk(chunk: List[str], fields: List[str]) -> list:
    """
    Fetches genome quality metadata for one chunk of genome_ids via GET,
    automatically halving the chunk size and retrying if the server rejects
    the request (e.g. 414 Request-URI Too Large, or a 400 from some other
    length/formatting issue). Recurses down to single-genome requests in the
    worst case, so this always eventually succeeds or surfaces a real error.
    """
    if not chunk:
        return []

    rql = _rql_in("genome_id", chunk)
    url = f"{BVBRC_API}/genome/?{rql}&select({','.join(fields)})&limit({len(chunk)})"

    resp = requests.get(url, headers={"accept": "application/json"}, timeout=120)

    if resp.status_code in (400, 414) and len(chunk) > 1:
        mid = len(chunk) // 2
        return (
            _fetch_genome_quality_chunk(chunk[:mid], fields)
            + _fetch_genome_quality_chunk(chunk[mid:], fields)
        )

    resp.raise_for_status()
    return resp.json()


def fetch_genome_quality(genome_ids: List[str], chunk_size: int = 150) -> pd.DataFrame:
    """
    Pulls assembly/annotation quality fields from the `genome` collection so
    we can filter to genomes that pass basic QC before they ever reach
    Module 01. This satisfies the brief's "quality-checked FASTA" in-scope
    requirement.

    Uses a conservative default chunk size (150 genome_ids per request, which
    keeps the URL comfortably under typical server/proxy length limits) and
    automatically shrinks further on any 400/414 response.
    """
    fields = [
        "genome_id",
        "genome_name",
        "genome_status",
        "genome_quality",
        "contigs",
        "genome_length",
        "coarse_consistency",
        "fine_consistency",
        "checkm_completeness",
        "checkm_contamination",
        "chromosomes",
        "plasmids",
    ]

    records = []
    for i in tqdm(range(0, len(genome_ids), chunk_size), desc="Fetching genome quality metadata"):
        chunk = genome_ids[i : i + chunk_size]
        records.extend(_fetch_genome_quality_chunk(chunk, fields))
        time.sleep(0.2)

    return pd.DataFrame.from_records(records)


def apply_quality_filter(
    df: pd.DataFrame,
    max_contigs: int = 500,
    min_completeness: float = 95.0,
    max_contamination: float = 5.0,
) -> pd.DataFrame:
    """
    Basic, documented QC thresholds. Tune these and note the thresholds you
    used in your writeup -- the brief explicitly wants a "documented,
    repeatable path" from FASTA to features, and that includes your QC gate.
    """
    before = len(df)
    keep = pd.Series(True, index=df.index)

    if "contigs" in df:
        keep &= df["contigs"].fillna(1e9) <= max_contigs
    if "checkm_completeness" in df:
        # Missing completeness isn't necessarily disqualifying (not all
        # genomes have CheckM run) -- only filter when the value is present.
        has_val = df["checkm_completeness"].notna()
        keep &= ~has_val | (df["checkm_completeness"] >= min_completeness)
    if "checkm_contamination" in df:
        has_val = df["checkm_contamination"].notna()
        keep &= ~has_val | (df["checkm_contamination"] <= max_contamination)

    filtered = df[keep].reset_index(drop=True)
    print(f"Quality filter: kept {len(filtered)}/{before} genomes "
          f"(contigs<={max_contigs}, completeness>={min_completeness}, "
          f"contamination<={max_contamination})")
    return filtered


# ---------------------------------------------------------------------------
# Step 3: Download FASTA (nucleotide contigs) for each genome from FTP
# ---------------------------------------------------------------------------

def _download_one_fasta(genome_id: str, out_dir: Path, overwrite: bool = False) -> Optional[str]:
    out_path = out_dir / f"{genome_id}.fna"
    if out_path.exists() and not overwrite:
        return str(out_path)

    url = f"{BVBRC_FTP_GENOME_BASE}/{genome_id}/{genome_id}.fna"
    try:
        resp = requests.get(url, timeout=120)
        if resp.status_code != 200 or not resp.content:
            return None
        out_path.write_bytes(resp.content)
        return str(out_path)
    except requests.RequestException:
        return None


def download_fastas(
    genome_ids: List[str],
    out_dir: Path,
    max_workers: int = 8,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Downloads the assembled nucleotide FASTA (.fna) for each genome_id from
    the BV-BRC FTP mirror. Runs a small thread pool since this is a lot of
    small HTTP downloads. Returns a DataFrame mapping genome_id -> local path
    (None if the download failed, e.g. genome withdrawn/private).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(_download_one_fasta, gid, out_dir, overwrite): gid
            for gid in genome_ids
        }
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Downloading FASTA"):
            gid = futures[fut]
            results[gid] = fut.result()

    df = pd.DataFrame(
        [{"genome_id": gid, "fasta_path": path} for gid, path in results.items()]
    )
    n_failed = df["fasta_path"].isna().sum()
    if n_failed:
        print(f"WARNING: {n_failed}/{len(df)} genomes failed to download "
              f"(check network access to ftp.bv-brc.org, or the genome may "
              f"be withdrawn/restricted).")
    return df


# ---------------------------------------------------------------------------
# Step 4 (optional): Mash-based similarity clustering, for the required
# train/test de-duplication step in Module 02.
# ---------------------------------------------------------------------------

def build_mash_distance_matrix(fasta_paths: List[str], out_dir: Path, k: int = 21, sketch_size: int = 1000) -> Optional[Path]:
    """
    Sketches all genomes with Mash and computes all-vs-all distances. Requires
    `mash` on PATH (https://github.com/marbl/Mash). Returns the path to a TSV
    of pairwise distances (genome_A, genome_B, mash_distance, p_value,
    shared_hashes), or None if Mash isn't available.

    Use this distance matrix to greedily cluster genomes at a chosen distance
    threshold (e.g. <0.01 ~= same clone/near-identical), then keep only one
    representative per cluster in whichever of train/val/test it lands in --
    this is the "sequence-homology de-duplication" the brief requires so
    near-identical genomes don't leak across the split.
    """
    mash_bin = "mash"
    try:
        subprocess.run([mash_bin, "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Mash not found on PATH -- skipping similarity clustering step. "
              "Install from https://github.com/marbl/Mash to enable this.")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    sketch_path = out_dir / "genomes.msh"
    list_file = out_dir / "fasta_list.txt"
    list_file.write_text("\n".join(fasta_paths))

    subprocess.run(
        [mash_bin, "sketch", "-k", str(k), "-s", str(sketch_size),
         "-l", str(list_file), "-o", str(sketch_path.with_suffix(""))],
        check=True,
    )

    dist_path = out_dir / "mash_distances.tsv"
    with open(dist_path, "w") as f:
        subprocess.run(
            [mash_bin, "dist", str(sketch_path), str(sketch_path)],
            stdout=f, check=True,
        )

    print(f"Mash pairwise distances written to {dist_path}")
    return dist_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main():
    """
    Plain, edit-and-run pipeline -- all settings come from the CONFIG block
    at the top of this file (TAXON_ID, ANTIBIOTICS, OUT_DIR, etc). No
    command-line arguments are used.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: AMR phenotype labels
    print(f"\n=== Step 1: Fetching lab-confirmed AMR phenotypes for {ANTIBIOTICS} "
          f"(taxon_id={TAXON_ID}) ===")
    amr_df = fetch_amr_phenotypes(
        antibiotics=ANTIBIOTICS,
        taxon_id=TAXON_ID,
        lab_evidence_only=LAB_EVIDENCE_ONLY,
        max_records=MAX_GENOMES_PER_ANTIBIOTIC,
    )
    amr_csv = OUT_DIR / "amr_phenotypes_raw.csv"
    amr_df.to_csv(amr_csv, index=False)
    print(f"Saved {len(amr_df)} raw AMR phenotype records -> {amr_csv}")
    print(amr_df.groupby(["antibiotic", "resistant_phenotype"]).size())

    genome_ids = sorted(amr_df["genome_id"].unique().tolist())
    print(f"\nUnique genomes with at least one AMR label: {len(genome_ids)}")

    # Step 2: Quality metadata + filter
    print("\n=== Step 2: Fetching genome quality metadata ===")
    quality_df = fetch_genome_quality(genome_ids)
    quality_df = apply_quality_filter(
        quality_df,
        max_contigs=MAX_CONTIGS,
        min_completeness=MIN_COMPLETENESS,
        max_contamination=MAX_CONTAMINATION,
    )
    quality_csv = OUT_DIR / "genome_quality.csv"
    quality_df.to_csv(quality_csv, index=False)

    kept_ids = set(quality_df["genome_id"])
    amr_df = amr_df[amr_df["genome_id"].isin(kept_ids)].reset_index(drop=True)
    genome_ids = sorted(amr_df["genome_id"].unique().tolist())
    print(f"Genomes remaining after QC filter: {len(genome_ids)}")

    # Step 3: FASTA download
    fasta_map_df = pd.DataFrame({"genome_id": genome_ids, "fasta_path": None})
    if not SKIP_DOWNLOAD:
        print("\n=== Step 3: Downloading FASTA files from BV-BRC FTP ===")
        fasta_map_df = download_fastas(genome_ids, FASTA_DIR, max_workers=MAX_WORKERS)
    else:
        print("\n=== Step 3: Skipped (SKIP_DOWNLOAD=True) ===")

    # Step 4: Merge into final training table
    print("\n=== Merging into final dataset table ===")
    final_df = amr_df.merge(fasta_map_df, on="genome_id", how="left")
    final_df = final_df.merge(
        quality_df[["genome_id", "genome_name", "contigs", "genome_length",
                     "checkm_completeness", "checkm_contamination"]],
        on="genome_id", how="left", suffixes=("", "_qc"),
    )

    final_csv = OUT_DIR / "genome_firewall_dataset.csv"
    final_df.to_csv(final_csv, index=False)
    print(f"Final merged dataset -> {final_csv}")
    print(f"Rows: {len(final_df)} | Unique genomes: {final_df['genome_id'].nunique()}")

    missing_fasta = final_df["fasta_path"].isna().sum() if "fasta_path" in final_df else 0
    if missing_fasta:
        print(f"NOTE: {missing_fasta} rows have no local FASTA path (download failed or skipped). "
              f"Drop or re-attempt these before running AMRFinderPlus.")

    # Step 5 (optional): Mash clustering for de-duplication
    if RUN_MASH and not SKIP_DOWNLOAD:
        print("\n=== Step 5: Mash similarity clustering (de-duplication input) ===")
        valid_paths = [p for p in fasta_map_df["fasta_path"].dropna().tolist()]
        build_mash_distance_matrix(valid_paths, OUT_DIR / "mash")

    print("\nDone. Next steps:")
    print("  1. Run AMRFinderPlus on each FASTA in fasta_path (Module 01):")
    print("       amrfinder -n <genome_id>.fna -O Escherichia --plus -o <genome_id>_amrfinder.tsv")
    print("  2. Use genome_firewall_dataset.csv as your genome_id -> antibiotic -> label -> fasta_path table.")
    print("  3. Use the Mash distance matrix (if run) to cluster near-identical genomes before your train/test split.")


if __name__ == "__main__":
    main()