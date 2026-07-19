import bvbrc as bv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

os.makedirs("./data/GenomeSeq", exist_ok=True)

# get matching genome IDs from BV-BRC directly

amr_client = bv.GenomeAmrClient()

antibiotics = ["ciprofloxacin", "gentamicin", "ceftazidime", "ampicillin", "cefotaxime"]

amr_response = amr_client.search(
    amr_client.taxon_id == 562,  # Escherichia coli
    amr_client.antibiotic.isin(antibiotics),
    select=[amr_client.genome_id],
    limit="max",
    return_format=bv.ReturnFormat.JSON,
)

amr_records = amr_response.json()
genome_ids = list({record["genome_id"] for record in amr_records})

print(f"Found {len(genome_ids)} unique genomes matching filters")

# download the FASTA sequence for each unique genome

def download_genome(genome_id):
    seq_client = bv.GenomeSequenceClient()

    try:
        response = seq_client.search(
            genome_id=genome_id,
            return_format=bv.ReturnFormat.DNA_FASTA,
            timeout=30,
        )
    except Exception as e:
        return genome_id, False, f"Request error: {e}"

    if response.status_code != 200:
        return genome_id, False, f"HTTP {response.status_code}"

    if not response.text.strip():
        return genome_id, False, "Empty response"

    safe_id = genome_id.replace(".", "_")
    with open(f"./data/GenomeSeq/{safe_id}.fna", "w") as f:
        f.write(response.text)

    return genome_id, True, None


failed = []

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(download_genome, gid): gid for gid in genome_ids}

    for future in as_completed(futures):
        genome_id, success, error = future.result()
        if success:
            print(f"Done: {genome_id}")
        else:
            print(f"Failed: {genome_id} — {error}")
            failed.append(genome_id)

print(f"\n{len(failed)} failed: {failed}")