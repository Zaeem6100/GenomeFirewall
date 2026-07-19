from pathlib import Path
import pandas as pd
from .AMRFINDER import build_feature_matrices

GENOME_ID = "562.96944"
TSV_PATH = Path(
    "/Users/zaeemasghar/Documents/AppRocket/hackthon/"
    "genome_firewall_data_ecoli/amrfinder_out/562.96944_amrfinder.tsv"
)


def main():
    if not TSV_PATH.exists():
        raise FileNotFoundError(f"{TSV_PATH} not found -- check the path above.")

    # Fake a one-row "run log" DataFrame, exactly the shape build_feature_matrices()
    # expects from the real batch run (status + out_path columns).
    run_log_df = pd.DataFrame([{
        "genome_id": GENOME_ID,
        "status": "ok",
        "out_path": str(TSV_PATH),
    }])

    matrices = build_feature_matrices(run_log_df)

    print(f"\n=== matrices ===")
    print(f"Found {len(matrices)} matrix DataFrame(s): {list(matrices.keys())}")
    for name, df in matrices.items():
        print(f"\n=== {name} ===")
        print(df.shape)
        if not df.empty:
            print(df.to_dict(orient="records"))


if __name__ == "__main__":
    main()