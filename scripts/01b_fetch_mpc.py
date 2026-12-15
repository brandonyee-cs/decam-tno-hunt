"""Step 1: Fetch and parse MPC ITF, MPCORB, and ObsCodes, and report distributions."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.mpc_data import CACHE_DIR, download_mpc_files, parse_itf


def main() -> None:
    print("Downloading/verifying MPC master files...", flush=True)
    paths = download_mpc_files(CACHE_DIR)
    for k, p in paths.items():
        print(f"  {k}: {p.stat().st_size:,} bytes", flush=True)

    print("Parsing itf.txt.gz (this takes ~15-30s)...", flush=True)
    trk_df, obs_df, stats = parse_itf(cache_dir=CACHE_DIR, max_slow_rate=30.0)
    print("Parse stats:", stats)

    print("\nRate buckets:")
    print(f"  < 8 \"/hr (TNO/Centaur):   {(trk_df['rate_arcsec_hr'] < 8).sum():,}")
    print(f"  8-22 \"/hr (Trojan/Hilda): {((trk_df['rate_arcsec_hr'] >= 8) & (trk_df['rate_arcsec_hr'] < 22)).sum():,}")
    print(f"  22-35 \"/hr (outer MBA):   {((trk_df['rate_arcsec_hr'] >= 22) & (trk_df['rate_arcsec_hr'] < 35)).sum():,}")
    print(f"  >= 35 \"/hr (MBA/NEO):     {(trk_df['rate_arcsec_hr'] >= 35).sum():,}")

    slow = trk_df[trk_df["rate_arcsec_hr"] <= 25.0]
    print(f"\nSlow tracklets (<= 25 \"/hr): {len(slow):,} ({len(obs_df):,} obs <= 30 \"/hr)")
    print("\nTop 15 observatories (<= 25 \"/hr):")
    print(slow["obs_code"].value_counts().head(15).to_string())

    print("\nCounts by year (2015-2026, <= 25 \"/hr):")
    yr_counts = slow[slow["year"].between(2015, 2026)]["year"].value_counts().sort_index()
    print(yr_counts.to_string())


if __name__ == "__main__":
    main()
