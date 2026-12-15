"""Step 5: Memory-safe slow-mover ITF hunt (Pass 1: TNO/Centaur <=8.5"/hr 2015-2026; Pass 2: Outer 5-25"/hr 2022-2026)."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.heliolinc import attribute_stage_b, link_window_stage_a
from tno_hunt.mpc_data import CACHE_DIR, load_obscodes
from tno_hunt.orbit import build_or_load_de440_splines, observer_states
from tno_hunt.vetting import (
    check_mpcorb_local,
    export_mpc_bundle,
    load_mpcorb_df,
    query_mpchecker,
    query_skybot,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
CAND_DIR = OUT_DIR / "candidates"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CAND_DIR.mkdir(parents=True, exist_ok=True)

_G_TRK = None
_G_OBS_BY_TRK = None
_G_OBSCODES = None


def _init_worker(slice_trk_path: str, slice_obs_path: str, obscodes_path: str) -> None:
    global _G_TRK, _G_OBS_BY_TRK, _G_OBSCODES
    build_or_load_de440_splines()
    _G_OBSCODES = load_obscodes(Path(obscodes_path))
    _G_TRK = pd.read_pickle(slice_trk_path)
    tdb_all, rh_all, _, _, _ = observer_states(
        _G_TRK["t_mean_mjd"].to_numpy(dtype=np.float64),
        _G_TRK["obs_code"].to_numpy(dtype=str),
        _G_OBSCODES,
    )
    _G_TRK["_tdb"] = tdb_all
    _G_TRK["_rhx"] = rh_all[:, 0]
    _G_TRK["_rhy"] = rh_all[:, 1]
    _G_TRK["_rhz"] = rh_all[:, 2]
    obs = pd.read_pickle(slice_obs_path)
    _G_OBS_BY_TRK = {int(tid): g.copy() for tid, g in obs.groupby("trk_id")}


def _process_window(job: tuple[float, float, str]) -> tuple[float, int, list[dict]]:
    w_lo, w_hi, mode = job
    sub = _G_TRK[(_G_TRK["t_mean_mjd"] >= w_lo) & (_G_TRK["t_mean_mjd"] <= w_hi)]
    if len(sub) < 2:
        return w_lo, 0, []
    stage_a = link_window_stage_a(sub, _G_OBS_BY_TRK, _G_OBSCODES, mode=mode)
    out = []
    obs_cache: dict = {}
    for lk in stage_a:
        res_b = attribute_stage_b(lk, _G_TRK, _G_OBS_BY_TRK, _G_OBSCODES, obs_state_cache=obs_cache)
        for cand in res_b:
            out.append({k: v for k, v in cand.items() if k != "obs_df"})
    return w_lo, len(stage_a), out


def _run_pass(
    trk_slice: pd.DataFrame,
    obs_slice: pd.DataFrame,
    mode: str,
    mjd_start: int,
    mjd_end: int,
    tag: str,
    workers: int = 8,
) -> list[dict]:
    slice_trk_p = CACHE_DIR / f"_slice_{tag}_trk.pkl"
    slice_obs_p = CACHE_DIR / f"_slice_{tag}_obs.pkl"
    trk_slice.to_pickle(slice_trk_p)
    obs_slice.to_pickle(slice_obs_p)

    jobs = [(float(w), float(w + 100.0), mode) for w in range(mjd_start, mjd_end, 50)]
    print(f"[{tag}] {len(trk_slice):,} tracklets, {len(obs_slice):,} obs, {len(jobs)} windows across {workers} workers...", flush=True)

    raw_cands: list[dict] = []
    with cf.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(slice_trk_p), str(slice_obs_p), str(CACHE_DIR / "ObsCodes.html")),
    ) as ex:
        futs = [ex.submit(_process_window, jb) for jb in jobs]
        for k, fut in enumerate(cf.as_completed(futs), 1):
            w_lo, n_sa, res_list = fut.result()
            raw_cands.extend(res_list)
            if k % 5 == 0 or len(res_list) > 0 or k == len(jobs):
                print(f"  [{tag}] {k}/{len(jobs)} (last MJD {w_lo:.0f}, StageA={n_sa}, hits+={len(res_list)}), total raw multi-opp={len(raw_cands)}", flush=True)
    return raw_cands


def _vet_and_dedup(raw_cands: list[dict], obs_by_trk: dict[int, pd.DataFrame], mpcorb_df: pd.DataFrame, obscodes: dict) -> tuple[list[dict], list[dict]]:
    raw_cands.sort(key=lambda d: (d["n_oppositions"], d["n_tracklets"], -d["rms_arcsec"]), reverse=True)
    dedup: list[dict] = []
    used_sets: list[set[int]] = []
    for c in raw_cands:
        s = set(c["trk_ids"])
        if any(len(s & u) >= 2 for u in used_sets):
            continue
        used_sets.append(s)
        c["obs_df"] = pd.concat([obs_by_trk[tid] for tid in c["trk_ids"]], ignore_index=True).sort_values("mjd_utc")
        dedup.append(c)

    novel_cands, known_cands = [], []
    for c in dedup:
        mpcorb_hits = check_mpcorb_local(c["elements"], c["obs_df"], mpcorb_df, obscodes)
        c["mpcorb_hits"] = mpcorb_hits
        if mpcorb_hits and mpcorb_hits[0]["sep_arcsec"] < 600.0:
            c["novelty"] = f"KNOWN_MPCORB:{mpcorb_hits[0]['desig']}"
            known_cands.append(c)
            continue

        # Representative observations across distinct oppositions
        obs_sorted = c["obs_df"].sort_values("mjd_utc")
        rep_rows = [obs_sorted.iloc[0]]
        for _, rr in obs_sorted.iterrows():
            if rr["mjd_utc"] - rep_rows[-1]["mjd_utc"] > 150.0:
                rep_rows.append(rr)
                if len(rep_rows) >= 3:
                    break

        mp_close_all, sb_close_all = [], []
        mp_checks, sb_checks = [], []
        for rep in rep_rows:
            try:
                mp_res = query_mpchecker(float(rep["ra_deg"]), float(rep["dec_deg"]), float(rep["mjd_utc"]), str(rep["obs_code"]))
                mp_checks.append({"mjd": float(rep["mjd_utc"]), "no_known": mp_res["no_known_objects"], "close": mp_res["close_hits_60arcsec"]})
                mp_close_all.extend(mp_res["close_hits_60arcsec"])
            except Exception as exc:
                mp_checks.append({"mjd": float(rep["mjd_utc"]), "err": repr(exc)})
            try:
                sb_res = query_skybot(float(rep["ra_deg"]), float(rep["dec_deg"]), float(rep["mjd_utc"]), str(rep["obs_code"]))
                sb_checks.append({"mjd": float(rep["mjd_utc"]), "n_cone": sb_res["n_hits_cone"], "close": sb_res["close_hits_60arcsec"]})
                sb_close_all.extend(sb_res["close_hits_60arcsec"])
            except Exception as exc:
                sb_checks.append({"mjd": float(rep["mjd_utc"]), "err": repr(exc)})

        c["mpchecker_checks"] = mp_checks
        c["skybot_checks"] = sb_checks
        if mp_close_all or sb_close_all:
            c["novelty"] = "KNOWN_LIVE_MATCH"
            known_cands.append(c)
        else:
            c["novelty"] = "NOVEL_CANDIDATE"
            novel_cands.append(c)

    return novel_cands, known_cands


def main() -> None:
    t0 = time.time()
    build_or_load_de440_splines()
    obscodes = load_obscodes(CACHE_DIR / "ObsCodes.html")
    trk_all = pd.read_csv(CACHE_DIR / "itf_tracklets.csv.gz")
    obs_all = pd.read_csv(CACHE_DIR / "itf_slow_obs.csv.gz")
    mpcorb_df = load_mpcorb_df(CACHE_DIR / "MPCORB.DAT.gz", CACHE_DIR)

    # Pass 1: TNO/Centaur sweep (<= 8.5 "/hr, 2015-2026 -> MJD 57023..61389)
    tno_trk = trk_all[(trk_all["rate_arcsec_hr"] <= 8.5) & (trk_all["year"].between(2015, 2026))].copy()
    tno_ids = set(tno_trk["trk_id"].astype(int))
    tno_obs = obs_all[obs_all["trk_id"].isin(tno_ids)].copy()
    obs_by_trk_tno = {int(tid): g.copy() for tid, g in tno_obs.groupby("trk_id")}

    raw_tno = _run_pass(tno_trk, tno_obs, mode="tno", mjd_start=57020, mjd_end=61350, tag="tno_15_26", workers=8)
    novel_cands, known_cands = _vet_and_dedup(raw_tno, obs_by_trk_tno, mpcorb_df, obscodes)
    print(f"[Pass 1 TNO/Centaur] raw={len(raw_tno)}, known={len(known_cands)}, NOVEL={len(novel_cands)}", flush=True)

    # Pass 2 if < 3 novel candidates: Trojan/Hilda/outer-belt sweep (5.0..25.0 "/hr, 2022-2026 -> MJD 59580..61389)
    raw_outer = []
    if len(novel_cands) < 3:
        out_trk = trk_all[(trk_all["rate_arcsec_hr"] >= 5.0) & (trk_all["rate_arcsec_hr"] <= 25.0) & (trk_all["year"].between(2022, 2026))].copy()
        out_ids = set(out_trk["trk_id"].astype(int))
        out_obs = obs_all[obs_all["trk_id"].isin(out_ids)].copy()
        obs_by_trk_out = {int(tid): g.copy() for tid, g in out_obs.groupby("trk_id")}

        raw_outer = _run_pass(out_trk, out_obs, mode="outer", mjd_start=59580, mjd_end=61350, tag="outer_22_26", workers=8)
        nov2, kn2 = _vet_and_dedup(raw_outer, obs_by_trk_out, mpcorb_df, obscodes)
        print(f"[Pass 2 Outer/Trojan] raw={len(raw_outer)}, known={len(kn2)}, NOVEL={len(nov2)}", flush=True)
        novel_cands.extend(nov2)
        known_cands.extend(kn2)

    novel_cands.sort(key=lambda d: (d["n_oppositions"], d["n_tracklets"], -d["rms_arcsec"]), reverse=True)
    for i, c in enumerate(novel_cands, 1):
        export_mpc_bundle(c, CAND_DIR, f"CAND_{i:03d}")

    summary_rows = [{k: v for k, v in c.items() if k != "obs_df"} for c in novel_cands]
    out_obj = {
        "runtime_s": round(time.time() - t0, 1),
        "n_raw_tno": len(raw_tno),
        "n_raw_outer": len(raw_outer),
        "n_known_matched": len(known_cands),
        "n_novel_candidates": len(novel_cands),
        "novel_candidates": summary_rows,
    }
    (OUT_DIR / "itf_candidates.json").write_text(json.dumps(out_obj, indent=2, default=str))
    print(f"\nHunt finished in {time.time() - t0:.1f}s -> {len(novel_cands)} NOVEL candidates saved to outputs/itf_candidates.json")


if __name__ == "__main__":
    main()
