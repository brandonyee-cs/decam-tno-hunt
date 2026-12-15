"""Step 7: Pure-NumPy multi-night Main-Belt ITF seed linker (>30"/hr, 2019-2026) for auto-accepted MPC IDs."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.mpc_data import CACHE_DIR, OPTICAL_TYPES, load_obscodes, ymd_to_mjd
from tno_hunt.orbit import (
    GM_SUN,
    build_or_load_de440_splines,
    fit_orbit_2body,
    fit_orbit_nbody,
    helio_to_bary,
    kepler_propagate_vec,
    observer_states,
    predict_sky_2body,
    predict_sky_nbody,
    radec_to_unit_and_rate,
    sky_residuals_arcsec,
    state_to_ecliptic_elements,
    tracklet_to_helio_states,
)
from tno_hunt.vetting import (
    check_mpcorb_local,
    export_mpc_bundle,
    load_mpcorb_df,
    query_mpchecker,
    query_skybot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"
CAND_DIR = OUT_DIR / "candidates"
PLANETS_DIR = Path(r"C:\Users\brand\Documents\planets")
WAMO_URL = "https://data.minorplanetcenter.net/api/wamo"

# Worker globals (pure NumPy arrays + lightweight metadata dicts)
_G_TRK_ID: np.ndarray | None = None
_G_TRK_MJD: np.ndarray | None = None
_G_TRK_RA: np.ndarray | None = None
_G_TRK_DEC: np.ndarray | None = None
_G_TRK_VRA: np.ndarray | None = None
_G_TRK_VDEC: np.ndarray | None = None
_G_TRK_RATE: np.ndarray | None = None
_G_TRK_MAG: np.ndarray | None = None
_G_TRK_TDB: np.ndarray | None = None
_G_TRK_RH: np.ndarray | None = None
_G_TRK_NIGHT: np.ndarray | None = None
_G_TRK_GRPID: np.ndarray | None = None
_G_TRK_GRPN: np.ndarray | None = None
_G_TRK_CIDX: np.ndarray | None = None

_G_OBS_TIDS: np.ndarray | None = None
_G_OBS_MJD: np.ndarray | None = None
_G_OBS_RA: np.ndarray | None = None
_G_OBS_DEC: np.ndarray | None = None
_G_OBS_MAG: np.ndarray | None = None
_G_OBS_CIDX: np.ndarray | None = None

_G_CLUT: np.ndarray | None = None
_G_GRP_NAMES: list[tuple[str, str]] | None = None
_G_MULTI_GRP_MAP: dict[int, list[int]] | None = None
_G_OBSCODES: dict | None = None


def _estimate_H(mag: float, r_helio: float, delta_obs: float) -> float:
    if not (np.isfinite(mag) and r_helio > 0 and delta_obs > 0):
        return float("nan")
    return float(mag - 5.0 * math.log10(r_helio * delta_obs))


def _count_apparitions_by_237d(obs_mjds: np.ndarray) -> list[int]:
    """Count distinct nights per apparition using MPC's >237-day gap rule."""
    nights = np.unique(np.floor(obs_mjds).astype(np.int64))
    if len(nights) == 0:
        return []
    app_counts = [1]
    for prev_n, cur_n in zip(nights[:-1], nights[1:]):
        if int(cur_n - prev_n) > 237:
            app_counts.append(1)
        else:
            app_counts[-1] += 1
    return app_counts


def _passes_mpc_night_rule(app_counts: list[int]) -> bool:
    n_opp = len(app_counts)
    if n_opp < 2:
        return False
    if n_opp == 2:
        return max(app_counts) >= 3 and min(app_counts) >= 2
    if n_opp in (3, 4):
        return max(app_counts) >= 3
    return max(app_counts) >= 3 or sum(1 for c in app_counts if c >= 2) >= 2


def build_or_load_mba_cache(obscodes: dict) -> tuple[Path, Path, Path, dict]:
    """Build or load compact uncompressed NumPy MBA cache (20-65\"/hr, MJD 58484..61590)."""
    trk_npz = CACHE_DIR / "_slice_mba_trk.npz"
    obs_npz = CACHE_DIR / "_slice_mba_obs.npz"
    meta_pkl = CACHE_DIR / "_slice_mba_meta.pkl"

    if trk_npz.exists() and obs_npz.exists() and meta_pkl.exists():
        with open(meta_pkl, "rb") as f:
            meta = pickle.load(f)
        return trk_npz, obs_npz, meta_pkl, meta

    t0 = time.time()
    print("[Cache] Building pure-NumPy MBA slice (20-65\"/hr, 2019-2026)...", flush=True)
    trk_all = pd.read_csv(CACHE_DIR / "itf_tracklets.csv.gz")
    pool = trk_all[
        (trk_all["rate_arcsec_hr"] >= 20.0)
        & (trk_all["rate_arcsec_hr"] <= 65.0)
        & (trk_all["t_mean_mjd"] >= 58484.0)
        & (trk_all["t_mean_mjd"] <= 61590.0)
    ].sort_values("trk_id").reset_index(drop=True)
    del trk_all

    print(f"[Cache] Computing observer states for {len(pool):,} tracklets...", flush=True)
    tdb_all, rh_all, _, _, _ = observer_states(
        pool["t_mean_mjd"].to_numpy(dtype=np.float64),
        pool["obs_code"].to_numpy(dtype=str),
        obscodes,
    )

    nights = np.floor(pool["t_mean_mjd"].to_numpy(dtype=np.float64)).astype(np.int64)
    pool["_night"] = nights
    grp_codes, uniq_pairs = pd.MultiIndex.from_arrays(
        [pool["trksub"].astype(str), pool["obs_code"].astype(str)]
    ).factorize(sort=False)
    pool["_grp_id"] = grp_codes
    grp_names = [(str(ts), str(oc)) for ts, oc in uniq_pairs]
    grp_nights = pool.groupby("_grp_id")["_night"].transform("nunique").to_numpy(dtype=np.int32)

    uniq_codes, trk_cidx = np.unique(pool["obs_code"].to_numpy(dtype=str), return_inverse=True)
    code_to_idx = {str(c): i for i, c in enumerate(uniq_codes)}

    # Group tracklets by (trksub, obs_code) to build seeds and map streamed ITF observations
    grp_map_all: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    seeds: list[dict] = []
    multi_grp_map: dict[int, list[int]] = {}

    for gid, g in pool.groupby("_grp_id", sort=False):
        tids_g = g["trk_id"].to_numpy(dtype=np.int64)
        mjds_g = g["t_mean_mjd"].to_numpy(dtype=np.float64)
        rates_g = g["rate_arcsec_hr"].to_numpy(dtype=np.float64)
        pair = grp_names[int(gid)]
        for tid_v, m_v in zip(tids_g, mjds_g):
            grp_map_all[pair].append((int(tid_v), float(m_v)))
        if len(tids_g) >= 2:
            multi_grp_map[int(gid)] = [int(x) for x in tids_g]
        if len(tids_g) < 3:
            continue
        ord_idx = np.argsort(mjds_g)
        mjds_s = mjds_g[ord_idx]
        tids_s = tids_g[ord_idx]
        rates_s = rates_g[ord_idx]
        splits = np.flatnonzero(np.diff(mjds_s) > 237.0) + 1
        for chunk in np.split(np.arange(len(mjds_s)), splits):
            m_c = mjds_s[chunk]
            n_n = len(set(np.floor(m_c).astype(int)))
            if n_n < 3:
                continue
            span_d = float(m_c.max() - m_c.min())
            med_r = float(np.median(rates_s[chunk]))
            if 1.5 <= span_d <= 200.0 and med_r > 30.0:
                seeds.append({
                    "trksub": pair[0],
                    "obs_code": pair[1],
                    "grp_id": int(gid),
                    "trk_ids": [int(x) for x in tids_s[chunk]],
                    "n_nights": n_n,
                    "span_d": span_d,
                    "med_rate": med_r,
                })

    seeds.sort(key=lambda d: (d["med_rate"], -d["n_nights"], d["trksub"]))
    print(f"[Cache] Streaming itf.txt.gz for observations across {len(grp_map_all):,} groups and {len(seeds)} seeds...", flush=True)

    obs_tid_l: list[int] = []
    obs_mjd_l: list[float] = []
    obs_ra_l: list[float] = []
    obs_dec_l: list[float] = []
    obs_mag_l: list[float] = []
    obs_cidx_l: list[int] = []

    with gzip.open(CACHE_DIR / "itf.txt.gz", "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 80 or line[14] not in OPTICAL_TYPES:
                continue
            ts = line[5:12].strip()
            oc = line[77:80].strip()
            pair = (ts, oc)
            cand_trks = grp_map_all.get(pair)
            if cand_trks is None:
                continue
            try:
                yr = int(line[15:19])
                mo = int(line[20:22])
                dy = float(line[23:32])
                mjd = ymd_to_mjd(yr, mo, dy)
                if mjd < 58483.0 or mjd > 61591.0:
                    continue
                rh = int(line[32:34])
                rm = int(line[35:37])
                rs = float(line[38:44])
                ra_deg = (rh + rm / 60.0 + rs / 3600.0) * 15.0
                dsign = -1.0 if line[44] == "-" else 1.0
                dd = int(line[45:47])
                dm = int(line[48:50])
                ds = float(line[51:56])
                dec_deg = dsign * (dd + dm / 60.0 + ds / 3600.0)
                mag_s = line[65:70].strip()
                mag = float(mag_s) if mag_s else float("nan")
            except ValueError:
                continue

            best_tid = -1
            best_dt = 0.55
            for tid_c, tm_c in cand_trks:
                dt = abs(mjd - tm_c)
                if dt < best_dt:
                    best_dt = dt
                    best_tid = tid_c
            if best_tid >= 0:
                obs_tid_l.append(best_tid)
                obs_mjd_l.append(mjd)
                obs_ra_l.append(ra_deg)
                obs_dec_l.append(dec_deg)
                obs_mag_l.append(mag)
                obs_cidx_l.append(code_to_idx[oc])

    o_tid = np.array(obs_tid_l, dtype=np.int64)
    o_mjd = np.array(obs_mjd_l, dtype=np.float64)
    o_ra = np.array(obs_ra_l, dtype=np.float64)
    o_dec = np.array(obs_dec_l, dtype=np.float64)
    o_mag = np.array(obs_mag_l, dtype=np.float32)
    o_cidx = np.array(obs_cidx_l, dtype=np.int16)

    order = np.lexsort((o_mjd, o_tid))
    np.savez(
        obs_npz,
        trk_id=o_tid[order],
        mjd_utc=o_mjd[order],
        ra_deg=o_ra[order],
        dec_deg=o_dec[order],
        mag=o_mag[order],
        obs_code_idx=o_cidx[order],
    )
    np.savez(
        trk_npz,
        trk_id=pool["trk_id"].to_numpy(dtype=np.int64),
        t_mean_mjd=pool["t_mean_mjd"].to_numpy(dtype=np.float64),
        ra_deg=pool["ra_deg"].to_numpy(dtype=np.float64),
        dec_deg=pool["dec_deg"].to_numpy(dtype=np.float64),
        dra_cosdec_deg_d=pool["dra_cosdec_deg_d"].to_numpy(dtype=np.float64),
        ddec_deg_d=pool["ddec_deg_d"].to_numpy(dtype=np.float64),
        rate_arcsec_hr=pool["rate_arcsec_hr"].to_numpy(dtype=np.float64),
        mean_mag=pool["mean_mag"].to_numpy(dtype=np.float32),
        tdb=tdb_all.astype(np.float64),
        rh=rh_all.astype(np.float64),
        night=nights,
        grp_id=pool["_grp_id"].to_numpy(dtype=np.int64),
        grp_nights=grp_nights,
        obs_cidx=trk_cidx.astype(np.int16),
    )
    meta = {
        "obs_codes_lut": uniq_codes.astype("U8"),
        "grp_names": grp_names,
        "multi_grp_map": multi_grp_map,
        "seeds": seeds,
    }
    with open(meta_pkl, "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Cache] Saved {len(pool):,} trks & {len(o_tid):,} obs in {time.time()-t0:.1f}s.", flush=True)
    return trk_npz, obs_npz, meta_pkl, meta


def _init_worker(trk_npz: str, obs_npz: str, meta_pkl: str, obscodes_path: str) -> None:
    global _G_TRK_ID, _G_TRK_MJD, _G_TRK_RA, _G_TRK_DEC, _G_TRK_VRA, _G_TRK_VDEC
    global _G_TRK_RATE, _G_TRK_MAG, _G_TRK_TDB, _G_TRK_RH, _G_TRK_NIGHT, _G_TRK_GRPID, _G_TRK_GRPN, _G_TRK_CIDX
    global _G_OBS_TIDS, _G_OBS_MJD, _G_OBS_RA, _G_OBS_DEC, _G_OBS_MAG, _G_OBS_CIDX
    global _G_CLUT, _G_GRP_NAMES, _G_MULTI_GRP_MAP, _G_OBSCODES

    build_or_load_de440_splines()
    _G_OBSCODES = load_obscodes(Path(obscodes_path))
    with np.load(trk_npz, allow_pickle=False) as zt:
        _G_TRK_ID = zt["trk_id"]
        _G_TRK_MJD = zt["t_mean_mjd"]
        _G_TRK_RA = zt["ra_deg"]
        _G_TRK_DEC = zt["dec_deg"]
        _G_TRK_VRA = zt["dra_cosdec_deg_d"]
        _G_TRK_VDEC = zt["ddec_deg_d"]
        _G_TRK_RATE = zt["rate_arcsec_hr"]
        _G_TRK_MAG = zt["mean_mag"]
        _G_TRK_TDB = zt["tdb"]
        _G_TRK_RH = zt["rh"]
        _G_TRK_NIGHT = zt["night"]
        _G_TRK_GRPID = zt["grp_id"]
        _G_TRK_GRPN = zt["grp_nights"]
        _G_TRK_CIDX = zt["obs_cidx"]

    with np.load(obs_npz, allow_pickle=False) as zo:
        _G_OBS_TIDS = zo["trk_id"]
        _G_OBS_MJD = zo["mjd_utc"]
        _G_OBS_RA = zo["ra_deg"]
        _G_OBS_DEC = zo["dec_deg"]
        _G_OBS_MAG = zo["mag"]
        _G_OBS_CIDX = zo["obs_code_idx"]

    with open(meta_pkl, "rb") as f:
        meta = pickle.load(f)
    _G_CLUT = meta["obs_codes_lut"]
    _G_GRP_NAMES = meta["grp_names"]
    _G_MULTI_GRP_MAP = meta["multi_grp_map"]


def _get_obs_slice(tid: int) -> tuple[int, int]:
    lo = int(np.searchsorted(_G_OBS_TIDS, tid, side="left"))
    hi = int(np.searchsorted(_G_OBS_TIDS, tid, side="right"))
    return lo, hi


def _gather_obs(tids: list[int], cache: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parts = []
    for tid in tids:
        cached = cache.get(tid)
        if cached is None:
            lo, hi = _get_obs_slice(tid)
            t_tr, rh_tr, _, rb_tr, _ = observer_states(
                _G_OBS_MJD[lo:hi],
                _G_CLUT[_G_OBS_CIDX[lo:hi]],
                _G_OBSCODES,
            )
            cached = (t_tr, rh_tr, rb_tr, _G_OBS_RA[lo:hi], _G_OBS_DEC[lo:hi])
            cache[tid] = cached
        parts.append(cached)
    return (
        np.concatenate([p[0] for p in parts]),
        np.vstack([p[1] for p in parts]),
        np.vstack([p[2] for p in parts]),
        np.concatenate([p[3] for p in parts]),
        np.concatenate([p[4] for p in parts]),
    )


def _range_pinned_fit(
    obs_tdb: np.ndarray,
    obs_ra: np.ndarray,
    obs_dec: np.ndarray,
    obs_rh: np.ndarray,
    r_init: np.ndarray,
    v_init: np.ndarray,
    t_ref: float,
    r_tgt: float,
) -> dict | None:
    v_scale = 100.0
    x0 = np.concatenate([r_init, v_init * v_scale])

    def fun(x: np.ndarray) -> np.ndarray:
        r0 = x[:3]
        v0 = x[3:] / v_scale
        ra_p, dec_p = predict_sky_2body(r0, v0, t_ref, obs_tdb, obs_rh)
        rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
        rn = float(np.linalg.norm(r0))
        v2 = float(np.dot(v0, v0))
        v_esc2 = 2.0 * GM_SUN / max(rn, 0.2)
        extras = [
            (rn - r_tgt) * 15.0,
            max(0.0, (v2 / v_esc2) - 0.92) * 50.0,
            max(0.0, 1.1 - rn) * 50.0,
        ]
        return np.append(np.concatenate([rx, ry]), extras)

    try:
        res = least_squares(fun, x0, method="lm", max_nfev=25, xtol=1e-8, ftol=1e-8)
    except Exception:
        return None
    rf = res.x[:3]
    vf = res.x[3:] / v_scale
    ra_p, dec_p = predict_sky_2body(rf, vf, t_ref, obs_tdb, obs_rh)
    rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
    rms = float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
    if not np.isfinite(rms) or rms > 0.9:
        return None
    el = state_to_ecliptic_elements(rf, vf, t_ref)
    if el["e"] >= 0.55 or el["q"] <= 1.05:
        return None
    return {"r_helio": rf, "v_helio": vf, "rms": rms, "elements": el}


def _passes_night_tilt(nf: dict, tids: list[int], obs_cache: dict, max_tilt_arcsec: float = 0.30) -> bool:
    t_tr, _, rb_tr, ra_tr, dec_tr = _gather_obs(tids, obs_cache)
    ra_p, dec_p = predict_sky_nbody(nf["r_bary_vec"], nf["v_bary_vec"], float(nf["t_ref"]), t_tr, rb_tr)
    rx, ry = sky_residuals_arcsec(ra_tr, dec_tr, ra_p, dec_p)
    mjds_all = np.concatenate([_G_OBS_MJD[lo:hi] for lo, hi in (_get_obs_slice(i) for i in tids)])
    nights = np.floor(mjds_all).astype(np.int64)
    for n in np.unique(nights):
        m = nights == n
        if int(np.sum(m)) >= 2:
            if math.hypot(float(np.mean(rx[m])), float(np.mean(ry[m]))) > max_tilt_arcsec:
                return False
    return True


def _process_seed(seed: dict) -> list[dict]:
    splines = build_or_load_de440_splines()
    obs_cache: dict = {}
    seed_ids = seed["trk_ids"]
    seed_pos = np.searchsorted(_G_TRK_ID, np.array(seed_ids, dtype=np.int64))
    seed_pos = seed_pos[np.argsort(_G_TRK_MJD[seed_pos])]

    t_seed, rh_seed, _, ra_seed, dec_seed = _gather_obs(seed_ids, obs_cache)
    if len(t_seed) < 4:
        return []
    t_ref = float(0.5 * (t_seed.min() + t_seed.max()))

    # Mid-seed tracklet state for HelioLinC algebraic inversion
    mid_i = int(seed_pos[len(seed_pos) // 2])
    tm = np.array([float(_G_TRK_TDB[mid_i])])
    rhm = _G_TRK_RH[mid_i : mid_i + 1]
    _, _, vh_m_arr, _, _ = observer_states(
        np.array([float(_G_TRK_MJD[mid_i])]),
        [str(_G_CLUT[_G_TRK_CIDX[mid_i]])],
        _G_OBSCODES,
    )
    u_m, udot_m = radec_to_unit_and_rate(
        np.array([float(_G_TRK_RA[mid_i])]),
        np.array([float(_G_TRK_DEC[mid_i])]),
        np.array([float(_G_TRK_VRA[mid_i])]),
        np.array([float(_G_TRK_VDEC[mid_i])]),
    )

    def _inv_at_r(r0_au: float) -> tuple[np.ndarray, np.ndarray] | None:
        rv, vv, te, ok = tracklet_to_helio_states(tm, u_m, udot_m, rhm, vh_m_arr, r0_au, 0.0)
        if not ok[0]:
            return None
        r_ref, v_ref = kepler_propagate_vec(rv[0], vv[0], t_ref - float(te[0]))
        return r_ref[0], v_ref[0]

    # Nominal 2-body fit across MBA initial range trials
    nom_fit = None
    for rg in (2.5, 3.0, 2.0, 3.6, 1.6):
        st = _inv_at_r(rg)
        if st is None:
            continue
        try:
            fit = fit_orbit_2body(
                t_seed, ra_seed, dec_seed, rh_seed, st[0], st[1], t_ref,
                max_nfev=80, bound_prior=True, short_arc_prior=True,
            )
        except Exception:
            continue
        if nom_fit is None or fit["rms_arcsec"] < nom_fit["rms_arcsec"]:
            nom_fit = fit
        if fit["rms_arcsec"] <= 0.8 and fit["elements"]["e"] < 0.55 and fit["elements"]["q"] > 1.05:
            break

    if nom_fit is None or nom_fit["rms_arcsec"] > 1.0:
        return []

    r_nom_vec = nom_fit["r_helio_vec"]
    v_nom_vec = nom_fit["v_helio_vec"]
    r_nom = float(np.linalg.norm(r_nom_vec))

    # Range-pinned nonlinear LOV (17 factors)
    factors = [1.0, 0.97, 1.03, 0.94, 1.06, 0.90, 1.10, 0.86, 1.15, 0.82, 1.20, 0.77, 1.26, 0.72, 1.33, 0.66, 1.42]
    lov_helio: list[tuple[np.ndarray, np.ndarray]] = []
    for f in factors:
        r_tgt = r_nom * f
        if r_tgt < 1.25:
            continue
        st = _inv_at_r(r_tgt)
        if st is None:
            r_in = r_nom_vec * (r_tgt / max(r_nom, 1e-6))
            v_in = v_nom_vec
        else:
            r_in, v_in = st
        rf = _range_pinned_fit(t_seed, ra_seed, dec_seed, rh_seed, r_in, v_in, t_ref, r_tgt)
        if rf is not None:
            lov_helio.append((rf["r_helio"], rf["v_helio"]))

    if not lov_helio:
        el_n = nom_fit["elements"]
        if el_n["e"] < 0.55 and el_n["q"] > 1.05:
            lov_helio.append((r_nom_vec, v_nom_vec))
        else:
            return []

    seed_mags_raw = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in seed_ids)]).astype(np.float64)
    seed_mags = seed_mags_raw[np.isfinite(seed_mags_raw)]
    delta0 = max(0.3, r_nom - 1.0)
    H_seed = _estimate_H(float(np.median(seed_mags)), r_nom, delta0) if len(seed_mags) else float("nan")

    # Target pool mask (237d .. 1150d gap from seed)
    dt_opp = np.abs(_G_TRK_MJD - t_ref)
    pool_mask = (dt_opp >= 237.0) & (dt_opp <= 1150.0) & (~np.isin(_G_TRK_ID, seed_ids))
    pool_idx = np.flatnonzero(pool_mask)
    if len(pool_idx) == 0:
        return []

    t_min_sp = float(splines["sun"]["pos"].x[0]) + 1.0
    t_max_sp = float(splines["sun"]["pos"].x[-1]) - 1.0
    o_t = _G_TRK_MJD[pool_idx]
    t_min_o = max(t_min_sp, float(o_t.min()) - 4.0)
    t_max_o = min(t_max_sp, float(o_t.max()) + 4.0)
    t_grid_tdb = np.clip(np.arange(t_min_o, t_max_o + 8.0, 8.0, dtype=np.float64), t_min_sp, t_max_sp)
    earth_helio_grid = splines["earth_obs"]["pos"](t_grid_tdb) - splines["sun"]["pos"](t_grid_tdb)

    o_ra = _G_TRK_RA[pool_idx]
    o_dec = _G_TRK_DEC[pool_idx]
    o_u = np.stack([
        np.cos(np.radians(o_dec)) * np.cos(np.radians(o_ra)),
        np.cos(np.radians(o_dec)) * np.sin(np.radians(o_ra)),
        np.sin(np.radians(o_dec)),
    ], axis=-1)

    min_ang = np.full(len(pool_idx), 999.0, dtype=np.float64)
    best_lov = np.zeros(len(pool_idx), dtype=int)
    for idx_s, (rh_s, vh_s) in enumerate(lov_helio):
        try:
            r_rep = np.broadcast_to(rh_s, (len(t_grid_tdb), 3))
            v_rep = np.broadcast_to(vh_s, (len(t_grid_tdb), 3))
            pos_g, _ = kepler_propagate_vec(r_rep, v_rep, t_grid_tdb - t_ref)
            vec_g = pos_g - earth_helio_grid
            dist_g = np.linalg.norm(vec_g, axis=1)
            ra_g = np.degrees(np.arctan2(vec_g[:, 1], vec_g[:, 0])) % 360.0
            dec_g = np.degrees(np.arcsin(np.clip(vec_g[:, 2] / dist_g, -1.0, 1.0)))
            ux = np.interp(o_t, t_grid_tdb, np.cos(np.radians(dec_g)) * np.cos(np.radians(ra_g)))
            uy = np.interp(o_t, t_grid_tdb, np.cos(np.radians(dec_g)) * np.sin(np.radians(ra_g)))
            uz = np.interp(o_t, t_grid_tdb, np.sin(np.radians(dec_g)))
            ug = np.stack([ux, uy, uz], axis=-1)
            ug /= np.maximum(np.linalg.norm(ug, axis=1, keepdims=True), 1e-12)
            dots = np.clip(np.einsum("ij,ij->i", o_u, ug), -1.0, 1.0)
            ang_deg = np.degrees(np.arccos(dots))
            better = ang_deg < min_ang
            best_lov[better] = idx_s
            min_ang[better] = ang_deg[better]
        except Exception:
            continue

    in_cone = min_ang <= 5.0
    if not np.any(in_cone):
        return []
    cand_local = np.flatnonzero(in_cone)
    cand_gidx = pool_idx[cand_local]
    cand_lov = best_lov[cand_local]
    cand_ang = min_ang[cand_local]

    in_tube = min_ang <= 7.0
    tube_gidx = pool_idx[in_tube]

    # Motion vector check (dv_sky <= 3.5 "/hr) + H consistency (<= 2.2 mag)
    c_tdb = _G_TRK_TDB[cand_gidx]
    c_rh = _G_TRK_RH[cand_gidx]
    c_tdb_plus = c_tdb + 0.05
    d_earth = (
        (splines["earth_obs"]["pos"](c_tdb_plus) - splines["sun"]["pos"](c_tdb_plus))
        - (splines["earth_obs"]["pos"](c_tdb) - splines["sun"]["pos"](c_tdb))
    )
    c_rh_plus = c_rh + d_earth
    dv_sky = np.full(len(cand_gidx), 999.0, dtype=np.float64)
    obs_vra = _G_TRK_VRA[cand_gidx] * 3600.0 / 24.0
    obs_vdec = _G_TRK_VDEC[cand_gidx] * 3600.0 / 24.0

    for idx_s in np.unique(cand_lov):
        m = cand_lov == idx_s
        rh_s, vh_s = lov_helio[int(idx_s)]
        ra_p0, dec_p0 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb[m], c_rh[m])
        ra_p1, dec_p1 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb_plus[m], c_rh_plus[m])
        pred_vra = (((ra_p1 - ra_p0 + 180.0) % 360.0) - 180.0) / 0.05 * np.cos(np.radians(dec_p0)) * 3600.0 / 24.0
        pred_vdec = (dec_p1 - dec_p0) / 0.05 * 3600.0 / 24.0
        dv_sky[m] = np.hypot(obs_vra[m] - pred_vra, obs_vdec[m] - pred_vdec)

    keep = dv_sky <= 3.5
    if np.isfinite(H_seed):
        c_mags = _G_TRK_MAG[cand_gidx].astype(np.float64)
        for ii, mg in enumerate(c_mags):
            if np.isfinite(mg):
                H_c = _estimate_H(float(mg), r_nom, delta0)
                if np.isfinite(H_c) and abs(H_c - H_seed) > 2.2:
                    keep[ii] = False

    if not np.any(keep):
        return []
    cand_gidx = cand_gidx[keep]
    cand_lov = cand_lov[keep]
    cand_ang = cand_ang[keep]

    # Prioritize multi-night opp-2 groups and keep top 20
    is_multi = (_G_TRK_GRPN[cand_gidx] >= 2).astype(int)
    ord_c = np.lexsort((cand_ang, -is_multi))[:20]
    cand_gidx = cand_gidx[ord_c]
    cand_lov = cand_lov[ord_c]

    tube_tdb = _G_TRK_TDB[tube_gidx]
    tube_rh = _G_TRK_RH[tube_gidx]
    tube_ra = _G_TRK_RA[tube_gidx]
    tube_dec = _G_TRK_DEC[tube_gidx]
    tube_tids = _G_TRK_ID[tube_gidx]
    tube_mjds = _G_TRK_MJD[tube_gidx]
    tube_nights = _G_TRK_NIGHT[tube_gidx]
    tube_mags = _G_TRK_MAG[tube_gidx].astype(np.float64)

    def _fit_2body(tids: list[int], s_rh: np.ndarray, s_vh: np.ndarray, max_nfev: int) -> dict | None:
        t_tr, rh_tr, _, ra_tr, dec_tr = _gather_obs(tids, obs_cache)
        try:
            return fit_orbit_2body(
                t_tr, ra_tr, dec_tr, rh_tr, s_rh, s_vh, t_ref,
                max_nfev=max_nfev, bound_prior=True, short_arc_prior=False,
            )
        except Exception:
            return None

    def _fit_nbody(tids: list[int], s_rh: np.ndarray, s_vh: np.ndarray, max_nfev: int = 25) -> dict | None:
        t_tr, _, rb_tr, ra_tr, dec_tr = _gather_obs(tids, obs_cache)
        s_rb, s_vb = helio_to_bary(s_rh, s_vh, t_ref)
        try:
            return fit_orbit_nbody(t_tr, ra_tr, dec_tr, rb_tr, s_rb, s_vb, t_ref, max_nfev=max_nfev)
        except Exception:
            return None

    def _fit_nbody_bary(tids: list[int], s_rb: np.ndarray, s_vb: np.ndarray, max_nfev: int = 60) -> dict | None:
        t_tr, _, rb_tr, ra_tr, dec_tr = _gather_obs(tids, obs_cache)
        try:
            return fit_orbit_nbody(t_tr, ra_tr, dec_tr, rb_tr, s_rb, s_vb, t_ref, max_nfev=max_nfev)
        except Exception:
            return None

    results: list[dict] = []
    tried_groups: set[tuple[int, int]] = set()
    n_nbody_calls = 0

    for g_idx, b_idx in zip(cand_gidx, cand_lov):
        if n_nbody_calls >= 8:
            break
        gi = int(g_idx)
        tid1 = int(_G_TRK_ID[gi])
        t1_mjd = float(_G_TRK_MJD[gi])
        grp_id1 = int(_G_TRK_GRPID[gi])
        grp_key = (grp_id1, int(round(t1_mjd / 180.0)))
        if grp_key in tried_groups:
            continue
        tried_groups.add(grp_key)

        sib_ids = []
        for stid in _G_MULTI_GRP_MAP.get(grp_id1, [tid1]):
            if stid == tid1 or stid in seed_ids:
                continue
            s_pos = int(np.searchsorted(_G_TRK_ID, stid))
            if abs(float(_G_TRK_MJD[s_pos]) - t1_mjd) <= 180.0:
                sib_ids.append(stid)

        opp2_init = list(dict.fromkeys([tid1] + sib_ids))
        tids_init = list(seed_ids) + opp2_init
        pf1 = _fit_2body(tids_init, lov_helio[int(b_idx)][0], lov_helio[int(b_idx)][1], max_nfev=30)
        if pf1 is None or pf1["rms_arcsec"] > 15.0 or pf1["elements"]["e"] >= 0.55 or pf1["elements"]["q"] <= 1.05:
            continue

        opp2_pos = np.searchsorted(_G_TRK_ID, np.array(opp2_init, dtype=np.int64))
        opp2_nights = set(int(x) for x in _G_TRK_NIGHT[opp2_pos])

        ra_l, dec_l = predict_sky_2body(pf1["r_helio_vec"], pf1["v_helio_vec"], t_ref, tube_tdb, tube_rh)
        rxl, ryl = sky_residuals_arcsec(tube_ra, tube_dec, ra_l, dec_l)
        seps = np.hypot(rxl, ryl)

        close_mask = (seps <= 900.0) & (np.abs(tube_mjds - t1_mjd) <= 180.0) & (~np.isin(tube_tids, opp2_init))
        close_idx = np.flatnonzero(close_mask)
        close_idx = close_idx[np.argsort(seps[close_idx])]

        trial_sets: list[list[int]] = []
        if len(opp2_nights) >= 2:
            trial_sets.append(tids_init)
        else:
            diff_n_idx = []
            for j in close_idx:
                nj = int(tube_nights[j])
                if nj not in opp2_nights:
                    if np.isfinite(H_seed) and np.isfinite(tube_mags[j]):
                        if abs(_estimate_H(float(tube_mags[j]), r_nom, delta0) - H_seed) > 2.2:
                            continue
                    diff_n_idx.append(j)
                    if len(diff_n_idx) >= 2:
                        break
            for j in diff_n_idx:
                trial_sets.append(tids_init + [int(tube_tids[j])])

        for trial_tids in trial_sets:
            if n_nbody_calls >= 8:
                break
            pf2 = _fit_2body(trial_tids, pf1["r_helio_vec"], pf1["v_helio_vec"], max_nfev=45)
            if pf2 is None or pf2["rms_arcsec"] > 12.0 or pf2["elements"]["e"] >= 0.55 or pf2["elements"]["q"] <= 1.05:
                continue
            n_nbody_calls += 1
            nf = _fit_nbody(trial_tids, pf2["r_helio_vec"], pf2["v_helio_vec"], max_nfev=25)
            if nf is None or nf["rms_arcsec"] > 1.2:
                continue
            nf = _fit_nbody_bary(trial_tids, nf["r_bary_vec"], nf["v_bary_vec"], max_nfev=60)
            if nf is None:
                continue
            el = nf["elements"]
            if nf["rms_arcsec"] > 0.45 or nf["max_resid_arcsec"] > 1.0 or el["e"] >= 0.55 or el["q"] <= 1.05:
                continue
            mags_raw = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in trial_tids)]).astype(np.float64)
            mags_chk = mags_raw[np.isfinite(mags_raw)]
            if len(mags_chk) >= 2 and float(np.std(mags_chk)) > 1.5:
                continue
            if not _passes_night_tilt(nf, trial_tids, obs_cache):
                continue

            accepted_trks = list(trial_tids)
            cur_fit = nf

            # Sweep for additional tracklets (including 3rd opp) within 120" of 9-body trajectory
            ra_mean_chk = float(np.mean(np.concatenate([_G_OBS_RA[lo:hi] for lo, hi in (_get_obs_slice(i) for i in accepted_trks)])))
            dec_mean_chk = float(np.mean(np.concatenate([_G_OBS_DEC[lo:hi] for lo, hi in (_get_obs_slice(i) for i in accepted_trks)])))
            d_ra_nb = np.abs(((_G_TRK_RA - ra_mean_chk + 180.0) % 360.0) - 180.0)
            nb_mask = (d_ra_nb < 30.0) & (np.abs(_G_TRK_DEC - dec_mean_chk) < 25.0) & (~np.isin(_G_TRK_ID, accepted_trks))
            nb_idx = np.flatnonzero(nb_mask)
            if len(nb_idx) > 0:
                t_nb = _G_TRK_TDB[nb_idx]
                rb_nb = _G_TRK_RH[nb_idx] + splines["sun"]["pos"](t_nb)
                ra_nb, dec_nb = predict_sky_nbody(cur_fit["r_bary_vec"], cur_fit["v_bary_vec"], t_ref, t_nb, rb_nb)
                rxn, ryn = sky_residuals_arcsec(_G_TRK_RA[nb_idx], _G_TRK_DEC[nb_idx], ra_nb, dec_nb)
                sepn = np.hypot(rxn, ryn)
                ext_loc = np.flatnonzero(sepn <= 120.0)
                for k_ex in ext_loc[np.argsort(sepn[ext_loc])][:8]:
                    tid_ex = int(_G_TRK_ID[nb_idx[k_ex]])
                    if tid_ex in accepted_trks:
                        continue
                    nf_e = _fit_nbody_bary(accepted_trks + [tid_ex], cur_fit["r_bary_vec"], cur_fit["v_bary_vec"], max_nfev=60)
                    if (
                        nf_e is not None
                        and nf_e["rms_arcsec"] <= 0.45
                        and nf_e["max_resid_arcsec"] <= 1.0
                        and nf_e["elements"]["e"] < 0.55
                        and nf_e["elements"]["q"] > 1.05
                        and _passes_night_tilt(nf_e, accepted_trks + [tid_ex], obs_cache)
                    ):
                        me_raw = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in accepted_trks + [tid_ex])]).astype(np.float64)
                        me = me_raw[np.isfinite(me_raw)]
                        if len(me) < 2 or float(np.std(me)) <= 1.5:
                            accepted_trks.append(tid_ex)
                            cur_fit = nf_e

            mjd_all = np.concatenate([_G_OBS_MJD[lo:hi] for lo, hi in (_get_obs_slice(i) for i in accepted_trks)])
            app_counts = _count_apparitions_by_237d(mjd_all)
            if not _passes_mpc_night_rule(app_counts):
                continue

            mags_f_raw = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in accepted_trks)]).astype(np.float64)
            mags_f = mags_f_raw[np.isfinite(mags_f_raw)]
            h_est = _estimate_H(
                float(np.median(mags_f)),
                cur_fit["elements"]["r_helio"],
                max(0.3, cur_fit["elements"]["r_helio"] - 1.0),
            ) if len(mags_f) else float("nan")
            mag_std_f = float(np.std(mags_f)) if len(mags_f) >= 2 else 0.0
            mjd_sorted = np.sort(mjd_all)

            acc_pos = np.searchsorted(_G_TRK_ID, np.array(accepted_trks, dtype=np.int64))
            acc_gids = _G_TRK_GRPID[acc_pos]
            results.append({
                "seed_trksub": seed["trksub"],
                "seed_obs_code": seed["obs_code"],
                "trk_ids": accepted_trks,
                "trksubs": [_G_GRP_NAMES[int(g)][0] for g in acc_gids],
                "obs_codes": [_G_GRP_NAMES[int(g)][1] for g in acc_gids],
                "app_night_counts": app_counts,
                "n_oppositions": len(app_counts),
                "n_nights": int(sum(app_counts)),
                "n_tracklets": len(accepted_trks),
                "n_obs": int(len(mjd_all)),
                "span_yr": float((mjd_sorted[-1] - mjd_sorted[0]) / 365.25),
                "t_ref": t_ref,
                "r_bary_vec": cur_fit["r_bary_vec"].tolist(),
                "v_bary_vec": cur_fit["v_bary_vec"].tolist(),
                "elements": cur_fit["elements"],
                "rms_arcsec": cur_fit["rms_arcsec"],
                "max_resid_arcsec": cur_fit["max_resid_arcsec"],
                "H_est": h_est,
                "mag_std": mag_std_f,
            })
            break

    return results


def _recover_obs_dfs_for_candidates(cands: list[dict], trk_npz: Path, obs_npz: Path, meta_pkl: Path) -> None:
    """Stream cache/itf.txt.gz once to recover verbatim line80 records ONLY for surviving candidates."""
    with np.load(trk_npz, allow_pickle=False) as zt, np.load(obs_npz, allow_pickle=False) as zo, open(meta_pkl, "rb") as f:
        trk_ids_arr = zt["trk_id"]
        trk_mjds_arr = zt["t_mean_mjd"]
        trk_gids_arr = zt["grp_id"]
        o_tids = zo["trk_id"]
        o_mjds = zo["mjd_utc"]
        o_ras = zo["ra_deg"]
        o_decs = zo["dec_deg"]
        o_mags = zo["mag"]
        o_cidx = zo["obs_code_idx"]
        meta = pickle.load(f)

    clut = meta["obs_codes_lut"]
    grp_names = meta["grp_names"]
    needed_tids = sorted({tid for c in cands for tid in c["trk_ids"]})
    pos = np.searchsorted(trk_ids_arr, np.array(needed_tids, dtype=np.int64))
    wanted_pairs: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for tid, p in zip(needed_tids, pos):
        pair = grp_names[int(trk_gids_arr[p])]
        wanted_pairs[pair].append((int(tid), float(trk_mjds_arr[p])))

    # Map (tid, rounded mjd) -> exact verbatim 80-col line
    line_by_tid_mjd: dict[int, list[tuple[float, str]]] = defaultdict(list)
    with gzip.open(CACHE_DIR / "itf.txt.gz", "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 80 or line[14] not in OPTICAL_TYPES:
                continue
            pair = (line[5:12].strip(), line[77:80].strip())
            cand_trks = wanted_pairs.get(pair)
            if cand_trks is None:
                continue
            try:
                mjd = ymd_to_mjd(int(line[15:19]), int(line[20:22]), float(line[23:32]))
            except ValueError:
                continue
            best_tid = -1
            best_dt = 0.55
            for tid_c, tm_c in cand_trks:
                dt = abs(mjd - tm_c)
                if dt < best_dt:
                    best_dt = dt
                    best_tid = tid_c
            if best_tid >= 0:
                line_by_tid_mjd[best_tid].append((mjd, line[:80]))

    for c in cands:
        rows = []
        for tid in c["trk_ids"]:
            lo = int(np.searchsorted(o_tids, tid, side="left"))
            hi = int(np.searchsorted(o_tids, tid, side="right"))
            p_idx = int(np.searchsorted(trk_ids_arr, tid))
            ts, oc = grp_names[int(trk_gids_arr[p_idx])]
            raw_lines = line_by_tid_mjd.get(tid, [])
            for k in range(lo, hi):
                mjd_k = float(o_mjds[k])
                # Match verbatim line80 by closest MJD
                ln80 = min(raw_lines, key=lambda x: abs(x[0] - mjd_k))[1] if raw_lines else ""
                rows.append({
                    "trk_id": tid,
                    "trksub": ts,
                    "obs_code": str(clut[int(o_cidx[k])]),
                    "mjd_utc": mjd_k,
                    "ra_deg": float(o_ras[k]),
                    "dec_deg": float(o_decs[k]),
                    "mag": float(o_mags[k]),
                    "line80": ln80,
                })
        c["obs_df"] = pd.DataFrame(rows).sort_values("mjd_utc").reset_index(drop=True)


def _check_wamo_and_blocks(obs_df: pd.DataFrame) -> tuple[bool, list[list[str]], dict]:
    pairs = sorted(set((str(r.trksub), str(r.obs_code)) for r in obs_df.itertuples()))
    q = [f"{ts} {oc}" for ts, oc in pairs]
    resp = requests.get(WAMO_URL, json=q, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("not_found"):
        return False, [], {"error": "not_found", "not_found": data["not_found"]}

    blk_dates: dict[tuple[str, str, str], str] = {}
    bad_statuses = []
    matched_obs80: set[str] = set()
    for entry in data.get("found", []):
        for key, rows in entry.items():
            ts, oc = key.split()
            for r in rows:
                obs80 = str(r.get("obs80", ""))
                st = r.get("status")
                des = r.get("iau_desig")
                if st != "I" or des is not None:
                    bad_statuses.append({"key": key, "status": st, "iau_desig": des})
                matched_obs80.add(obs80.strip())
                blk = str(r.get("submission_block_id") or "")
                ymd = obs80[15:25].replace(" ", "")
                bk = (ts, oc, blk)
                if bk not in blk_dates or ymd < blk_dates[bk]:
                    blk_dates[bk] = ymd

    missing_obs = [ln.strip() for ln in obs_df["line80"] if str(ln).strip() not in matched_obs80]
    if bad_statuses or missing_obs:
        return False, [], {"bad_statuses": bad_statuses[:5], "missing_obs_count": len(missing_obs)}

    trksubs_payload = [[ts, ymd, oc] for (ts, oc, _), ymd in sorted(blk_dates.items(), key=lambda kv: (kv[1], kv[0][0]))]
    return True, trksubs_payload, {"n_wamo_blocks": len(trksubs_payload)}


def _write_mpc_json(cand: dict, trksubs_payload: list[list[str]], out_path: Path) -> None:
    el = cand["elements"]
    n_rad_d = math.sqrt(GM_SUN / (el["a"] ** 3))
    epoch_jd = el["epoch_mjd_tdb"] + 2400000.5
    M_rad = math.radians(el["M"])
    if M_rad > math.pi:
        M_rad -= 2.0 * math.pi
    tp_jd = epoch_jd - M_rad / n_rad_d
    n_tag = "+".join(str(x) for x in cand["app_night_counts"])
    a = el["a"]
    cls_tag = "InnerMBA" if a < 2.5 else ("MidMBA" if a < 2.82 else ("OuterMBA" if a < 3.6 else "OuterBelt"))
    comment = (
        f"{cand['n_oppositions']}-opp {cls_tag} ITF-to-ITF linkage: "
        f"{n_tag} nights, {cand['n_obs']} obs, {cand['rms_arcsec']:.3f} arcsec DE440 RMS"
    )
    payload = {
        "header": {
            "name": "B. Yee",
            "email": "brandonyee.nyc@gmail.com",
            "comment": comment,
        },
        "links": {
            "link_0": {
                "trksubs": trksubs_payload,
                "orbit": {
                    "arg_pericenter": round(float(el["omega"]), 5),
                    "eccentricity": round(float(el["e"]), 7),
                    "epoch": round(float(epoch_jd), 5),
                    "inclination": round(float(el["inc"]), 5),
                    "lon_asc_node": round(float(el["Omega"]), 5),
                    "pericenter_distance": round(float(el["q"]), 8),
                    "pericenter_time": round(float(tp_jd), 6),
                },
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-seeds", type=int, default=0, help="Run only first N seeds")
    ap.add_argument("--no-online", action="store_true", help="Skip live MPChecker/SkyBoT/WAMO checks")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    build_or_load_de440_splines()
    obscodes = load_obscodes(CACHE_DIR / "ObsCodes.html")
    trk_npz, obs_npz, meta_pkl, meta = build_or_load_mba_cache(obscodes)

    seeds = meta["seeds"]
    if args.limit_seeds > 0:
        seeds = seeds[: args.limit_seeds]
    n_workers = min(args.workers, max(1, len(seeds)))
    print(f"[MBAHunt] Running {len(seeds)} >=3-night MBA seeds (>30\"/hr) on {n_workers} workers...", flush=True)

    raw_cands: list[dict] = []
    with cf.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(trk_npz), str(obs_npz), str(meta_pkl), str(CACHE_DIR / "ObsCodes.html")),
    ) as ex:
        futs = {ex.submit(_process_seed, s): s for s in seeds}
        for k, fut in enumerate(cf.as_completed(futs), 1):
            res = fut.result()
            raw_cands.extend(res)
            if k in (1, 4, 8) or k % 25 == 0 or res or k == len(seeds):
                print(f"  [seeds] {k}/{len(seeds)} hits+={len(res)} total_raw={len(raw_cands)} ({time.time()-t0:.1f}s)", flush=True)

    raw_cands.sort(key=lambda d: (d["n_oppositions"], d["n_nights"], -d["rms_arcsec"]), reverse=True)
    dedup: list[dict] = []
    used_sets: list[set[int]] = []
    for c in raw_cands:
        s = set(c["trk_ids"])
        if any(len(s & u) >= 2 for u in used_sets):
            continue
        used_sets.append(s)
        dedup.append(c)
    print(f"[Dedup] {len(raw_cands)} raw -> {len(dedup)} unique linkages", flush=True)

    if dedup:
        _recover_obs_dfs_for_candidates(dedup, trk_npz, obs_npz, meta_pkl)

    if args.no_online:
        for c in dedup:
            el = c["elements"]
            print(f"  CAND {c['seed_trksub']}@{c['seed_obs_code']} -> trksubs={sorted(set(c['trksubs']))} "
                  f"nights={c['app_night_counts']} n_obs={c['n_obs']} a={el['a']:.4f} e={el['e']:.4f} inc={el['inc']:.2f} H={c['H_est']:.2f} rms={c['rms_arcsec']:.3f}\"")
        print(f"Done (--no-online) in {time.time()-t0:.1f}s")
        return

    mpcorb_df = load_mpcorb_df(CACHE_DIR / "MPCORB.DAT.gz", CACHE_DIR)
    novel_cands: list[dict] = []
    known_cands: list[dict] = []

    for c in dedup:
        obs_df = c["obs_df"]
        mpcorb_hits = check_mpcorb_local(c["elements"], obs_df, mpcorb_df, obscodes)
        c["mpcorb_hits"] = mpcorb_hits
        if mpcorb_hits and mpcorb_hits[0]["sep_arcsec"] < 600.0:
            c["novelty"] = f"KNOWN_MPCORB:{mpcorb_hits[0]['desig']}"
            known_cands.append(c)
            continue

        reps = [obs_df.iloc[0], obs_df.iloc[-1]]
        mp_checks, sb_checks = [], []
        live_fail = False
        live_match = False
        for rep in reps:
            try:
                mp_res = query_mpchecker(float(rep["ra_deg"]), float(rep["dec_deg"]), float(rep["mjd_utc"]), str(rep["obs_code"]))
                mp_checks.append({"mjd": float(rep["mjd_utc"]), "no_known": mp_res["no_known_objects"], "close": mp_res["close_hits_60arcsec"]})
                if mp_res["close_hits_60arcsec"]:
                    live_match = True
            except Exception as exc:
                mp_checks.append({"mjd": float(rep["mjd_utc"]), "err": repr(exc)})
                live_fail = True
            try:
                sb_res = query_skybot(float(rep["ra_deg"]), float(rep["dec_deg"]), float(rep["mjd_utc"]), str(rep["obs_code"]))
                sb_checks.append({"mjd": float(rep["mjd_utc"]), "n_cone": sb_res["n_hits_cone"], "close": sb_res["close_hits_60arcsec"]})
                if sb_res["close_hits_60arcsec"]:
                    live_match = True
            except Exception as exc:
                sb_checks.append({"mjd": float(rep["mjd_utc"]), "err": repr(exc)})
                live_fail = True

        c["mpchecker_checks"] = mp_checks
        c["skybot_checks"] = sb_checks
        if live_fail:
            c["novelty"] = "VETTING_HTTP_ERROR"
            known_cands.append(c)
            continue
        if live_match:
            c["novelty"] = "KNOWN_LIVE_MATCH"
            known_cands.append(c)
            continue

        try:
            w_ok, trksubs_payload, w_info = _check_wamo_and_blocks(obs_df)
        except Exception as exc:
            w_ok, trksubs_payload, w_info = False, [], {"err": repr(exc)}
        c["wamo_info"] = w_info
        c["wamo_trksubs_payload"] = trksubs_payload
        if not w_ok:
            c["novelty"] = "WAMO_NOT_ITF"
            known_cands.append(c)
            continue

        c["novelty"] = "NOVEL_MPC_COMPLIANT"
        novel_cands.append(c)

    exported = []
    for idx, c in enumerate(novel_cands, 1):
        label = f"MBA_{idx:03d}"
        c["export_label"] = label
        export_mpc_bundle(c, CAND_DIR, label)
        _write_mpc_json(c, c["wamo_trksubs_payload"], PLANETS_DIR / f"{label}_mpc_id.json")
        exported.append(label)

    out_obj = {
        "runtime_s": round(time.time() - t0, 1),
        "n_seeds": len(seeds),
        "n_raw": len(raw_cands),
        "n_dedup": len(dedup),
        "n_known_or_rejected": len(known_cands),
        "n_novel_mpc_compliant": len(novel_cands),
        "exported": exported,
        "novel_candidates": [{k: v for k, v in c.items() if k != "obs_df"} for c in novel_cands],
        "rejected_summary": [
            {"seed_trksub": c["seed_trksub"], "trksubs": sorted(set(c["trksubs"])), "novelty": c["novelty"]}
            for c in known_cands
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mba_hunt_candidates.json").write_text(json.dumps(out_obj, indent=2, default=str))
    print(f"\nMBA hunt finished in {time.time()-t0:.1f}s: {len(novel_cands)} MPC-compliant novel ({exported}) -> outputs/mba_hunt_candidates.json", flush=True)


if __name__ == "__main__":
    main()
