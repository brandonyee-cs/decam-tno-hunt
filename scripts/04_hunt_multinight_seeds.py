"""Step 6: Hunt all >=3-night single-apparition ITF seeds (<=30"/hr) against the slow ITF and export MPC-compliant IDs."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.mpc_data import CACHE_DIR, load_obscodes
from tno_hunt.orbit import (
    C_AUD,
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
    _elements_to_helio_icrs,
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

_G_TRK: pd.DataFrame | None = None
_G_OBS_TIDS: np.ndarray | None = None
_G_OBS_MJD: np.ndarray | None = None
_G_OBS_RA: np.ndarray | None = None
_G_OBS_DEC: np.ndarray | None = None
_G_OBS_MAG: np.ndarray | None = None
_G_OBS_CIDX: np.ndarray | None = None
_G_OBS_CLUT: np.ndarray | None = None
_G_TRK_META: dict[int, tuple[str, str]] | None = None
_G_OBSCODES: dict | None = None
_G_GRP_MAP: dict[tuple[str, str], list[int]] | None = None


def _estimate_H(mag: float, r_helio: float, delta_obs: float) -> float:
    if not (np.isfinite(mag) and r_helio > 0 and delta_obs > 0):
        return float("nan")
    return float(mag - 5.0 * math.log10(r_helio * delta_obs))


def _rate_to_r_guess(rate: float) -> float:
    if rate <= 4.5:
        return 42.0
    if rate <= 10.0:
        return 22.0
    if rate <= 16.0:
        return 10.0
    if rate <= 23.0:
        return 5.2
    return 3.0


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


def extract_seeds(trk_df: pd.DataFrame) -> list[dict]:
    """Extract all single-apparition (<=237d gap) >=3-night seeds with 1.5 <= span <= 200d."""
    seeds: list[dict] = []
    for (trksub, obs_code), g in trk_df.groupby(["trksub", "obs_code"], sort=False):
        if len(g) < 3:
            continue
        gs = g.sort_values("t_mean_mjd")
        mjds = gs["t_mean_mjd"].to_numpy(dtype=np.float64)
        splits = np.flatnonzero(np.diff(mjds) > 237.0) + 1
        chunks = np.split(np.arange(len(gs)), splits)
        for chunk in chunks:
            sub = gs.iloc[chunk]
            n_nights = len(set(np.floor(sub["t_mean_mjd"]).astype(int)))
            if n_nights < 3:
                continue
            span_d = float(sub["t_mean_mjd"].max() - sub["t_mean_mjd"].min())
            if 1.5 <= span_d <= 200.0:
                seeds.append({
                    "trksub": str(trksub),
                    "obs_code": str(obs_code),
                    "trk_ids": [int(x) for x in sub["trk_id"].tolist()],
                    "n_nights": n_nights,
                    "span_d": span_d,
                    "med_rate": float(sub["rate_arcsec_hr"].median()),
                })
    seeds.sort(key=lambda d: (d["med_rate"], -d["n_nights"], d["trksub"]))
    return seeds


def _init_worker(trk_path: str, obs_npz_path: str, obscodes_path: str) -> None:
    global _G_TRK, _G_OBS_TIDS, _G_OBS_MJD, _G_OBS_RA, _G_OBS_DEC, _G_OBS_MAG, _G_OBS_CIDX, _G_OBS_CLUT
    global _G_TRK_META, _G_OBSCODES, _G_GRP_MAP
    build_or_load_de440_splines()
    _G_OBSCODES = load_obscodes(Path(obscodes_path))
    trk = pd.read_pickle(trk_path)
    _G_TRK = trk
    _G_TRK_META = {
        int(tid): (str(ts), str(oc))
        for tid, ts, oc in zip(trk["trk_id"], trk["trksub"], trk["obs_code"])
    }
    _G_GRP_MAP = {
        (str(k[0]), str(k[1])): [int(x) for x in g["trk_id"].tolist()]
        for k, g in trk.groupby(["trksub", "obs_code"], sort=False)
    }
    with np.load(obs_npz_path, allow_pickle=False) as z:
        _G_OBS_TIDS = z["trk_id"]
        _G_OBS_MJD = z["mjd_utc"]
        _G_OBS_RA = z["ra_deg"]
        _G_OBS_DEC = z["dec_deg"]
        _G_OBS_MAG = z["mag"]
        _G_OBS_CIDX = z["obs_code_idx"]
        _G_OBS_CLUT = z["obs_codes_lut"]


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
                _G_OBS_CLUT[_G_OBS_CIDX[lo:hi]],
                _G_OBSCODES,
            )
            cached = (
                t_tr,
                rh_tr,
                rb_tr,
                _G_OBS_RA[lo:hi],
                _G_OBS_DEC[lo:hi],
            )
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
    if el["e"] >= 0.92 or el["q"] <= 1.05:
        return None
    return {"r_helio": rf, "v_helio": vf, "rms": rms, "elements": el}


def _passes_night_tilt(
    nf: dict,
    tids: list[int],
    obs_cache: dict,
    max_tilt_arcsec: float = 0.30,
) -> bool:
    t_tr, _, rb_tr, ra_tr, dec_tr = _gather_obs(tids, obs_cache)
    ra_p, dec_p = predict_sky_nbody(
        nf["r_bary_vec"], nf["v_bary_vec"], float(nf["t_ref"]), t_tr, rb_tr
    )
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
    seed_sub_df = _G_TRK[_G_TRK["trk_id"].isin(seed_ids)].sort_values("t_mean_mjd")
    seed_mags_raw = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in seed_ids)]).astype(np.float64)

    t_seed, rh_seed, _, ra_seed, dec_seed = _gather_obs(seed_ids, obs_cache)
    t_ref = float(0.5 * (t_seed.min() + t_seed.max()))

    # Mid-seed tracklet state for HelioLinC algebraic inversion
    mid_row = seed_sub_df.iloc[len(seed_sub_df) // 2]
    tm = np.array([float(mid_row["_tdb"])])
    rhm = np.array([[float(mid_row["_rhx"]), float(mid_row["_rhy"]), float(mid_row["_rhz"])]])
    _, _, vh_m_arr, _, _ = observer_states(np.array([float(mid_row["t_mean_mjd"])]), [str(mid_row["obs_code"])], _G_OBSCODES)
    u_m, udot_m = radec_to_unit_and_rate(
        np.array([float(mid_row["ra_deg"])]),
        np.array([float(mid_row["dec_deg"])]),
        np.array([float(mid_row["dra_cosdec_deg_d"])]),
        np.array([float(mid_row["ddec_deg_d"])]),
    )

    def _inv_at_r(r0_au: float) -> tuple[np.ndarray, np.ndarray] | None:
        rv, vv, te, ok = tracklet_to_helio_states(tm, u_m, udot_m, rhm, vh_m_arr, r0_au, 0.0)
        if not ok[0]:
            return None
        r_ref, v_ref = kepler_propagate_vec(rv[0], vv[0], t_ref - float(te[0]))
        return r_ref[0], v_ref[0]

    # Step 1a: nominal 2-body fit with rate heuristic + fallback grid
    r_first = _rate_to_r_guess(seed["med_rate"])
    r_trials = [r_first] + [x for x in (42.0, 22.0, 10.0, 5.2, 3.0) if abs(x - r_first) > 0.5]
    nom_fit = None
    for rg in r_trials:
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
        if fit["rms_arcsec"] <= 0.8 and fit["elements"]["e"] < 0.92 and fit["elements"]["q"] > 1.0:
            break

    if nom_fit is None or nom_fit["rms_arcsec"] > 1.0:
        return []

    r_nom_vec = nom_fit["r_helio_vec"]
    v_nom_vec = nom_fit["v_helio_vec"]
    r_nom = float(np.linalg.norm(r_nom_vec))
    is_distant = r_nom >= 12.0

    # Step 1b: nonlinear range-pinned LOV
    if r_nom >= 10.0:
        factors = [1.0, 0.95, 1.05, 0.90, 1.10, 0.84, 1.17, 0.77, 1.25, 0.70, 1.35, 0.62, 1.48, 0.55, 1.65]
    else:
        factors = [1.0, 0.97, 1.03, 0.94, 1.06, 0.90, 1.10, 0.85, 1.15, 0.80, 1.22, 0.74, 1.30, 0.68, 1.40, 0.60, 1.55]

    lov_helio: list[tuple[np.ndarray, np.ndarray]] = []
    for f in factors:
        r_tgt = r_nom * f
        if r_tgt <= 1.3:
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
        if el_n["e"] < 0.92 and el_n["q"] > 1.05:
            lov_helio.append((r_nom_vec, v_nom_vec))
        else:
            return []

    delta0 = max(0.5, r_nom - 1.0)
    seed_mags = seed_mags_raw[np.isfinite(seed_mags_raw)]
    H_seed = _estimate_H(float(np.median(seed_mags)), r_nom, delta0) if len(seed_mags) else float("nan")

    # Step 1c: candidate pool filtering
    max_gap_d = 5500.0 if is_distant else 1100.0
    other = _G_TRK[~_G_TRK["trk_id"].isin(seed_ids)].copy()
    dt_opp = np.abs(other["t_mean_mjd"] - t_ref)
    if is_distant:
        other = other[(dt_opp >= 237.0) & (dt_opp <= max_gap_d) & (other["rate_arcsec_hr"] <= 12.0)]
    else:
        other = other[(dt_opp >= 237.0) & (dt_opp <= max_gap_d) & (other["rate_arcsec_hr"] >= 4.0) & (other["rate_arcsec_hr"] <= 30.0)]
    if other.empty:
        return []

    t_min_sp = float(splines["sun"]["pos"].x[0]) + 1.0
    t_max_sp = float(splines["sun"]["pos"].x[-1]) - 1.0
    t_min_o = max(t_min_sp, float(other["t_mean_mjd"].min()) - 5.0)
    t_max_o = min(t_max_sp, float(other["t_mean_mjd"].max()) + 5.0)
    step_d = 20.0 if is_distant else 10.0
    t_grid_tdb = np.arange(t_min_o, t_max_o + step_d, step_d, dtype=np.float64)
    t_grid_tdb = np.clip(t_grid_tdb, t_min_sp, t_max_sp)
    earth_helio_grid = splines["earth_obs"]["pos"](t_grid_tdb) - splines["sun"]["pos"](t_grid_tdb)

    o_t = other["t_mean_mjd"].to_numpy(dtype=np.float64)
    o_ra = other["ra_deg"].to_numpy(dtype=np.float64)
    o_dec = other["dec_deg"].to_numpy(dtype=np.float64)
    o_u = np.stack([
        np.cos(np.radians(o_dec)) * np.cos(np.radians(o_ra)),
        np.cos(np.radians(o_dec)) * np.sin(np.radians(o_ra)),
        np.sin(np.radians(o_dec)),
    ], axis=-1)

    min_ang = np.full(len(other), 999.0, dtype=np.float64)
    best_lov_idx = np.zeros(len(other), dtype=int)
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
            best_lov_idx[better] = idx_s
            min_ang[better] = ang_deg[better]
        except Exception:
            continue

    sky_tol_deg = 4.5
    rate_tol = 2.5
    other["lov_ang_deg"] = min_ang
    other["best_lov_idx"] = best_lov_idx
    cand_df = other[other["lov_ang_deg"] <= sky_tol_deg].copy()
    if cand_df.empty:
        return []

    tube_df = other[other["lov_ang_deg"] <= sky_tol_deg + 2.0].copy()

    # Step 1d: 2-body predicted motion rate + H consistency
    c_tdb = cand_df["_tdb"].to_numpy(dtype=np.float64)
    c_rh = cand_df[["_rhx", "_rhy", "_rhz"]].to_numpy(dtype=np.float64)
    c_tdb_plus = c_tdb + 0.05
    d_earth = (
        (splines["earth_obs"]["pos"](c_tdb_plus) - splines["sun"]["pos"](c_tdb_plus))
        - (splines["earth_obs"]["pos"](c_tdb) - splines["sun"]["pos"](c_tdb))
    )
    c_rh_plus = c_rh + d_earth
    dv_sky = np.full(len(cand_df), 999.0, dtype=np.float64)
    obs_vra = cand_df["dra_cosdec_deg_d"].to_numpy(dtype=np.float64) * 3600.0 / 24.0
    obs_vdec = cand_df["ddec_deg_d"].to_numpy(dtype=np.float64) * 3600.0 / 24.0
    lov_arr = cand_df["best_lov_idx"].to_numpy(dtype=int)

    for idx_s in np.unique(lov_arr):
        m = lov_arr == idx_s
        rh_s, vh_s = lov_helio[int(idx_s)]
        ra_p0, dec_p0 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb[m], c_rh[m])
        ra_p1, dec_p1 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb_plus[m], c_rh_plus[m])
        pred_vra = (((ra_p1 - ra_p0 + 180.0) % 360.0) - 180.0) / 0.05 * np.cos(np.radians(dec_p0)) * 3600.0 / 24.0
        pred_vdec = (dec_p1 - dec_p0) / 0.05 * 3600.0 / 24.0
        dv_sky[m] = np.hypot(obs_vra[m] - pred_vra, obs_vdec[m] - pred_vdec)

    keep_mask = dv_sky <= rate_tol
    if np.isfinite(H_seed):
        c_mags = cand_df["mean_mag"].to_numpy(dtype=np.float64)
        for ii, mg in enumerate(c_mags):
            if np.isfinite(mg):
                H_c = _estimate_H(float(mg), r_nom, delta0)
                if np.isfinite(H_c) and abs(H_c - H_seed) > 2.2:
                    keep_mask[ii] = False

    cand_df = cand_df[keep_mask].copy()
    if cand_df.empty:
        return []

    cand_df["_multi"] = (cand_df["_grp_nights"] >= 2).astype(int)
    cand_df = cand_df.sort_values(["_multi", "lov_ang_deg"], ascending=[False, True]).head(18)

    tube_tdb = tube_df["_tdb"].to_numpy(dtype=np.float64)
    tube_rh = tube_df[["_rhx", "_rhy", "_rhz"]].to_numpy(dtype=np.float64)
    tube_ra = tube_df["ra_deg"].to_numpy(dtype=np.float64)
    tube_dec = tube_df["dec_deg"].to_numpy(dtype=np.float64)
    tube_tids = tube_df["trk_id"].to_numpy(dtype=np.int64)
    tube_mjds = tube_df["t_mean_mjd"].to_numpy(dtype=np.float64)
    tube_nights = tube_df["_night"].to_numpy(np.int64)
    tube_mags = tube_df["mean_mag"].to_numpy(dtype=np.float64)

    if is_distant:
        pf_max, pf2_max, e_max_2b, q_min_2b = 10.0, 6.0, 0.92, 1.05
    elif r_nom >= 4.3:
        pf_max, pf2_max, e_max_2b, q_min_2b = 45.0, 45.0, 0.60, 1.30
    else:
        pf_max, pf2_max, e_max_2b, q_min_2b = 15.0, 12.0, 0.50, 1.30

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

    # Step 1e-g: trial linkage & strict MPC + DE440 verification
    results: list[dict] = []
    tried_groups: set[tuple[str, str, int]] = set()
    n_nbody_calls = 0

    for row in cand_df.itertuples():
        if n_nbody_calls >= 8:
            break
        tid1 = int(row.trk_id)
        t1_mjd = float(row.t_mean_mjd)
        b_idx = int(row.best_lov_idx)
        grp_key = (str(row.trksub), str(row.obs_code), int(round(t1_mjd / 180.0)))
        if grp_key in tried_groups:
            continue
        tried_groups.add(grp_key)

        # Include sibling tracklets sharing (trksub, obs_code) within 180d
        sib_all = _G_GRP_MAP.get((str(row.trksub), str(row.obs_code)), [tid1])
        sib_df = _G_TRK[_G_TRK["trk_id"].isin(sib_all)]
        sib_ids = [
            int(r.trk_id) for r in sib_df.itertuples()
            if int(r.trk_id) not in seed_ids and abs(float(r.t_mean_mjd) - t1_mjd) <= 180.0
        ]
        opp2_init = list(dict.fromkeys([tid1] + sib_ids))
        tids_init = list(seed_ids) + opp2_init
        pf1 = _fit_2body(tids_init, lov_helio[b_idx][0], lov_helio[b_idx][1], max_nfev=30)
        if pf1 is None or pf1["rms_arcsec"] > pf_max or pf1["elements"]["e"] >= e_max_2b or pf1["elements"]["q"] <= q_min_2b:
            continue

        # Find close tracklets in same opp2 apparition within 900" and 180d
        ra_l, dec_l = predict_sky_2body(pf1["r_helio_vec"], pf1["v_helio_vec"], t_ref, tube_tdb, tube_rh)
        rxl, ryl = sky_residuals_arcsec(tube_ra, tube_dec, ra_l, dec_l)
        seps = np.hypot(rxl, ryl)

        opp2_nights = set(int(x) for x in _G_TRK[_G_TRK["trk_id"].isin(opp2_init)]["_night"].tolist())
        close_mask = (seps <= 900.0) & (np.abs(tube_mjds - t1_mjd) <= 180.0) & (~np.isin(tube_tids, opp2_init))
        close_idx = np.flatnonzero(close_mask)
        close_idx = close_idx[np.argsort(seps[close_idx])]

        trial_sets: list[list[int]] = []
        if len(opp2_nights) >= 2:
            trial_sets.append(tids_init)
        else:
            seen_n: set[int] = set(opp2_nights)
            diff_n_idx = []
            for j in close_idx:
                nj = int(tube_nights[j])
                if nj not in seen_n:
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
            if pf2 is None or pf2["rms_arcsec"] > pf2_max or pf2["elements"]["e"] >= e_max_2b or pf2["elements"]["q"] <= q_min_2b:
                continue
            n_nbody_calls += 1
            nf = _fit_nbody(trial_tids, pf2["r_helio_vec"], pf2["v_helio_vec"], max_nfev=25)
            if nf is None or nf["rms_arcsec"] > 1.2:
                continue
            nf = _fit_nbody_bary(trial_tids, nf["r_bary_vec"], nf["v_bary_vec"], max_nfev=60)
            if nf is None:
                continue
            el = nf["elements"]
            if nf["rms_arcsec"] > 0.45 or nf["max_resid_arcsec"] > 1.0 or el["e"] >= 0.90 or el["q"] <= 1.0:
                continue
            mags_raw_chk = np.concatenate([_G_OBS_MAG[lo:hi] for lo, hi in (_get_obs_slice(i) for i in trial_tids)]).astype(np.float64)
            mags_chk = mags_raw_chk[np.isfinite(mags_raw_chk)]
            mag_std = float(np.std(mags_chk)) if len(mags_chk) >= 2 else 0.0
            if mag_std > 1.5:
                continue
            if not _passes_night_tilt(nf, trial_tids, obs_cache):
                continue

            accepted_trks = list(trial_tids)
            cur_fit = nf

            # Sweep for additional same-opp2 or 3rd-opp tracklets within 120" of 9-body trajectory
            other_nb = _G_TRK[~_G_TRK["trk_id"].isin(accepted_trks)].copy()
            if is_distant:
                other_nb = other_nb[other_nb["rate_arcsec_hr"] <= 12.0]
            else:
                other_nb = other_nb[(other_nb["rate_arcsec_hr"] >= 4.0) & (other_nb["rate_arcsec_hr"] <= 30.0)]

            # Coarse sky filter before 9-body propagation
            ra_mean_chk = float(np.mean(np.concatenate([_G_OBS_RA[lo:hi] for lo, hi in (_get_obs_slice(i) for i in trial_tids)])))
            dec_mean_chk = float(np.mean(np.concatenate([_G_OBS_DEC[lo:hi] for lo, hi in (_get_obs_slice(i) for i in trial_tids)])))
            d_ra_nb = np.abs(((other_nb["ra_deg"].to_numpy() - ra_mean_chk + 180.0) % 360.0) - 180.0)
            other_nb = other_nb[(d_ra_nb < 30.0) & (np.abs(other_nb["dec_deg"] - dec_mean_chk) < 25.0)]
            if not other_nb.empty:
                t_nb = other_nb["_tdb"].to_numpy(dtype=np.float64)
                rb_nb = other_nb[["_rhx", "_rhy", "_rhz"]].to_numpy(dtype=np.float64) + splines["sun"]["pos"](t_nb)
                ra_nb, dec_nb = predict_sky_nbody(
                    cur_fit["r_bary_vec"], cur_fit["v_bary_vec"], t_ref, t_nb, rb_nb
                )
                rxn, ryn = sky_residuals_arcsec(
                    other_nb["ra_deg"].to_numpy(), other_nb["dec_deg"].to_numpy(), ra_nb, dec_nb
                )
                sepn = np.hypot(rxn, ryn)
                ext_idx = np.flatnonzero(sepn <= 120.0)
                for k_ex in ext_idx[np.argsort(sepn[ext_idx])][:8]:
                    tid_ex = int(other_nb.iloc[k_ex]["trk_id"])
                    if tid_ex in accepted_trks:
                        continue
                    cur_rh = cur_fit["r_bary_vec"] - splines["sun"]["pos"](t_ref)
                    cur_vh = cur_fit["v_bary_vec"] - splines["sun"]["vel"](t_ref)
                    nf_e = _fit_nbody(accepted_trks + [tid_ex], cur_rh, cur_vh, max_nfev=60)
                    if (
                        nf_e is not None
                        and nf_e["rms_arcsec"] <= 0.45
                        and nf_e["max_resid_arcsec"] <= 1.0
                        and nf_e["elements"]["e"] < 0.90
                        and nf_e["elements"]["q"] > 1.0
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
                max(0.5, cur_fit["elements"]["r_helio"] - 1.0),
            ) if len(mags_f) else float("nan")
            mag_std_f = float(np.std(mags_f)) if len(mags_f) >= 2 else 0.0
            mjd_sorted = np.sort(mjd_all)

            results.append({
                "seed_trksub": seed["trksub"],
                "seed_obs_code": seed["obs_code"],
                "trk_ids": accepted_trks,
                "trksubs": [_G_TRK_META[i][0] for i in accepted_trks],
                "obs_codes": [_G_TRK_META[i][1] for i in accepted_trks],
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
            break  # Found valid linkage for this opp2 group

    return results


def _check_wamo_and_blocks(cand: dict, obs_df: pd.DataFrame) -> tuple[bool, list[list[str]], dict]:
    """Verify every observation of every (trksub, obs_code) is still ITF ('I', no iau_desig) and get block dates."""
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

    # Ensure every observation line in candidate appears in WAMO 'I' results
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
    cls_tag = (
        "TNO" if el["a"] >= 30.0 else (
            "Centaur" if el["q"] > 5.4 and el["a"] >= 5.5 else (
                "JupiterTrojan" if 4.8 <= el["a"] <= 5.5 and el["e"] < 0.30 else "OuterBelt"
            )
        )
    )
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
    ap.add_argument("--test-seeds", type=str, default="", help="Comma-separated seed trksubs to run")
    ap.add_argument("--no-online", action="store_true", help="Skip live MPChecker/SkyBoT/WAMO checks")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    splines = build_or_load_de440_splines()
    t_min_sp = float(splines["sun"]["pos"].x[0]) + 5.0
    t_max_sp = float(splines["sun"]["pos"].x[-1]) - 5.0
    obscodes = load_obscodes(CACHE_DIR / "ObsCodes.html")

    trk_p = CACHE_DIR / "_slice_mn_all30_trk_v2.pkl"
    obs_p = CACHE_DIR / "_slice_mn_all30_obs_v2.pkl"
    obs_npz_p = CACHE_DIR / "_slice_mn_all30_obs_v3.npz"
    if trk_p.exists() and obs_p.exists():
        trk_slow = pd.read_pickle(trk_p)
        obs_slow = None
    else:
        trk_all = pd.read_csv(CACHE_DIR / "itf_tracklets.csv.gz")
        obs_all = pd.read_csv(CACHE_DIR / "itf_slow_obs.csv.gz")
        trk_slow = trk_all[
            (trk_all["rate_arcsec_hr"] <= 30.0)
            & (trk_all["t_mean_mjd"] >= t_min_sp)
            & (trk_all["t_mean_mjd"] <= t_max_sp)
        ].copy().reset_index(drop=True)
        tdb_all, rh_all, _, _, _ = observer_states(
            trk_slow["t_mean_mjd"].to_numpy(dtype=np.float64),
            trk_slow["obs_code"].to_numpy(dtype=str),
            obscodes,
        )
        trk_slow["_tdb"] = tdb_all
        trk_slow["_rhx"] = rh_all[:, 0]
        trk_slow["_rhy"] = rh_all[:, 1]
        trk_slow["_rhz"] = rh_all[:, 2]
        trk_slow["_night"] = np.floor(trk_slow["t_mean_mjd"]).astype(np.int64)
        trk_slow["_grp_nights"] = trk_slow.groupby(["trksub", "obs_code"])["_night"].transform("nunique").astype(np.int64)
        obs_slow = obs_all[obs_all["trk_id"].isin(set(trk_slow["trk_id"]))].sort_values(["trk_id", "mjd_utc"]).reset_index(drop=True)
        trk_slow.to_pickle(trk_p)
        obs_slow.to_pickle(obs_p)

    if not obs_npz_p.exists():
        if obs_slow is None:
            obs_slow = pd.read_pickle(obs_p)
        uniq_codes, code_idx = np.unique(obs_slow["obs_code"].to_numpy(dtype=str), return_inverse=True)
        np.savez(
            obs_npz_p,
            trk_id=obs_slow["trk_id"].to_numpy(dtype=np.int64),
            mjd_utc=obs_slow["mjd_utc"].to_numpy(dtype=np.float64),
            ra_deg=obs_slow["ra_deg"].to_numpy(dtype=np.float64),
            dec_deg=obs_slow["dec_deg"].to_numpy(dtype=np.float64),
            mag=obs_slow["mag"].to_numpy(dtype=np.float32),
            obs_code_idx=code_idx.astype(np.int16),
            obs_codes_lut=uniq_codes.astype("U8"),
        )
        del obs_slow
        obs_slow = None

    seeds = extract_seeds(trk_slow)
    if args.test_seeds:
        wanted = {s.strip() for s in args.test_seeds.split(",") if s.strip()}
        seeds = [s for s in seeds if s["trksub"] in wanted]
    n_workers = min(args.workers, max(1, len(seeds)))
    print(f"[MultiNightHunt] Loaded {len(trk_slow):,} slow tracklets; running {len(seeds)} >=3-night seeds on {n_workers} workers...", flush=True)
    del trk_slow

    raw_cands: list[dict] = []
    with cf.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(trk_p), str(obs_npz_p), str(CACHE_DIR / "ObsCodes.html")),
    ) as ex:
        futs = {ex.submit(_process_seed, s): s for s in seeds}
        for k, fut in enumerate(cf.as_completed(futs), 1):
            res = fut.result()
            raw_cands.extend(res)
            if k in (1, 5, 10) or k % 20 == 0 or res or k == len(seeds):
                print(f"  [seeds] {k}/{len(seeds)} hits+={len(res)} total_raw={len(raw_cands)} ({time.time()-t0:.1f}s)", flush=True)

    # Deduplicate linkages sharing >=2 tracklets
    raw_cands.sort(key=lambda d: (d["n_oppositions"], d["n_nights"], -d["rms_arcsec"]), reverse=True)
    dedup: list[dict] = []
    used_sets: list[set[int]] = []
    needed_tids: set[int] = set()
    for c in raw_cands:
        s = set(c["trk_ids"])
        if any(len(s & u) >= 2 for u in used_sets):
            continue
        used_sets.append(s)
        needed_tids |= s
        dedup.append(c)
    if dedup:
        obs_full = pd.read_pickle(obs_p)
        obs_needed = obs_full[obs_full["trk_id"].isin(needed_tids)]
        obs_by_trk = {int(tid): g.copy() for tid, g in obs_needed.groupby("trk_id")}
        for c in dedup:
            c["obs_df"] = pd.concat([obs_by_trk[tid] for tid in c["trk_ids"]], ignore_index=True).sort_values("mjd_utc")
        del obs_full, obs_needed, obs_by_trk
    print(f"[Dedup] {len(raw_cands)} raw -> {len(dedup)} unique linkages", flush=True)

    if args.no_online:
        for c in dedup:
            el = c["elements"]
            print(f"  RECOVERED {c['seed_trksub']}@{c['seed_obs_code']} -> trksubs={sorted(set(c['trksubs']))} "
                  f"nights={c['app_night_counts']} n_obs={c['n_obs']} a={el['a']:.4f} e={el['e']:.4f} inc={el['inc']:.2f} rms={c['rms_arcsec']:.3f}\"")
        print(f"Done (--no-online) in {time.time()-t0:.1f}s")
        return

    # Local + Live vetting (MPCORB, brute-force outer MPCORB, MPChecker, SkyBoT, WAMO)
    mpcorb_df = load_mpcorb_df(CACHE_DIR / "MPCORB.DAT.gz", CACHE_DIR)
    outer_mp = mpcorb_df[(mpcorb_df["a"] > 4.5) | (mpcorb_df["a"] * (1.0 - mpcorb_df["e"]) > 4.0)].copy()
    r_mp0, v_mp0 = _elements_to_helio_icrs(
        outer_mp["a"].to_numpy(), outer_mp["e"].to_numpy(), outer_mp["inc_deg"].to_numpy(),
        outer_mp["node_deg"].to_numpy(), outer_mp["peri_deg"].to_numpy(), outer_mp["M_deg"].to_numpy(),
    )
    ep_mp = outer_mp["epoch_mjd"].to_numpy()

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

        # Brute-force outer MPCORB check when a > 4.5 AU
        if c["elements"]["a"] > 4.5:
            best_sep = 1e9
            best_des = ""
            for rep in (obs_df.iloc[0], obs_df.iloc[-1]):
                t1, rh1, _, _, _ = observer_states(np.array([float(rep["mjd_utc"])]), [str(rep["obs_code"])], obscodes)
                dt = float(t1[0]) - ep_mp
                rp, _ = kepler_propagate_vec(r_mp0, v_mp0, dt)
                vec = rp - rh1[0]
                dist = np.linalg.norm(vec, axis=1)
                ra_m = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
                dec_m = np.degrees(np.arcsin(np.clip(vec[:, 2] / dist, -1.0, 1.0)))
                rxm, rym = sky_residuals_arcsec(np.full(len(ra_m), float(rep["ra_deg"])), np.full(len(dec_m), float(rep["dec_deg"])), ra_m, dec_m)
                sepm = np.hypot(rxm, rym)
                j_b = int(np.argmin(sepm))
                if float(sepm[j_b]) < best_sep:
                    best_sep = float(sepm[j_b])
                    best_des = str(outer_mp.iloc[j_b]["desig"])
            c["outer_mpcorb_closest"] = {"desig": best_des, "sep_arcsec": best_sep}
            if best_sep < 60.0:
                c["novelty"] = f"KNOWN_OUTER_MPCORB:{best_des}"
                known_cands.append(c)
                continue

        # Live MPChecker & SkyBoT at opp 1 & opp N (must succeed cleanly)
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

        # Live WAMO check
        try:
            w_ok, trksubs_payload, w_info = _check_wamo_and_blocks(c, obs_df)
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

    # Export NEW candidates (skip CAND_002 already exported as CAND_002_mpc_id.json)
    new_exported = []
    mn_idx = 0
    for c in novel_cands:
        pairs_set = set(zip(c["trksubs"], c["obs_codes"]))
        if pairs_set == {("tnoa016", "X05"), ("3199020", "T09")}:
            c["already_exported"] = "CAND_002"
            continue
        mn_idx += 1
        label = f"MN_{mn_idx:03d}"
        c["export_label"] = label
        export_mpc_bundle(c, CAND_DIR, label)
        _write_mpc_json(c, c["wamo_trksubs_payload"], PLANETS_DIR / f"{label}_mpc_id.json")
        new_exported.append(label)

    out_obj = {
        "runtime_s": round(time.time() - t0, 1),
        "n_seeds": len(seeds),
        "n_raw": len(raw_cands),
        "n_dedup": len(dedup),
        "n_known_or_rejected": len(known_cands),
        "n_novel_mpc_compliant": len(novel_cands),
        "new_exported": new_exported,
        "novel_candidates": [{k: v for k, v in c.items() if k != "obs_df"} for c in novel_cands],
        "rejected_summary": [
            {
                "seed_trksub": c["seed_trksub"],
                "trksubs": sorted(set(c["trksubs"])),
                "novelty": c["novelty"],
            }
            for c in known_cands
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "multinight_hunt_candidates.json").write_text(json.dumps(out_obj, indent=2, default=str))
    print(
        f"\nMulti-night hunt finished in {time.time()-t0:.1f}s: "
        f"{len(novel_cands)} MPC-compliant novel ({len(new_exported)} new exported: {new_exported}) -> outputs/multinight_hunt_candidates.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
