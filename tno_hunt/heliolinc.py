"""HelioLinC same-opposition tracklet linker (Stage A) and DE440 multi-opposition attributor (Stage B)."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .mpc_data import load_obscodes
from .orbit import (
    GM_SUN,
    build_or_load_de440_splines,
    fit_orbit_2body,
    fit_orbit_nbody,
    helio_to_bary,
    kepler_propagate_vec,
    observer_states,
    predict_sky_nbody,
    propagate_nbody,
    radec_to_unit_and_rate,
    sky_residuals_arcsec,
    tracklet_to_helio_states,
)

# Default hypothesis grids (r0 in AU, rdot0 in AU/d)
TNO_R_GRID = [12.0, 15.0, 19.0, 24.0, 30.0, 36.0, 42.0, 49.0, 57.0, 67.0, 78.0, 92.0]
TNO_RDOT_GRID = [-0.002, 0.0, 0.002]

OUTER_R_GRID = [3.6, 4.1, 4.7, 5.3, 6.1, 7.2, 8.8]
OUTER_RDOT_GRID = [-0.006, -0.002, 0.002, 0.006]


def _default_hypotheses(mode: str = "all") -> list[tuple[float, float]]:
    hyps: list[tuple[float, float]] = []
    if mode in ("all", "tno"):
        for r0 in TNO_R_GRID:
            for rd in TNO_RDOT_GRID:
                hyps.append((r0, rd))
    if mode in ("all", "outer"):
        for r0 in OUTER_R_GRID:
            for rd in OUTER_RDOT_GRID:
                hyps.append((r0, rd))
    return hyps


def _cluster_from_tree(coords: np.ndarray, min_pts: int = 2) -> list[tuple[int, ...]]:
    """Emit all normalized radius-1.0 pairs plus ball clusters of size >= 3 so noise neighbors never hide true pairs."""
    tree = cKDTree(coords)
    seen: set[tuple[int, ...]] = set()
    clusters: list[tuple[int, ...]] = []

    if min_pts <= 2:
        for i, j in tree.query_pairs(r=1.0):
            key = (i, j) if i < j else (j, i)
            if key not in seen:
                seen.add(key)
                clusters.append(key)

    nbrs = tree.query_ball_tree(tree, r=1.0)
    for lst in nbrs:
        if 3 <= len(lst) <= 12:
            key = tuple(sorted(lst))
            if key not in seen:
                seen.add(key)
                clusters.append(key)

    clusters.sort(key=len, reverse=True)
    return clusters


def link_window_stage_a(
    win_trk: pd.DataFrame,
    obs_by_trk: dict[int, pd.DataFrame],
    obscodes_map: dict,
    mode: str = "all",
    min_span_d: float = 4.0,
    rms_max: float = 0.60,
    max_resid: float = 1.20,
) -> list[dict]:
    """Run HelioLinC Stage A clustering + 2-body orbit verification on one opposition window."""
    if len(win_trk) < 2:
        return []

    win_trk = win_trk.reset_index(drop=True)
    t_tdb, obs_r_h, obs_v_h, _, _ = observer_states(
        win_trk["t_mean_mjd"].to_numpy(dtype=np.float64),
        win_trk["obs_code"].to_numpy(dtype=str),
        obscodes_map,
    )
    u_vec, udot = radec_to_unit_and_rate(
        win_trk["ra_deg"].to_numpy(dtype=np.float64),
        win_trk["dec_deg"].to_numpy(dtype=np.float64),
        win_trk["dra_cosdec_deg_d"].to_numpy(dtype=np.float64),
        win_trk["ddec_deg_d"].to_numpy(dtype=np.float64),
    )
    trk_ids = win_trk["trk_id"].to_numpy(dtype=np.int64)
    rates = win_trk["rate_arcsec_hr"].to_numpy(dtype=np.float64)
    t_ref = float(np.median(t_tdb))

    # Precompute observer_states ONCE for all raw observations in this window
    win_obs_df = pd.concat([obs_by_trk[int(tid)] for tid in trk_ids], ignore_index=True)
    wo_tdb, wo_rh, _, _, _ = observer_states(
        win_obs_df["mjd_utc"].to_numpy(dtype=np.float64),
        win_obs_df["obs_code"].to_numpy(dtype=str),
        obscodes_map,
    )
    win_obs_df["_tdb"] = wo_tdb
    win_obs_df["_rx"] = wo_rh[:, 0]
    win_obs_df["_ry"] = wo_rh[:, 1]
    win_obs_df["_rz"] = wo_rh[:, 2]
    obs_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for tid_k, g in win_obs_df.groupby("trk_id"):
        obs_arrays[int(tid_k)] = (
            g["_tdb"].to_numpy(dtype=np.float64),
            g[["_rx", "_ry", "_rz"]].to_numpy(dtype=np.float64),
            g["ra_deg"].to_numpy(dtype=np.float64),
            g["dec_deg"].to_numpy(dtype=np.float64),
        )

    # Candidate tracklet sets mapped to best (spread, seed_r, seed_v)
    candidate_seeds: dict[tuple[int, ...], tuple[float, np.ndarray, np.ndarray]] = {}

    for r0, rdot0 in _default_hypotheses(mode):
        # Gate by physical sky rate range at distance r0
        if r0 >= 24.0:
            rate_mask = rates <= 6.5
        elif r0 >= 12.0:
            rate_mask = rates <= 10.0
        else:
            rate_mask = (rates >= 4.0) & (rates <= 25.0)
        sub_idx = np.flatnonzero(rate_mask)
        if len(sub_idx) < 2:
            continue

        r_vec, v_vec, t_emit, valid = tracklet_to_helio_states(
            t_tdb[sub_idx], u_vec[sub_idx], udot[sub_idx], obs_r_h[sub_idx], obs_v_h[sub_idx], r0, rdot0
        )
        idx_v = sub_idx[valid]
        if len(idx_v) < 2:
            continue

        r_vec = r_vec[valid]
        v_vec = v_vec[valid]
        t_emit = t_emit[valid]
        dt = t_ref - t_emit
        r_ref, v_ref = kepler_propagate_vec(r_vec, v_vec, dt)

        # Phase-space tolerances scaled with r0 and astrometric udot noise floor
        dr_tol = max(0.007 * r0, 0.045)
        v_circ = math.sqrt(GM_SUN / r0)
        dv_tol = max(0.60 * v_circ, 0.0024) if r0 >= 12.0 else max(0.28 * v_circ, 0.0013)
        coords = np.hstack([r_ref / dr_tol, v_ref / dv_tol])

        clusters = _cluster_from_tree(coords, min_pts=2)
        for cl in clusters:
            orig_idx = [int(idx_v[j]) for j in cl]
            t_sub = t_tdb[orig_idx]
            span = float(np.max(t_sub) - np.min(t_sub))
            if span < min_span_d:
                continue
            # Require distinct nights (gap >= 0.6 d)
            n_nights = int(np.sum(np.diff(np.sort(t_sub)) > 0.6)) + 1
            if n_nights < 2:
                continue

            key = tuple(sorted(int(trk_ids[k]) for k in orig_idx))
            seed_r = np.mean(r_ref[list(cl)], axis=0)
            seed_v = np.mean(v_ref[list(cl)], axis=0)
            spread = float(np.linalg.norm(np.std(coords[list(cl)], axis=0)))
            if key not in candidate_seeds or spread < candidate_seeds[key][0]:
                candidate_seeds[key] = (spread, seed_r, seed_v)

    # Fit each unique candidate cluster with 2-body LM using precomputed arrays
    from .orbit import predict_sky_2body
    linkages: list[dict] = []
    # Sort longest clusters first, then tightest 6D spread
    sorted_keys = sorted(candidate_seeds.keys(), key=lambda k: (-len(k), candidate_seeds[k][0]))
    claimed_pairs: set[tuple[int, int]] = set()

    for key in sorted_keys:
        if len(key) == 2 and key in claimed_pairs:
            continue
        _, seed_r, seed_v = candidate_seeds[key]
        obs_tdb = np.concatenate([obs_arrays[tid][0] for tid in key])
        obs_r_o = np.vstack([obs_arrays[tid][1] for tid in key])
        ra_o = np.concatenate([obs_arrays[tid][2] for tid in key])
        dec_o = np.concatenate([obs_arrays[tid][3] for tid in key])

        # Clamp seed velocity to bound manifold (<= 0.90 * v_esc) so LM never starts unbound
        r_sn = max(float(np.linalg.norm(seed_r)), 1.0)
        v_sn = float(np.linalg.norm(seed_v))
        v_cap = 0.90 * math.sqrt(2.0 * GM_SUN / r_sn)
        if v_sn > v_cap:
            seed_v = seed_v * (v_cap / v_sn)

        # Fast 0.05 ms sky pre-screen before running nonlinear LM
        ra_s, dec_s = predict_sky_2body(seed_r, seed_v, t_ref, obs_tdb, obs_r_o)
        rx_s, ry_s = sky_residuals_arcsec(ra_o, dec_o, ra_s, dec_s)
        if np.max(np.hypot(rx_s, ry_s)) > 360.0:
            continue

        try:
            fit = fit_orbit_2body(
                obs_tdb, ra_o, dec_o, obs_r_o, seed_r, seed_v, t_ref,
                max_nfev=45, bound_prior=True, short_arc_prior=True,
            )
        except Exception:
            continue

        el = fit["elements"]
        if (
            fit["rms_arcsec"] <= rms_max
            and fit["max_resid_arcsec"] <= max_resid
            and el["e"] < 0.98
            and el["q"] > 1.0
            and np.isfinite(el["a"])
            and el["a"] > 1.5
        ):
            linkages.append({
                "trk_ids": list(key),
                "n_tracklets": len(key),
                "n_obs": len(obs_tdb),
                "span_d": float(obs_tdb.max() - obs_tdb.min()),
                "t_ref": t_ref,
                "r_helio_vec": fit["r_helio_vec"],
                "v_helio_vec": fit["v_helio_vec"],
                "elements": el,
                "rms_arcsec": fit["rms_arcsec"],
                "max_resid_arcsec": fit["max_resid_arcsec"],
            })
            # Mark all 2-subsets as covered
            for a_i in range(len(key)):
                for b_i in range(a_i + 1, len(key)):
                    claimed_pairs.add((key[a_i], key[b_i]))

    # Deduplicate overlapping linkages, keeping highest (n_tracklets, -rms)
    linkages.sort(key=lambda d: (d["n_tracklets"], -d["rms_arcsec"]), reverse=True)
    kept: list[dict] = []
    used_trks: set[int] = set()
    for lk in linkages:
        s = set(lk["trk_ids"])
        if len(s & used_trks) >= 2:
            continue
        kept.append(lk)
        used_trks |= s
    return kept


def _estimate_H(mag: float, r_helio: float, delta_obs: float) -> float:
    if not (np.isfinite(mag) and r_helio > 0 and delta_obs > 0):
        return np.nan
    return float(mag - 5.0 * math.log10(r_helio * delta_obs))


def attribute_stage_b(
    stage_a_link: dict,
    all_trk: pd.DataFrame,
    obs_by_trk: dict[int, pd.DataFrame],
    obscodes_map: dict,
    min_opp_gap_d: float = 180.0,
    max_opp_gap_d: float = 1500.0,
    rms_final_max: float = 0.45,
    max_resid_final: float = 1.00,
    obs_state_cache: dict | None = None,
) -> list[dict]:
    """Attribute other-opposition ITF tracklets to a Stage-A linkage via 9-orbit bound DE440 LOV."""
    splines = build_or_load_de440_splines()
    seed_ids = stage_a_link["trk_ids"]
    obs_seed = pd.concat([obs_by_trk[tid] for tid in seed_ids], ignore_index=True)

    t_ref = stage_a_link["t_ref"]
    r_h0_vec = np.asarray(stage_a_link["r_helio_vec"], dtype=np.float64)
    v_h0_vec = np.asarray(stage_a_link["v_helio_vec"], dtype=np.float64)
    r_h0 = float(np.linalg.norm(r_h0_vec))

    # Estimate seed absolute magnitude H
    delta0 = max(0.5, r_h0 - 1.0)
    seed_mags = obs_seed["mag"].dropna().to_numpy(dtype=np.float64)
    H_seed = _estimate_H(float(np.median(seed_mags)), r_h0, delta0) if len(seed_mags) else np.nan

    # Generate 9 bound trial states spanning radial/transverse-speed LOV uncertainty
    r_hat = r_h0_vec / max(r_h0, 1e-9)
    vr_val = float(np.dot(v_h0_vec, r_hat))
    v_r = vr_val * r_hat
    v_t = v_h0_vec - v_r

    lov_scales = [
        (1.0, 1.0), (1.0, 0.94), (1.0, 1.06), (1.0, 0.85), (1.0, 1.15),
        (0.92, 1.0), (1.08, 1.0), (0.86, 1.05), (1.14, 0.95),
    ]
    lov_helio: list[tuple[np.ndarray, np.ndarray]] = []
    lov_bary: list[tuple[np.ndarray, np.ndarray]] = []
    for r_sc, vt_sc in lov_scales:
        r_tr = r_h0_vec * r_sc
        v_tr = v_r + v_t * vt_sc
        rn = float(np.linalg.norm(r_tr))
        v2 = float(np.dot(v_tr, v_tr))
        if v2 < 1.95 * GM_SUN / max(rn, 1.0) and rn > 1.2:
            rb_tr, vb_tr = helio_to_bary(r_tr, v_tr, t_ref)
            lov_helio.append((r_tr, v_tr))
            lov_bary.append((rb_tr, vb_tr))
    if not lov_bary:
        rb0, vb0 = helio_to_bary(r_h0_vec, v_h0_vec, t_ref)
        lov_helio.append((r_h0_vec, v_h0_vec))
        lov_bary.append((rb0, vb0))

    # Select candidate other-opposition tracklets within +/- max_opp_gap_d (4 yr)
    other = all_trk[~all_trk["trk_id"].isin(seed_ids)].copy()
    dt_opp = np.abs(other["t_mean_mjd"] - t_ref)
    other = other[(dt_opp >= min_opp_gap_d) & (dt_opp <= max_opp_gap_d)]
    if other.empty:
        return []

    t_min_o = float(other["t_mean_mjd"].min()) - 5.0
    t_max_o = float(other["t_mean_mjd"].max()) + 5.0
    t_grid_tdb = np.arange(t_min_o, t_max_o + 10.0, 20.0, dtype=np.float64)
    earth_helio_grid = splines["earth_obs"]["pos"](t_grid_tdb) - splines["sun"]["pos"](t_grid_tdb)

    lov_grid_xyz = []
    for idx_s, (rh_s, vh_s) in enumerate(lov_helio):
        try:
            r_rep = np.broadcast_to(rh_s, (len(t_grid_tdb), 3))
            v_rep = np.broadcast_to(vh_s, (len(t_grid_tdb), 3))
            pos_g, _ = kepler_propagate_vec(r_rep, v_rep, t_grid_tdb - t_ref)
            vec_g = pos_g - earth_helio_grid
            dist_g = np.linalg.norm(vec_g, axis=1)
            ra_g = np.degrees(np.arctan2(vec_g[:, 1], vec_g[:, 0])) % 360.0
            dec_g = np.degrees(np.arcsin(np.clip(vec_g[:, 2] / dist_g, -1.0, 1.0)))
            lov_grid_xyz.append((idx_s, t_grid_tdb, ra_g, dec_g))
        except Exception:
            continue

    if not lov_grid_xyz:
        return []

    # Spatial filter against all 9 LOV curves + track best matching LOV index per tracklet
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
    for idx_s, tg, rag, decg in lov_grid_xyz:
        ux = np.interp(o_t, tg, np.cos(np.radians(decg)) * np.cos(np.radians(rag)))
        uy = np.interp(o_t, tg, np.cos(np.radians(decg)) * np.sin(np.radians(rag)))
        uz = np.interp(o_t, tg, np.sin(np.radians(decg)))
        ug = np.stack([ux, uy, uz], axis=-1)
        ug /= np.maximum(np.linalg.norm(ug, axis=1, keepdims=True), 1e-12)
        dots = np.clip(np.einsum("ij,ij->i", o_u, ug), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(dots))
        better = ang_deg < min_ang
        best_lov_idx[better] = idx_s
        min_ang[better] = ang_deg[better]

    sky_tol_deg = 4.5 if r_h0 >= 12.0 else 12.0
    rate_tol_arcsec_hr = 3.0 if r_h0 >= 12.0 else 5.5

    other["lov_ang_deg"] = min_ang
    other["best_lov_idx"] = best_lov_idx
    cand_df = other[other["lov_ang_deg"] <= sky_tol_deg].copy()
    if cand_df.empty:
        return []

    # Fast 2-body rate consistency vs each tracklet's best-matching LOV state (advancing Earth +0.05d)
    from .orbit import predict_sky_2body
    tube_df = other[other["lov_ang_deg"] <= sky_tol_deg + 2.0].copy()
    has_pre = "_tdb" in other.columns and "_rhx" in other.columns
    if has_pre:
        c_tdb = cand_df["_tdb"].to_numpy(dtype=np.float64)
        c_r_h = cand_df[["_rhx", "_rhy", "_rhz"]].to_numpy(dtype=np.float64)
        other_tdb = tube_df["_tdb"].to_numpy(dtype=np.float64)
        other_rh = tube_df[["_rhx", "_rhy", "_rhz"]].to_numpy(dtype=np.float64)
    else:
        cand_mjd = cand_df["t_mean_mjd"].to_numpy(dtype=np.float64)
        cand_codes = cand_df["obs_code"].to_numpy(dtype=str)
        c_tdb, c_r_h, _, _, _ = observer_states(cand_mjd, cand_codes, obscodes_map)
        tube_mjd = tube_df["t_mean_mjd"].to_numpy(dtype=np.float64)
        tube_codes = tube_df["obs_code"].to_numpy(dtype=str)
        other_tdb, other_rh, _, _, _ = observer_states(tube_mjd, tube_codes, obscodes_map)

    c_tdb_plus = c_tdb + 0.05
    d_earth = (
        (splines["earth_obs"]["pos"](c_tdb_plus) - splines["sun"]["pos"](c_tdb_plus))
        - (splines["earth_obs"]["pos"](c_tdb) - splines["sun"]["pos"](c_tdb))
    )
    c_r_h_plus = c_r_h + d_earth
    dv_sky = np.full(len(cand_df), 999.0, dtype=np.float64)
    obs_vra = cand_df["dra_cosdec_deg_d"].to_numpy(dtype=np.float64) * 3600.0 / 24.0
    obs_vdec = cand_df["ddec_deg_d"].to_numpy(dtype=np.float64) * 3600.0 / 24.0

    lov_arr = cand_df["best_lov_idx"].to_numpy(dtype=int)
    for idx_s in np.unique(lov_arr):
        m = lov_arr == idx_s
        rh_s, vh_s = lov_helio[int(idx_s)]
        ra_p0, dec_p0 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb[m], c_r_h[m])
        ra_p1, dec_p1 = predict_sky_2body(rh_s, vh_s, t_ref, c_tdb_plus[m], c_r_h_plus[m])
        pred_vra = (((ra_p1 - ra_p0 + 180.0) % 360.0) - 180.0) / 0.05 * np.cos(np.radians(dec_p0)) * 3600.0 / 24.0
        pred_vdec = (dec_p1 - dec_p0) / 0.05 * 3600.0 / 24.0
        dv_sky[m] = np.hypot(obs_vra[m] - pred_vra, obs_vdec[m] - pred_vdec)

    cand_df = cand_df[dv_sky <= rate_tol_arcsec_hr].copy()
    if cand_df.empty:
        return []

    cand_df = cand_df.sort_values("lov_ang_deg").head(15)

    other_ra = tube_df["ra_deg"].to_numpy(dtype=np.float64)
    other_dec = tube_df["dec_deg"].to_numpy(dtype=np.float64)
    other_tids = tube_df["trk_id"].to_numpy(dtype=np.int64)
    other_mags = tube_df["mean_mag"].to_numpy(dtype=np.float64)

    if obs_state_cache is None:
        obs_state_cache = {}

    def _get_trk_obs(tid_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cached = obs_state_cache.get(tid_k)
        if cached is None:
            g = obs_by_trk[tid_k]
            t_tr, rh_tr, _, rb_tr, _ = observer_states(
                g["mjd_utc"].to_numpy(dtype=np.float64),
                g["obs_code"].to_numpy(dtype=str),
                obscodes_map,
            )
            cached = (
                t_tr,
                rh_tr,
                rb_tr,
                g["ra_deg"].to_numpy(dtype=np.float64),
                g["dec_deg"].to_numpy(dtype=np.float64),
            )
            obs_state_cache[tid_k] = cached
        return cached

    def _gather_obs(tids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        parts = [_get_trk_obs(i) for i in tids]
        return (
            np.concatenate([p[0] for p in parts]),
            np.vstack([p[1] for p in parts]),
            np.vstack([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]),
            np.concatenate([p[4] for p in parts]),
        )

    def _fit_2body_ids(tids: list[int], s_rh: np.ndarray, s_vh: np.ndarray, max_nfev: int = 30) -> dict | None:
        t_tr, rh_tr, _, ra_tr, dec_tr = _gather_obs(tids)
        try:
            return fit_orbit_2body(
                t_tr, ra_tr, dec_tr, rh_tr, s_rh, s_vh, t_ref,
                max_nfev=max_nfev, bound_prior=True, short_arc_prior=False,
            )
        except Exception:
            return None

    def _fit_nbody_ids(tids: list[int], s_rh: np.ndarray, s_vh: np.ndarray) -> dict | None:
        t_tr, _, rb_tr, ra_tr, dec_tr = _gather_obs(tids)
        r_sb, v_sb = helio_to_bary(s_rh, s_vh, t_ref)
        try:
            return fit_orbit_nbody(
                t_tr, ra_tr, dec_tr, rb_tr, r_sb, v_sb, t_ref, max_nfev=35,
            )
        except Exception:
            return None

    pf1_max = 5.0 if r_h0 >= 12.0 else 15.0
    pf2_max = 2.5 if r_h0 >= 12.0 else 75.0

    accepted_trks: list[int] | None = None
    cur_r: np.ndarray | None = None
    cur_v: np.ndarray | None = None
    cur_fit: dict | None = None

    for row in cand_df.itertuples():
        tid1 = int(row.trk_id)
        tids_3 = list(seed_ids) + [tid1]
        # Primary seed: nominal Stage-A state on Year-1 LOS
        pf1 = _fit_2body_ids(tids_3, lov_helio[0][0], lov_helio[0][1], max_nfev=25)
        if pf1 is None or pf1["rms_arcsec"] > pf1_max or pf1["elements"]["e"] >= 0.96 or pf1["elements"]["q"] <= 1.0:
            continue
        if np.isfinite(H_seed) and np.isfinite(row.mean_mag):
            H_c1 = _estimate_H(float(row.mean_mag), pf1["elements"]["r_helio"], max(0.5, pf1["elements"]["r_helio"] - 1.0))
            if np.isfinite(H_c1) and abs(H_c1 - H_seed) > 1.8:
                continue

        # Fast 2-body prediction across LOV tube tracklets to confirm 4th tracklet BEFORE 9-body fit
        ra_l, dec_l = predict_sky_2body(pf1["r_helio_vec"], pf1["v_helio_vec"], t_ref, other_tdb, other_rh)
        rxl, ryl = sky_residuals_arcsec(other_ra, other_dec, ra_l, dec_l)
        seps = np.hypot(rxl, ryl)
        close_idx = np.flatnonzero((seps <= 1200.0) & (other_tids != tid1))
        if len(close_idx) == 0:
            continue
        close_idx = close_idx[np.argsort(seps[close_idx])][:5]

        for j in close_idx:
            tid2 = int(other_tids[j])
            mag2 = float(other_mags[j])
            if np.isfinite(H_seed) and np.isfinite(mag2):
                H_c2 = _estimate_H(mag2, pf1["elements"]["r_helio"], max(0.5, pf1["elements"]["r_helio"] - 1.0))
                if np.isfinite(H_c2) and abs(H_c2 - H_seed) > 1.8:
                    continue
            trial_4 = list(seed_ids) + [tid1, tid2]
            pf2 = _fit_2body_ids(trial_4, pf1["r_helio_vec"], pf1["v_helio_vec"], max_nfev=45)
            if pf2 is None or pf2["rms_arcsec"] > pf2_max or pf2["elements"]["e"] >= 0.96 or pf2["elements"]["q"] <= 1.0:
                continue
            nf = _fit_nbody_ids(trial_4, pf2["r_helio_vec"], pf2["v_helio_vec"])
            if nf is None:
                continue
            el_n = nf["elements"]
            if (
                nf["rms_arcsec"] <= rms_final_max
                and nf["max_resid_arcsec"] <= max_resid_final
                and el_n["e"] < 0.95
                and el_n["q"] > 1.0
            ):
                accepted_trks = trial_4
                cur_r = nf["r_bary_vec"]
                cur_v = nf["v_bary_vec"]
                cur_fit = nf
                for j_ex in close_idx:
                    tid_ex = int(other_tids[j_ex])
                    if tid_ex in accepted_trks:
                        continue
                    cur_rh_e = cur_r - splines["sun"]["pos"](t_ref)
                    cur_vh_e = cur_v - splines["sun"]["vel"](t_ref)
                    pf_e = _fit_2body_ids(accepted_trks + [tid_ex], cur_rh_e, cur_vh_e, max_nfev=45)
                    if pf_e is None or pf_e["rms_arcsec"] > pf2_max:
                        continue
                    nf_e = _fit_nbody_ids(accepted_trks + [tid_ex], pf_e["r_helio_vec"], pf_e["v_helio_vec"])
                    if (
                        nf_e is not None
                        and nf_e["rms_arcsec"] <= rms_final_max
                        and nf_e["max_resid_arcsec"] <= max_resid_final
                        and nf_e["elements"]["e"] < 0.95
                        and nf_e["elements"]["q"] > 1.0
                    ):
                        accepted_trks = accepted_trks + [tid_ex]
                        cur_r = nf_e["r_bary_vec"]
                        cur_v = nf_e["v_bary_vec"]
                        cur_fit = nf_e
                break
        if cur_fit is not None:
            break

    if cur_fit is None or accepted_trks is None:
        return []

    # Enforce MPC anti-false-positive rule: >= 4 tracklets, >= 10 obs, and (>= 3 opps OR >= 2 opps each with >= 2 trks)
    trk_mjds = np.sort(all_trk[all_trk["trk_id"].isin(accepted_trks)]["t_mean_mjd"].to_numpy(dtype=np.float64))
    opp_counts = [1]
    for dt_gap in np.diff(trk_mjds):
        if dt_gap > 150.0:
            opp_counts.append(1)
        else:
            opp_counts[-1] += 1
    n_opp = len(opp_counts)
    n_opps_ge2 = sum(1 for cnt in opp_counts if cnt >= 2)

    obs_all = pd.concat([obs_by_trk[i] for i in accepted_trks], ignore_index=True).sort_values("mjd_utc")
    if n_opp < 2 or len(accepted_trks) < 4 or len(obs_all) < 10 or (n_opp < 3 and n_opps_ge2 < 2):
        return []
    mjd_sorted = np.sort(obs_all["mjd_utc"].to_numpy(dtype=np.float64))

    mags = obs_all["mag"].dropna().to_numpy(dtype=np.float64)
    h_est = _estimate_H(float(np.median(mags)), cur_fit["elements"]["r_helio"], max(0.5, cur_fit["elements"]["r_helio"] - 1.0)) if len(mags) else np.nan
    mag_std = float(np.std(mags)) if len(mags) >= 2 else 0.0
    if mag_std > 1.2:
        return []

    return [{
        "trk_ids": accepted_trks,
        "trksubs": [str(obs_by_trk[i]["trksub"].iloc[0]) for i in accepted_trks],
        "obs_codes": [str(obs_by_trk[i]["obs_code"].iloc[0]) for i in accepted_trks],
        "n_oppositions": n_opp,
        "n_tracklets": len(accepted_trks),
        "n_obs": len(obs_all),
        "span_yr": float((mjd_sorted[-1] - mjd_sorted[0]) / 365.25),
        "t_ref": t_ref,
        "r_bary_vec": cur_r.tolist(),
        "v_bary_vec": cur_v.tolist(),
        "elements": cur_fit["elements"],
        "rms_arcsec": cur_fit["rms_arcsec"],
        "max_resid_arcsec": cur_fit["max_resid_arcsec"],
        "H_est": h_est,
        "mag_std": mag_std,
        "obs_df": obs_all,
    }]
