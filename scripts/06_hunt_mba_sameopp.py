"""Step 8: Same-opposition >=4-night (>=10-day) Main-Belt ITF linker via HelioLinC + DE440."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.mpc_data import CACHE_DIR, load_obscodes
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
    propagate_nbody,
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

# Reuse pure-NumPy cache builder and MPC vetting/export helpers from 05_hunt_mba_seeds
_MOD05_SPEC = importlib.util.spec_from_file_location(
    "hunt_mba_05", str(Path(__file__).resolve().parent / "05_hunt_mba_seeds.py")
)
_MOD05 = importlib.util.module_from_spec(_MOD05_SPEC)
_MOD05_SPEC.loader.exec_module(_MOD05)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"
CAND_DIR = OUT_DIR / "candidates"
PLANETS_DIR = Path(r"C:\Users\brand\Documents\planets")

MBA_R_GRID = [1.85, 2.02, 2.20, 2.40, 2.62, 2.86, 3.12, 3.42]
MBA_RDOT_GRID = [-0.005, -0.002, 0.001, 0.004]


class MBADataStore:
    """In-memory pure-NumPy store for vectorized tracklet & observation access."""

    def __init__(self, trk_npz: Path, obs_npz: Path, meta_pkl: Path, obscodes: dict):
        with np.load(trk_npz, allow_pickle=False) as zt:
            self.trk_id = zt["trk_id"].copy()
            self.t_mean_mjd = zt["t_mean_mjd"].copy()
            self.ra_deg = zt["ra_deg"].copy()
            self.dec_deg = zt["dec_deg"].copy()
            self.dra_deg_d = zt["dra_cosdec_deg_d"].copy()
            self.ddec_deg_d = zt["ddec_deg_d"].copy()
            self.rate = zt["rate_arcsec_hr"].copy()
            self.mean_mag = zt["mean_mag"].copy()
            self.tdb = zt["tdb"].copy()
            self.rh = zt["rh"].copy()
            self.night = zt["night"].copy()
            self.grp_id = zt["grp_id"].copy()
            self.obs_cidx = zt["obs_cidx"].copy()

        with np.load(obs_npz, allow_pickle=False) as zo:
            self.o_tids = zo["trk_id"].copy()
            self.o_mjd = zo["mjd_utc"].copy()
            self.o_ra = zo["ra_deg"].copy()
            self.o_dec = zo["dec_deg"].copy()
            self.o_mag = zo["mag"].copy()
            self.o_cidx = zo["obs_code_idx"].copy()

        with open(meta_pkl, "rb") as f:
            meta = pickle.load(f)
        self.clut = meta["obs_codes_lut"]
        self.grp_names = meta["grp_names"]
        self.obscodes = obscodes
        self.extra_obs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.obs_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_obs_arrays(self, tid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if tid in self.extra_obs:
            return self.extra_obs[tid]
        lo = int(np.searchsorted(self.o_tids, tid, side="left"))
        hi = int(np.searchsorted(self.o_tids, tid, side="right"))
        return (
            self.o_mjd[lo:hi],
            self.o_ra[lo:hi],
            self.o_dec[lo:hi],
            self.o_mag[lo:hi],
            self.o_cidx[lo:hi],
            self.clut[self.o_cidx[lo:hi]],
        )

    def gather_obs(self, tids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        parts = []
        for tid in tids:
            cached = self.obs_cache.get(tid)
            if cached is None:
                mjd, ra, dec, _, _, codes = self.get_obs_arrays(tid)
                t_tr, rh_tr, _, rb_tr, _ = observer_states(mjd, codes, self.obscodes)
                cached = (t_tr, rh_tr, rb_tr, ra, dec)
                self.obs_cache[tid] = cached
            parts.append(cached)
        return (
            np.concatenate([p[0] for p in parts]),
            np.vstack([p[1] for p in parts]),
            np.vstack([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]),
            np.concatenate([p[4] for p in parts]),
        )


def _passes_night_tilt(store: MBADataStore, nf: dict, tids: list[int], max_tilt: float = 0.25) -> bool:
    t_tr, _, rb_tr, ra_tr, dec_tr = store.gather_obs(tids)
    ra_p, dec_p = predict_sky_nbody(nf["r_bary_vec"], nf["v_bary_vec"], float(nf["t_ref"]), t_tr, rb_tr)
    rx, ry = sky_residuals_arcsec(ra_tr, dec_tr, ra_p, dec_p)
    mjds_all = np.concatenate([store.get_obs_arrays(tid)[0] for tid in tids])
    nights = np.floor(mjds_all).astype(np.int64)
    for n in np.unique(nights):
        m = nights == n
        if int(np.sum(m)) >= 2:
            if math.hypot(float(np.mean(rx[m])), float(np.mean(ry[m]))) > max_tilt:
                return False
    return True


def find_sameopp_mba_4nighters(
    store: MBADataStore,
    w_lo: float,
    w_hi: float,
    max_per_hyp: int = 250,
    verbose: bool = True,
) -> list[dict]:
    """Run HelioLinC 32-hypothesis MBA search + iterative attribution + 9-body DE440 verification."""
    t0 = time.perf_counter()
    splines = build_or_load_de440_splines()

    win_idx = np.flatnonzero((store.t_mean_mjd >= w_lo) & (store.t_mean_mjd <= w_hi))
    if len(win_idx) < 4:
        return []

    t_mid = float(np.median(store.t_mean_mjd[win_idx]))
    w_mjd = store.t_mean_mjd[win_idx]
    w_tdb = store.tdb[win_idx]
    w_rh = store.rh[win_idx]
    w_nights = store.night[win_idx]
    w_tids = store.trk_id[win_idx]

    # Precompute observer velocity once for window tracklets
    _, _, w_vh, _, _ = observer_states(w_mjd, store.clut[store.obs_cidx[win_idx]], store.obscodes)
    u_vec, udot = radec_to_unit_and_rate(
        store.ra_deg[win_idx], store.dec_deg[win_idx],
        store.dra_deg_d[win_idx], store.ddec_deg_d[win_idx],
    )

    dr_tol = 0.008
    dv_tol = 0.0006
    seen_clusters: set[tuple[int, ...]] = set()
    cluster_list: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]] = []  # (local_indices, r0, r_init, v_init)

    v_circ2_by_r0 = {}
    for r0 in MBA_R_GRID:
        v_circ2 = GM_SUN / r0
        for rdot0 in MBA_RDOT_GRID:
            r_v, v_v, t_em, ok = tracklet_to_helio_states(w_tdb, u_vec, udot, w_rh, w_vh, r0, rdot0)
            v2 = np.einsum("ij,ij->i", v_v, v_v)
            ok &= (v2 > 0.35 * v_circ2) & (v2 < 1.65 * v_circ2)
            valid_loc = np.flatnonzero(ok)
            if len(valid_loc) < 3:
                continue
            r_prop, v_prop = kepler_propagate_vec(r_v[valid_loc], v_v[valid_loc], t_mid - t_em[valid_loc])
            coords = np.hstack([r_prop / dr_tol, v_prop / dv_tol])
            tree = cKDTree(coords)
            nbrs = tree.query_ball_tree(tree, r=1.0)
            hyp_cnt = 0
            for lst in nbrs:
                if not (3 <= len(lst) <= 12):
                    continue
                loc_arr = valid_loc[np.array(lst, dtype=np.int64)]
                n_uniq = len(set(w_nights[loc_arr].tolist()))
                if n_uniq < 3:
                    continue
                span_d = float(w_mjd[loc_arr].max() - w_mjd[loc_arr].min())
                if span_d < 4.0:
                    continue
                key = tuple(sorted(int(x) for x in loc_arr))
                if key in seen_clusters:
                    continue
                seen_clusters.add(key)
                c_pos = np.flatnonzero(np.isin(valid_loc, loc_arr))
                r_init = np.mean(r_prop[c_pos], axis=0)
                v_init = np.mean(v_prop[c_pos], axis=0)
                cluster_list.append((loc_arr, r0, r_init, v_init))
                hyp_cnt += 1
                if hyp_cnt >= max_per_hyp:
                    break

    cluster_list.sort(key=lambda x: -len(x[0]))
    if verbose:
        print(f"  [Window {w_lo:.0f}..{w_hi:.0f}] n_trk={len(win_idx):,}, >=3-night clusters={len(cluster_list)} ({time.perf_counter()-t0:.2f}s)", flush=True)
    if not cluster_list:
        return []

    # Prepare broad window tracklet pool [w_lo - 15, w_hi + 15] for 4th+ night attribution
    ext_idx = np.flatnonzero((store.t_mean_mjd >= w_lo - 15.0) & (store.t_mean_mjd <= w_hi + 15.0))
    ext_tdb = store.tdb[ext_idx]
    ext_rh = store.rh[ext_idx]
    ext_ra = store.ra_deg[ext_idx]
    ext_dec = store.dec_deg[ext_idx]
    ext_mags = store.mean_mag[ext_idx].astype(np.float64)
    ext_tids = store.trk_id[ext_idx]
    ext_nights = store.night[ext_idx]
    ext_pos_by_tid = {int(tid): int(p) for tid, p in zip(ext_tids, ext_idx)}

    results: list[dict] = []
    accepted_sets: list[set[int]] = []
    for loc_arr, _, r_init, v_init in cluster_list:
        seed_tids = [int(w_tids[i]) for i in loc_arr]
        s_seed = set(seed_tids)
        if any(len(s_seed & u) >= 2 for u in accepted_sets):
            continue
        t_tr, rh_tr, _, ra_tr, dec_tr = store.gather_obs(seed_tids)
        try:
            pf = fit_orbit_2body(
                t_tr, ra_tr, dec_tr, rh_tr, r_init, v_init, t_mid,
                max_nfev=45, bound_prior=True, short_arc_prior=False,
            )
        except Exception:
            continue
        el = pf["elements"]
        if pf["rms_arcsec"] > 1.5 or el["e"] >= 0.50 or not (1.6 <= el["a"] <= 4.2) or el["q"] < 1.15:
            continue

        accepted = list(seed_tids)
        acc_nights = set(int(w_nights[i]) for i in loc_arr)
        cur_pf = pf

        # Iterative 2-body attribution within 120" on distinct nights
        for _ in range(3):
            ra_p, dec_p = predict_sky_2body(cur_pf["r_helio_vec"], cur_pf["v_helio_vec"], t_mid, ext_tdb, ext_rh)
            rx, ry = sky_residuals_arcsec(ext_ra, ext_dec, ra_p, dec_p)
            sep = np.hypot(rx, ry)

            # Median mag of currently accepted
            m_acc = np.concatenate([store.get_obs_arrays(tid)[3] for tid in accepted]).astype(np.float64)
            m_acc = m_acc[np.isfinite(m_acc)]
            med_mag = float(np.median(m_acc)) if len(m_acc) else float("nan")

            close_loc = np.flatnonzero((sep <= 120.0) & (~np.isin(ext_tids, accepted)))
            if len(close_loc) == 0:
                break
            close_loc = close_loc[np.argsort(sep[close_loc])]
            added = False
            for j in close_loc[:8]:
                nj = int(ext_nights[j])
                if nj in acc_nights:
                    continue
                if np.isfinite(med_mag) and np.isfinite(ext_mags[j]) and abs(float(ext_mags[j]) - med_mag) > 1.8:
                    continue
                tid_new = int(ext_tids[j])
                t_tr2, rh_tr2, _, ra_tr2, dec_tr2 = store.gather_obs(accepted + [tid_new])
                try:
                    pf2 = fit_orbit_2body(
                        t_tr2, ra_tr2, dec_tr2, rh_tr2,
                        cur_pf["r_helio_vec"], cur_pf["v_helio_vec"], t_mid,
                        max_nfev=45, bound_prior=True, short_arc_prior=False,
                    )
                except Exception:
                    continue
                el2 = pf2["elements"]
                if pf2["rms_arcsec"] <= 1.0 and el2["e"] < 0.50 and 1.6 <= el2["a"] <= 4.2 and el2["q"] >= 1.15:
                    accepted.append(tid_new)
                    acc_nights.add(nj)
                    cur_pf = pf2
                    added = True
            if not added:
                break

        # Enforce >=4 distinct nights, 10..90d arc, >=12 obs, >=2 obs per tracklet, >=2 distinct trksub/obs groups
        mjd_parts = [store.get_obs_arrays(tid)[0] for tid in accepted]
        if any(len(mp) < 2 for mp in mjd_parts):
            continue
        mjd_all = np.concatenate(mjd_parts)
        if len(mjd_all) < 12:
            continue
        n_nights = len(set(np.floor(mjd_all).astype(np.int64).tolist()))
        span_d = float(mjd_all.max() - mjd_all.min())
        if n_nights < 4 or not (10.0 <= span_d <= 90.0):
            continue

        gids = [int(store.grp_id[ext_pos_by_tid[tid]]) for tid in accepted if tid in ext_pos_by_tid]
        if len(set(gids)) < 2:
            continue

        # Full 9-body DE440 verification
        t_nb, _, rb_nb, ra_nb, dec_nb = store.gather_obs(accepted)
        s_rb, s_vb = helio_to_bary(cur_pf["r_helio_vec"], cur_pf["v_helio_vec"], t_mid)
        try:
            nf = fit_orbit_nbody(t_nb, ra_nb, dec_nb, rb_nb, s_rb, s_vb, t_mid, max_nfev=60)
        except Exception:
            continue
        el_n = nf["elements"]
        if (
            nf["rms_arcsec"] > 0.30
            or nf["max_resid_arcsec"] > 0.70
            or el_n["e"] >= 0.45
            or not (1.7 <= el_n["a"] <= 4.1)
            or el_n["q"] < 1.20
        ):
            continue

        mags_f = np.concatenate([store.get_obs_arrays(tid)[3] for tid in accepted]).astype(np.float64)
        mags_f = mags_f[np.isfinite(mags_f)]
        mag_std = float(np.std(mags_f)) if len(mags_f) >= 2 else 0.0
        if mag_std > 0.90:
            continue
        if not _passes_night_tilt(store, nf, accepted, max_tilt=0.25):
            continue

        h_est = _MOD05._estimate_H(
            float(np.median(mags_f)),
            el_n["r_helio"],
            max(0.3, el_n["r_helio"] - 1.0),
        ) if len(mags_f) else float("nan")
        trksubs = [store.grp_names[int(store.grp_id[ext_pos_by_tid[tid]])][0] for tid in accepted]
        obs_codes = [store.grp_names[int(store.grp_id[ext_pos_by_tid[tid]])][1] for tid in accepted]

        accepted_sets.append(set(accepted))
        results.append({
            "trk_ids": accepted,
            "trksubs": trksubs,
            "obs_codes": obs_codes,
            "app_night_counts": [n_nights],
            "n_oppositions": 1,
            "n_nights": n_nights,
            "n_tracklets": len(accepted),
            "n_obs": int(len(mjd_all)),
            "span_d": span_d,
            "span_yr": float(span_d / 365.25),
            "t_ref": t_mid,
            "r_bary_vec": nf["r_bary_vec"].tolist(),
            "v_bary_vec": nf["v_bary_vec"].tolist(),
            "elements": el_n,
            "rms_arcsec": nf["rms_arcsec"],
            "max_resid_arcsec": nf["max_resid_arcsec"],
            "H_est": h_est,
            "mag_std": mag_std,
        })

    return results


def run_calibrate(trk_npz: Path, obs_npz: Path, meta_pkl: Path, obscodes: dict) -> None:
    """Control Gate: 20-object synthetic 4-night MBA injection-recovery + scrambled-night null control."""
    print("[Calibrate] Loading pure-NumPy MBA store...", flush=True)
    store_null = MBADataStore(trk_npz, obs_npz, meta_pkl, obscodes)
    w_lo, w_hi = 61340.0, 61389.0

    # 1. Scrambled-night null control: permute tracklet MJDs randomly inside window
    rng = np.random.default_rng(42)
    win_mask = (store_null.t_mean_mjd >= w_lo - 15.0) & (store_null.t_mean_mjd <= w_hi + 15.0)
    win_idx = np.flatnonzero(win_mask)
    old_mjds = store_null.t_mean_mjd[win_idx].copy()
    perm_mjds = rng.permutation(old_mjds)
    tdb_perm, rh_perm, _, _, _ = observer_states(perm_mjds, store_null.clut[store_null.obs_cidx[win_idx]], obscodes)
    for gi, m_new, t_p, rh_p in zip(win_idx, perm_mjds, tdb_perm, rh_perm):
        dt_shift = float(m_new - store_null.t_mean_mjd[gi])
        store_null.t_mean_mjd[gi] = float(m_new)
        store_null.night[gi] = int(math.floor(m_new))
        store_null.tdb[gi] = float(t_p)
        store_null.rh[gi] = rh_p
        tid = int(store_null.trk_id[gi])
        mjd, ra, dec, mag, cidx, _ = store_null.get_obs_arrays(tid)
        store_null.extra_obs[tid] = (mjd + dt_shift, ra, dec, mag, cidx, store_null.clut[cidx])

    null_res = find_sameopp_mba_4nighters(store_null, w_lo, w_hi, verbose=True)
    print(f"[Calibrate] Scrambled-night null surviving 4-night false links: {len(null_res)}", flush=True)

    # 2. Synthetic 20-MBA injection-recovery into the real Oct-Dec 2026 window
    store_inj = MBADataStore(trk_npz, obs_npz, meta_pkl, obscodes)
    win_core = np.flatnonzero((store_inj.t_mean_mjd >= w_lo + 1.0) & (store_inj.t_mean_mjd <= w_lo + 14.0))
    pick_idx = rng.choice(win_core, size=80, replace=False)

    inj_tid_base = 90_000_000
    inj_groups: list[set[int]] = []

    new_tids, new_mjds, new_ras, new_decs, new_vras, new_vdecs, new_rates, new_mags = [], [], [], [], [], [], [], []
    new_tdbs, new_rhs, new_nights, new_gids, new_cidxs = [], [], [], [], []

    for p_i in pick_idx:
        if len(inj_groups) >= 20:
            break
        r0 = float(rng.uniform(2.05, 3.15))
        rd0 = float(rng.uniform(-0.004, 0.004))
        u_i, ud_i = radec_to_unit_and_rate(
            np.array([float(store_inj.ra_deg[p_i])]),
            np.array([float(store_inj.dec_deg[p_i])]),
            np.array([float(store_inj.dra_deg_d[p_i])]),
            np.array([float(store_inj.ddec_deg_d[p_i])]),
        )
        _, _, vh_i, _, _ = observer_states(
            np.array([float(store_inj.t_mean_mjd[p_i])]),
            [str(store_inj.clut[store_inj.obs_cidx[p_i]])],
            obscodes,
        )
        rv, vv, te, ok = tracklet_to_helio_states(
            np.array([float(store_inj.tdb[p_i])]), u_i, ud_i, store_inj.rh[p_i : p_i + 1], vh_i, r0, rd0
        )
        if not ok[0]:
            continue
        el = state_to_ecliptic_elements(rv[0], vv[0], float(te[0]))
        if not (1.9 <= el["a"] <= 3.4 and el["e"] < 0.30 and el["q"] >= 1.35):
            continue

        rb0, vb0 = helio_to_bary(rv[0], vv[0], float(te[0]))
        t_start = float(store_inj.t_mean_mjd[p_i])
        offsets = sorted([0.0, float(rng.uniform(6.0, 11.0)), float(rng.uniform(14.0, 22.0)), float(rng.uniform(24.0, 32.0))])
        if t_start + offsets[-1] > w_hi - 1.0:
            continue

        tid_set = set()
        code_str = str(store_inj.clut[store_inj.obs_cidx[p_i]])
        cidx_val = int(store_inj.obs_cidx[p_i])
        base_mag = float(rng.uniform(20.0, 22.5))

        for k_n, off_d in enumerate(offsets):
            t_n = t_start + off_d
            obs_mjds = np.array([t_n, t_n + 0.015, t_n + 0.030], dtype=np.float64)
            tdb_o, _, _, rb_o, _ = observer_states(obs_mjds, [code_str] * 3, obscodes)
            ra_true, dec_true = predict_sky_nbody(rb0, vb0, float(te[0]), tdb_o, rb_o)
            ra_obs = ra_true + rng.normal(0.0, 0.12 / 3600.0, size=3) / max(math.cos(math.radians(float(dec_true[0]))), 0.1)
            dec_obs = dec_true + rng.normal(0.0, 0.12 / 3600.0, size=3)
            mag_obs = np.full(3, base_mag, dtype=np.float32)

            dt_o = obs_mjds - float(np.mean(obs_mjds))
            vra = float(np.polyfit(dt_o, ((ra_obs - ra_obs[0] + 180.0) % 360.0) - 180.0, 1)[0]) * math.cos(math.radians(float(np.mean(dec_obs))))
            vdec = float(np.polyfit(dt_o, dec_obs, 1)[0])
            rt = math.hypot(vra, vdec) * 3600.0 / 24.0

            tid = inj_tid_base
            inj_tid_base += 1
            gid = len(store_inj.grp_names)
            store_inj.grp_names.append((f"INJ{len(inj_groups):02d}{k_n}", code_str))
            store_inj.extra_obs[tid] = (
                obs_mjds, ra_obs, dec_obs, mag_obs,
                np.full(3, cidx_val, dtype=np.int16),
                np.array([code_str] * 3, dtype="U8"),
            )
            t_m_val = float(np.mean(obs_mjds))
            tdb_m, rh_m, _, _, _ = observer_states(np.array([t_m_val]), [code_str], obscodes)
            new_tids.append(tid)
            new_mjds.append(t_m_val)
            new_ras.append(float(np.mean(ra_obs)) % 360.0)
            new_decs.append(float(np.mean(dec_obs)))
            new_vras.append(vra)
            new_vdecs.append(vdec)
            new_rates.append(rt)
            new_mags.append(base_mag)
            new_tdbs.append(float(tdb_m[0]))
            new_rhs.append(rh_m[0])
            new_nights.append(int(math.floor(t_m_val)))
            new_gids.append(gid)
            new_cidxs.append(cidx_val)
            tid_set.add(tid)

        inj_groups.append(tid_set)

    # Append injected tracklets into store_inj
    store_inj.trk_id = np.concatenate([store_inj.trk_id, np.array(new_tids, dtype=np.int64)])
    store_inj.t_mean_mjd = np.concatenate([store_inj.t_mean_mjd, np.array(new_mjds, dtype=np.float64)])
    store_inj.ra_deg = np.concatenate([store_inj.ra_deg, np.array(new_ras, dtype=np.float64)])
    store_inj.dec_deg = np.concatenate([store_inj.dec_deg, np.array(new_decs, dtype=np.float64)])
    store_inj.dra_deg_d = np.concatenate([store_inj.dra_deg_d, np.array(new_vras, dtype=np.float64)])
    store_inj.ddec_deg_d = np.concatenate([store_inj.ddec_deg_d, np.array(new_vdecs, dtype=np.float64)])
    store_inj.rate = np.concatenate([store_inj.rate, np.array(new_rates, dtype=np.float64)])
    store_inj.mean_mag = np.concatenate([store_inj.mean_mag, np.array(new_mags, dtype=np.float32)])
    store_inj.tdb = np.concatenate([store_inj.tdb, np.array(new_tdbs, dtype=np.float64)])
    store_inj.rh = np.vstack([store_inj.rh, np.array(new_rhs, dtype=np.float64)])
    store_inj.night = np.concatenate([store_inj.night, np.array(new_nights, dtype=np.int64)])
    store_inj.grp_id = np.concatenate([store_inj.grp_id, np.array(new_gids, dtype=np.int64)])
    store_inj.obs_cidx = np.concatenate([store_inj.obs_cidx, np.array(new_cidxs, dtype=np.int16)])

    inj_res = find_sameopp_mba_4nighters(store_inj, w_lo, w_hi, verbose=True)
    recovered = 0
    pure_inj_rms = []
    for ig in inj_groups:
        hit = next((r for r in inj_res if len(set(r["trk_ids"]) & ig) >= 3 and set(r["trk_ids"]).issubset(ig)), None)
        if hit is not None:
            recovered += 1
            pure_inj_rms.append(hit["rms_arcsec"])
    real_non_inj = [r for r in inj_res if not any(len(set(r["trk_ids"]) & ig) > 0 for ig in inj_groups)]
    med_rms = float(np.median(pure_inj_rms)) if pure_inj_rms else float("nan")
    print(
        f"[Calibrate] Synthetic MBA recovery: {recovered}/{len(inj_groups)} ({100.0*recovered/max(1,len(inj_groups)):.1f}%), "
        f"median RMS={med_rms:.3f}\", real candidates in window={len(real_non_inj)}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="Run null control + 20-MBA injection gate")
    ap.add_argument("--no-online", action="store_true", help="Skip live MPChecker/SkyBoT/WAMO vetting")
    args = ap.parse_args()

    t0 = time.time()
    build_or_load_de440_splines()
    obscodes = load_obscodes(CACHE_DIR / "ObsCodes.html")
    trk_npz, obs_npz, meta_pkl, _ = _MOD05.build_or_load_mba_cache(obscodes)

    if args.calibrate:
        run_calibrate(trk_npz, obs_npz, meta_pkl, obscodes)
        print(f"Calibration finished in {time.time()-t0:.1f}s")
        return

    store = MBADataStore(trk_npz, obs_npz, meta_pkl, obscodes)
    mpcorb_df = load_mpcorb_df(CACHE_DIR / "MPCORB.DAT.gz", CACHE_DIR) if not args.no_online else None

    windows = [(61340.0, 61389.0), (61310.0, 61358.0), (61270.0, 61318.0)]
    raw_all: list[dict] = []
    for w_lo, w_hi in windows:
        res_w = find_sameopp_mba_4nighters(store, w_lo, w_hi, verbose=True)
        print(f"  [Window {w_lo:.0f}..{w_hi:.0f}] DE440 4-night candidates={len(res_w)}", flush=True)
        raw_all.extend(res_w)
        if len(raw_all) >= 15:
            break

    raw_all.sort(key=lambda d: (d["n_nights"], d["span_d"], -d["rms_arcsec"]), reverse=True)
    dedup: list[dict] = []
    used_sets: list[set[int]] = []
    for c in raw_all:
        s = set(c["trk_ids"])
        if any(len(s & u) >= 2 for u in used_sets):
            continue
        used_sets.append(s)
        dedup.append(c)
    print(f"[Dedup] {len(raw_all)} raw -> {len(dedup)} unique >=4-night MBAs", flush=True)

    if dedup:
        _MOD05._recover_obs_dfs_for_candidates(dedup, trk_npz, obs_npz, meta_pkl)

    if args.no_online:
        for c in dedup[:15]:
            el = c["elements"]
            print(f"  CAND nights={c['n_nights']} span={c['span_d']:.1f}d obs={c['n_obs']} a={el['a']:.3f} e={el['e']:.3f} inc={el['inc']:.2f} H={c['H_est']:.2f} rms={c['rms_arcsec']:.3f}\" trks={sorted(set(c['trksubs']))}")
        print(f"Done (--no-online) in {time.time()-t0:.1f}s")
        return

    novel_cands: list[dict] = []
    known_cands: list[dict] = []

    for c in dedup:
        obs_df = c["obs_df"]
        mjds_s = np.sort(obs_df["mjd_utc"].to_numpy(dtype=np.float64))
        if len(mjds_s) >= 2 and float(np.min(np.diff(mjds_s))) * 86400.0 <= 3.0:
            c["novelty"] = "NEAR_DUPLICATE_TIMESTAMPS"
            known_cands.append(c)
            continue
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
            w_ok, trksubs_payload, w_info = _MOD05._check_wamo_and_blocks(obs_df)
        except Exception as exc:
            w_ok, trksubs_payload, w_info = False, [], {"err": repr(exc)}
        c["wamo_info"] = w_info
        c["wamo_trksubs_payload"] = trksubs_payload
        if not w_ok or len(trksubs_payload) < 2:
            c["novelty"] = "WAMO_NOT_ITF"
            known_cands.append(c)
            continue

        c["novelty"] = "NOVEL_MPC_COMPLIANT"
        novel_cands.append(c)
        if len(novel_cands) >= 8:
            break

    novel_cands.sort(key=lambda d: (d["n_nights"], d["span_d"], -d["rms_arcsec"]), reverse=True)
    exported = []
    for idx, c in enumerate(novel_cands[:5], 1):
        label = f"MBA_{idx:03d}"
        c["export_label"] = label
        export_mpc_bundle(c, CAND_DIR, label)
        _MOD05._write_mpc_json(c, c["wamo_trksubs_payload"], PLANETS_DIR / f"{label}_mpc_id.json")
        exported.append(label)

    out_obj = {
        "runtime_s": round(time.time() - t0, 1),
        "n_raw": len(raw_all),
        "n_dedup": len(dedup),
        "n_known_or_rejected": len(known_cands),
        "n_novel_mpc_compliant": len(novel_cands),
        "exported": exported,
        "novel_candidates": [{k: v for k, v in c.items() if k != "obs_df"} for c in novel_cands],
        "rejected_summary": [
            {"trksubs": sorted(set(c["trksubs"])), "n_nights": c["n_nights"], "novelty": c["novelty"]}
            for c in known_cands
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mba_sameopp_candidates.json").write_text(json.dumps(out_obj, indent=2, default=str))
    print(f"\nMBA same-opp hunt finished in {time.time()-t0:.1f}s: {len(novel_cands)} novel MPC-compliant (exported top {len(exported)}: {exported}) -> outputs/mba_sameopp_candidates.json", flush=True)


if __name__ == "__main__":
    main()
