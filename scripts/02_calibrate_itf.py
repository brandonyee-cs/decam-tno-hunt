"""Step 4: Calibration & Control Gate for DE440 topocentric accuracy, HelioLinC injection-recovery, and scrambled null control."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tno_hunt.heliolinc import attribute_stage_b, link_window_stage_a
from tno_hunt.mpc_data import CACHE_DIR, load_obscodes
from tno_hunt.orbit import (
    C_AUD,
    GM_SUN,
    build_or_load_de440_splines,
    helio_to_bary,
    observer_states,
    predict_sky_nbody,
    propagate_nbody,
    sky_residuals_arcsec,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


def fetch_horizons_vectors_and_sky(target: str, obs_code: str, jd_list: list[float]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Query JPL Horizons for barycentric state at jd_list[0] and W84/F51 astrometric RA/Dec at jd_list."""
    t_str = ",".join(f"{jd:.6f}" for jd in jd_list)

    # 1. Barycentric ICRS state at jd_list[0]
    rv = requests.get(
        HORIZONS_URL,
        params={
            "format": "json",
            "COMMAND": f"'{target}'",
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "VECTORS",
            "CENTER": "'500@0'",
            "REF_PLANE": "'FRAME'",
            "REF_SYSTEM": "'ICRF'",
            "VEC_TABLE": "'2'",
            "OUT_UNITS": "'AU-D'",
            "TLIST": f"'{jd_list[0]:.6f}'",
        },
        timeout=45,
    )
    rv.raise_for_status()
    txt_v = rv.json()["result"]
    block_v = txt_v.split("$$SOE")[1].split("$$EOE")[0]
    m_xyz = re.search(r"X\s*=\s*([+-]?\d+\.\d+E[+-]\d+)\s+Y\s*=\s*([+-]?\d+\.\d+E[+-]\d+)\s+Z\s*=\s*([+-]?\d+\.\d+E[+-]\d+)", block_v)
    m_v = re.search(r"VX\s*=\s*([+-]?\d+\.\d+E[+-]\d+)\s+VY\s*=\s*([+-]?\d+\.\d+E[+-]\d+)\s+VZ\s*=\s*([+-]?\d+\.\d+E[+-]\d+)", block_v)
    r_b0 = np.array([float(m_xyz.group(1)), float(m_xyz.group(2)), float(m_xyz.group(3))])
    v_b0 = np.array([float(m_v.group(1)), float(m_v.group(2)), float(m_v.group(3))])

    # 2. Astrometric ICRS RA/Dec (QUANTITY 1) at obs_code for all jd_list (in UTC)
    ro = requests.get(
        HORIZONS_URL,
        params={
            "format": "json",
            "COMMAND": f"'{target}'",
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "OBSERVER",
            "CENTER": f"'{obs_code}'",
            "TLIST": f"'{t_str}'",
            "QUANTITIES": "'1'",
            "ANG_FORMAT": "'DEG'",
            "EXTRA_PREC": "YES",
        },
        timeout=45,
    )
    ro.raise_for_status()
    txt_o = ro.json()["result"]
    block_o = txt_o.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    sky_rows = []
    for ln in block_o:
        parts = ln.split()
        # Last two tokens are RA_deg and Dec_deg
        ra_d = float(parts[-2])
        dec_d = float(parts[-1])
        sky_rows.append({"ra_deg": ra_d, "dec_deg": dec_d})
    return r_b0, v_b0, sky_rows


def test_horizons_parity(obscodes: dict) -> dict:
    """Compare our DE440 9-body + ObsCodes.html astrometric sky positions against JPL Horizons."""
    from astropy.time import Time

    tests = [
        ("2014 UZ224", "W84", [2456950.5, 2457300.5, 2457670.5, 2458040.5]),
        ("624;", "F51", [2458500.5, 2458870.5, 2459240.5, 2459610.5]),
    ]
    out = {}
    for target, code, jds in tests:
        r_b0, v_b0, sky_h = fetch_horizons_vectors_and_sky(target, code, jds)
        # Note: Horizons VECTORS TLIST is TDB by default; OBSERVER TLIST is UTC by default.
        t0_tdb = jds[0] - 2400000.5
        mjd_utc = np.array([jd - 2400000.5 for jd in jds], dtype=np.float64)
        obs_tdb, _, _, obs_r_b, _ = observer_states(mjd_utc, [code] * len(jds), obscodes)
        ra_p, dec_p = predict_sky_nbody(r_b0, v_b0, t0_tdb, obs_tdb, obs_r_b)
        ra_h = np.array([s["ra_deg"] for s in sky_h])
        dec_h = np.array([s["dec_deg"] for s in sky_h])
        rx, ry = sky_residuals_arcsec(ra_h, dec_h, ra_p, dec_p)
        seps = np.hypot(rx, ry)
        out[target] = {
            "obs_code": code,
            "max_diff_arcsec": float(np.max(seps)),
            "mean_diff_arcsec": float(np.mean(seps)),
        }
        print(f"Horizons parity [{target} @ {code}]: max={np.max(seps):.4f}\", mean={np.mean(seps):.4f}\"")
    return out


def run_injection_and_null_controls(obscodes: dict) -> dict:
    """Inject 30 synthetic multi-opp TNO/Centaur/Trojan tracklet sets into real ITF slices + run scrambled null."""
    print("\nLoading cached ITF tracklets and slow obs...", flush=True)
    trk_df = pd.read_csv(CACHE_DIR / "itf_tracklets.csv.gz")
    obs_df = pd.read_csv(CACHE_DIR / "itf_slow_obs.csv.gz")

    # Pick a dense 100-day opposition window in 2022 + another in 2023-2024
    # MJD 59600..59700 (early 2022) and MJD 59960..60120 (2023)
    w1_lo, w1_hi = 59600.0, 59700.0
    w2_lo, w2_hi = 59960.0, 60100.0

    sub_trk = trk_df[(trk_df["rate_arcsec_hr"] <= 25.0) & (
        ((trk_df["t_mean_mjd"] >= w1_lo) & (trk_df["t_mean_mjd"] <= w1_hi))
        | ((trk_df["t_mean_mjd"] >= w2_lo) & (trk_df["t_mean_mjd"] <= w2_hi))
    )].copy()

    # Cap background to ~2500 real tracklets per window for fast calibration benchmark
    w1_real = sub_trk[(sub_trk["t_mean_mjd"] >= w1_lo) & (sub_trk["t_mean_mjd"] <= w1_hi)].head(2500)
    w2_real = sub_trk[(sub_trk["t_mean_mjd"] >= w2_lo) & (sub_trk["t_mean_mjd"] <= w2_hi)].head(2500)
    real_bg = pd.concat([w1_real, w2_real], ignore_index=True)

    bg_ids = set(real_bg["trk_id"].astype(int))
    obs_bg = obs_df[obs_df["trk_id"].isin(bg_ids)]
    obs_by_trk = {int(tid): g.copy() for tid, g in obs_bg.groupby("trk_id")}

    # Generate 30 synthetic outer Solar System objects (15 TNO/Centaur r=15..65 AU, 15 Trojan/Hilda r=4.0..5.5 AU)
    rng = np.random.default_rng(42)
    splines = build_or_load_de440_splines()
    synth_trks = []
    synth_obs_by_trk = dict(obs_by_trk)
    next_tid = -1000
    injected_truth = []

    # Earth position around w1_mid (MJD 59650) so synthetic objects sit near opposition
    from tno_hunt.vetting import _elements_to_helio_icrs
    t1_mid = 59650.0
    r_earth1 = splines["earth_obs"]["pos"](t1_mid)
    r_sun1 = splines["sun"]["pos"](t1_mid)
    anti_sun = r_earth1 - r_sun1
    lam_opp = math.degrees(math.atan2(anti_sun[1], anti_sun[0])) % 360.0

    for idx in range(30):
        is_tno = idx < 15
        if is_tno:
            a0 = float(rng.uniform(18.0, 65.0))
            e0 = float(rng.uniform(0.02, 0.40))
            inc0 = float(rng.uniform(2.0, 38.0))
        else:
            a0 = float(rng.uniform(4.0, 5.4))
            e0 = float(rng.uniform(0.02, 0.22))
            inc0 = float(rng.uniform(2.0, 28.0))

        # Place prograde orbit near opposition longitude at t1_mid
        nu0 = float(rng.uniform(0.0, 360.0))
        w0 = float(rng.uniform(0.0, 360.0))
        u_lat = math.radians(w0 + nu0)
        dlon = math.degrees(math.atan2(math.cos(math.radians(inc0)) * math.sin(u_lat), math.cos(u_lat)))
        om0 = (lam_opp + float(rng.uniform(-20.0, 20.0)) - dlon) % 360.0
        E0 = 2.0 * math.atan(math.sqrt((1.0 - e0) / (1.0 + e0)) * math.tan(math.radians(nu0) / 2.0))
        M0 = math.degrees(E0 - e0 * math.sin(E0)) % 360.0

        r_h_arr, v_h_arr = _elements_to_helio_icrs(
            np.array([a0]), np.array([e0]), np.array([inc0]), np.array([om0]), np.array([w0]), np.array([M0])
        )
        r_h, v_h = r_h_arr[0], v_h_arr[0]
        r0 = float(np.linalg.norm(r_h))
        r_b0, v_b0 = helio_to_bary(r_h, v_h, t1_mid)

        # Create 2 tracklets in W1 (separated by 12-25d) and 1-2 tracklets in W2 (year +1)
        t_n1 = w1_lo + float(rng.uniform(5.0, 30.0))
        t_n2 = t_n1 + float(rng.uniform(12.0, 28.0))
        t_n3 = w2_lo + float(rng.uniform(10.0, 60.0))
        t_n4 = t_n3 + float(rng.uniform(10.0, 25.0))
        nights = [t_n1, t_n2, t_n3, t_n4]

        mag_base = float(rng.uniform(20.5, 23.0)) if is_tno else float(rng.uniform(19.5, 21.8))
        inj_tids = []
        for n_i, t_n in enumerate(nights):
            # 3 exposures over 40 minutes at F51 (or W84 for faint TNO)
            code = "W84" if (is_tno and idx % 2 == 0) else "F51"
            mjds = t_n + np.array([0.0, 0.012, 0.024])
            tdb, _, _, rb, _ = observer_states(mjds, [code] * 3, obscodes)
            ra_p, dec_p = predict_sky_nbody(r_b0, v_b0, t1_mid, tdb, rb)
            # Add realistic 0.15" Gaussian astrometric noise
            dec_n = dec_p + rng.normal(0.0, 0.12 / 3600.0, size=3)
            ra_n = ra_p + rng.normal(0.0, 0.12 / 3600.0, size=3) / np.cos(np.radians(dec_n))

            # Fit linear tracklet summary matching parse_itf
            from tno_hunt.mpc_data import _fit_tracklet_tangent
            tm, raf, decf, vra, vdec, rms = _fit_tracklet_tangent(mjds, ra_n, dec_n)
            rate = math.hypot(vra, vdec) * 3600.0 / 24.0
            tid = next_tid
            next_tid -= 1
            inj_tids.append(tid)
            synth_trks.append({
                "trk_id": tid,
                "trksub": f"SYN{idx:02d}{n_i}",
                "obs_code": code,
                "t_mean_mjd": tm,
                "dt_span_d": 0.024,
                "year": 2022 if n_i < 2 else 2023,
                "ra_deg": raf,
                "dec_deg": decf,
                "dra_cosdec_deg_d": vra,
                "ddec_deg_d": vdec,
                "rate_arcsec_hr": rate,
                "linear_rms_arcsec": rms,
                "n_obs": 3,
                "mean_mag": mag_base + float(rng.normal(0.0, 0.1)),
            })
            synth_obs_by_trk[tid] = pd.DataFrame({
                "trk_id": tid,
                "trksub": f"SYN{idx:02d}{n_i}",
                "obs_code": code,
                "mjd_utc": mjds,
                "ra_deg": ra_n,
                "dec_deg": dec_n,
                "mag": mag_base,
                "band": "w",
                "line80": "",
            })

        injected_truth.append({"idx": idx, "is_tno": is_tno, "r0": r0, "tids": inj_tids})

    comb_trk = pd.concat([real_bg, pd.DataFrame(synth_trks)], ignore_index=True)
    w1_comb = comb_trk[(comb_trk["t_mean_mjd"] >= w1_lo) & (comb_trk["t_mean_mjd"] <= w1_hi)]

    print(f"Running Stage A on {len(w1_comb)} tracklets (incl. 30 injected)...", flush=True)
    stage_a = link_window_stage_a(w1_comb, synth_obs_by_trk, obscodes, mode="all")
    sa_tno = sum(1 for tr in injected_truth if tr["is_tno"] and any(len(set(lk["trk_ids"]) & set(tr["tids"][:2])) == 2 for lk in stage_a))
    sa_troj = sum(1 for tr in injected_truth if not tr["is_tno"] and any(len(set(lk["trk_ids"]) & set(tr["tids"][:2])) == 2 for lk in stage_a))
    print(f"Stage A linkages found: {len(stage_a)} (TNO={sa_tno}/15, Trojan={sa_troj}/15)", flush=True)

    recovered_idx = set()
    rms_list = []
    obs_cache_inj: dict = {}
    for lk in stage_a:
        res_b = attribute_stage_b(lk, comb_trk, synth_obs_by_trk, obscodes, obs_state_cache=obs_cache_inj)
        for cand in res_b:
            c_tids = set(cand["trk_ids"])
            for truth in injected_truth:
                if len(c_tids & set(truth["tids"])) >= 3:
                    recovered_idx.add(truth["idx"])
                    rms_list.append(cand["rms_arcsec"])

    sb_tno = sum(1 for tr in injected_truth if tr["is_tno"] and tr["idx"] in recovered_idx)
    sb_troj = sum(1 for tr in injected_truth if not tr["is_tno"] and tr["idx"] in recovered_idx)
    rec_rate = len(recovered_idx) / 30.0
    print(f"Injection recovery: {len(recovered_idx)}/30 ({rec_rate*100:.1f}%) [TNO={sb_tno}/15, Trojan={sb_troj}/15], median RMS={np.median(rms_list) if rms_list else np.nan:.3f}\"")

    # Null control: scramble t_mean_mjd & underlying observation dates across real_bg tracklets
    print("\nRunning scrambled-night null control on 5,000 real ITF tracklets...", flush=True)
    null_trk = real_bg.copy()
    w1_mask = (null_trk["t_mean_mjd"] >= w1_lo) & (null_trk["t_mean_mjd"] <= w1_hi)
    w1_null = null_trk[w1_mask].copy()
    perm_t = rng.permutation(w1_null["t_mean_mjd"].to_numpy())
    delta_t = perm_t - w1_null["t_mean_mjd"].to_numpy()
    w1_null["t_mean_mjd"] = perm_t
    null_obs_by_trk = {}
    for tid, dt_shift in zip(w1_null["trk_id"], delta_t):
        g = obs_by_trk[int(tid)].copy()
        g["mjd_utc"] = g["mjd_utc"] + dt_shift
        null_obs_by_trk[int(tid)] = g
    for tid in null_trk[~w1_mask]["trk_id"]:
        null_obs_by_trk[int(tid)] = obs_by_trk[int(tid)].copy()

    null_all = pd.concat([w1_null, null_trk[~w1_mask]], ignore_index=True)
    null_a = link_window_stage_a(w1_null, null_obs_by_trk, obscodes, mode="all")
    null_b_count = 0
    obs_cache_null: dict = {}
    for lk in null_a:
        res_nb = attribute_stage_b(lk, null_all, null_obs_by_trk, obscodes, obs_state_cache=obs_cache_null)
        null_b_count += len(res_nb)
    print(f"Scrambled null control: Stage A={len(null_a)}, surviving Stage B multi-opp false links={null_b_count}")

    return {
        "n_injected": 30,
        "stage_a_tno": sa_tno,
        "stage_a_trojan": sa_troj,
        "stage_b_tno": sb_tno,
        "stage_b_trojan": sb_troj,
        "n_recovered": len(recovered_idx),
        "recovery_rate": rec_rate,
        "median_rms_arcsec": float(np.median(rms_list)) if rms_list else None,
        "null_stage_a": len(null_a),
        "null_stage_b_false_links": null_b_count,
    }


def main() -> None:
    obscodes = load_obscodes(CACHE_DIR / "ObsCodes.html")
    build_or_load_de440_splines()
    parity = test_horizons_parity(obscodes)
    ctrl = run_injection_and_null_controls(obscodes)
    report = {"horizons_parity": parity, "controls": ctrl}
    (OUT_DIR / "calibration_itf.json").write_text(json.dumps(report, indent=2))
    print("\nSaved outputs/calibration_itf.json")


if __name__ == "__main__":
    main()
