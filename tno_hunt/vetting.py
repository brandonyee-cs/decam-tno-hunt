"""Catalog clearance (local MPCORB.DAT.gz, live MPChecker, live SkyBoT) and MPC submission export."""
from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .mpc_data import CACHE_DIR, load_obscodes
from .orbit import (
    C_AUD,
    GM_SUN,
    helio_to_bary,
    kepler_propagate_vec,
    observer_states,
    predict_sky_2body,
    sky_residuals_arcsec,
)

MPCHECK_URL = "https://cgi.minorplanetcenter.net/cgi-bin/mpcheck.cgi"
SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"


def _unpack_mpc_epoch(packed: str) -> float:
    """Decode 5-char packed MPC epoch (e.g. 'K2669') to MJD TDB."""
    century_map = {"I": 1800, "J": 1900, "K": 2000}
    c = century_map.get(packed[0], 2000)
    yy = int(packed[1:3])
    year = c + yy

    def char_to_num(ch: str) -> int:
        if "0" <= ch <= "9":
            return int(ch)
        return 10 + ord(ch) - ord("A")

    month = char_to_num(packed[3])
    day = char_to_num(packed[4])
    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    jdn = day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return float(jdn - 2400001)


def load_mpcorb_df(path: Path | None = None, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Parse or load cached MPCORB.DAT.gz elements (`a > 2.5 AU` or all objects)."""
    if path is None:
        path = cache_dir / "MPCORB.DAT.gz"
    npz_path = cache_dir / "mpcorb_parsed.npz"
    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        return pd.DataFrame({k: z[k] for k in z.files})

    desig, epoch_mjd, M_deg, peri_deg, node_deg, inc_deg, e_arr, a_arr = [], [], [], [], [], [], [], []
    in_data = False
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            if not in_data:
                if line.startswith("---"):
                    in_data = True
                continue
            if len(line) < 103 or not line[:7].strip():
                continue
            try:
                d_s = line[:7].strip()
                ep = _unpack_mpc_epoch(line[20:25])
                M_v = float(line[26:35])
                w_v = float(line[37:46])
                om_v = float(line[48:57])
                inc_v = float(line[59:68])
                e_v = float(line[70:79])
                a_v = float(line[92:103])
            except ValueError:
                continue
            desig.append(d_s)
            epoch_mjd.append(ep)
            M_deg.append(M_v)
            peri_deg.append(w_v)
            node_deg.append(om_v)
            inc_deg.append(inc_v)
            e_arr.append(e_v)
            a_arr.append(a_v)

    np.savez_compressed(
        npz_path,
        desig=np.array(desig, dtype="U12"),
        epoch_mjd=np.array(epoch_mjd, dtype=np.float64),
        M_deg=np.array(M_deg, dtype=np.float64),
        peri_deg=np.array(peri_deg, dtype=np.float64),
        node_deg=np.array(node_deg, dtype=np.float64),
        inc_deg=np.array(inc_deg, dtype=np.float64),
        e=np.array(e_arr, dtype=np.float64),
        a=np.array(a_arr, dtype=np.float64),
    )
    return pd.DataFrame({
        "desig": np.array(desig, dtype="U12"),
        "epoch_mjd": np.array(epoch_mjd, dtype=np.float64),
        "M_deg": np.array(M_deg, dtype=np.float64),
        "peri_deg": np.array(peri_deg, dtype=np.float64),
        "node_deg": np.array(node_deg, dtype=np.float64),
        "inc_deg": np.array(inc_deg, dtype=np.float64),
        "e": np.array(e_arr, dtype=np.float64),
        "a": np.array(a_arr, dtype=np.float64),
    })


def _elements_to_helio_icrs(a: np.ndarray, e: np.ndarray, inc_d: np.ndarray, om_d: np.ndarray, w_d: np.ndarray, M_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert arrays of heliocentric J2000 ecliptic elements to ICRS (r, v) in AU, AU/d."""
    eps = math.radians(23.43929111)  # J2000 obliquity
    ce, se = math.cos(eps), math.sin(eps)

    M = np.radians(M_d)
    E = M.copy()
    for _ in range(8):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))

    cosE, sinE = np.cos(E), np.sin(E)
    sqrt_1me2 = np.sqrt(np.maximum(1.0 - e * e, 1e-12))
    r_orb = a * (1.0 - e * cosE)
    x_orb = a * (cosE - e)
    y_orb = a * sqrt_1me2 * sinE
    n_mot = np.sqrt(GM_SUN / (a ** 3))
    edot = n_mot / (1.0 - e * cosE)
    vx_orb = -a * sinE * edot
    vy_orb = a * sqrt_1me2 * cosE * edot

    cw, sw = np.cos(np.radians(w_d)), np.sin(np.radians(w_d))
    cO, sO = np.cos(np.radians(om_d)), np.sin(np.radians(om_d))
    ci, si = np.cos(np.radians(inc_d)), np.sin(np.radians(inc_d))

    Px = cw * cO - sw * ci * sO
    Py = cw * sO + sw * ci * cO
    Pz = sw * si
    Qx = -sw * cO - cw * ci * sO
    Qy = -sw * sO + cw * ci * cO
    Qz = cw * si

    x_ecl = Px * x_orb + Qx * y_orb
    y_ecl = Py * x_orb + Qy * y_orb
    z_ecl = Pz * x_orb + Qz * y_orb

    vx_ecl = Px * vx_orb + Qx * vy_orb
    vy_ecl = Py * vx_orb + Qy * vy_orb
    vz_ecl = Pz * vx_orb + Qz * vy_orb

    r_icrs = np.stack([x_ecl, ce * y_ecl - se * z_ecl, se * y_ecl + ce * z_ecl], axis=-1)
    v_icrs = np.stack([vx_ecl, ce * vy_ecl - se * vz_ecl, se * vy_ecl + ce * vz_ecl], axis=-1)
    return r_icrs, v_icrs


def check_mpcorb_local(elements: dict, obs_df: pd.DataFrame, mpcorb_df: pd.DataFrame | None = None, obscodes_map: dict | None = None) -> list[dict]:
    """Check candidate elements and sky positions against all objects in MPCORB.DAT.gz."""
    if mpcorb_df is None:
        mpcorb_df = load_mpcorb_df()
    if obscodes_map is None:
        obscodes_map = load_obscodes()

    a0 = elements["a"]
    i0 = elements["inc"]
    om0 = elements["Omega"]

    # Broad filter in (a, inc, Omega) to catch even poorly constrained single-opp MPCORB entries
    d_om = np.abs(((mpcorb_df["node_deg"] - om0 + 180.0) % 360.0) - 180.0)
    sub = mpcorb_df[
        (np.abs(mpcorb_df["a"] - a0) < max(3.0, 0.25 * a0))
        & (np.abs(mpcorb_df["inc_deg"] - i0) < 3.0)
        & ((d_om < 5.0) | (i0 < 3.0))
    ]
    if sub.empty:
        return []

    # Pick one representative observation per opposition (separated by > 150 d)
    obs_sorted = obs_df.sort_values("mjd_utc")
    rep_rows = [obs_sorted.iloc[0]]
    for _, rr in obs_sorted.iterrows():
        if rr["mjd_utc"] - rep_rows[-1]["mjd_utc"] > 150.0:
            rep_rows.append(rr)
            if len(rep_rows) >= 3:
                break

    r_init, v_init = _elements_to_helio_icrs(
        sub["a"].to_numpy(), sub["e"].to_numpy(), sub["inc_deg"].to_numpy(),
        sub["node_deg"].to_numpy(), sub["peri_deg"].to_numpy(), sub["M_deg"].to_numpy(),
    )
    ep_arr = sub["epoch_mjd"].to_numpy()
    best_sep = np.full(len(sub), 1e9, dtype=np.float64)

    for rep in rep_rows:
        t_tdb, r_obs_h, _, _, _ = observer_states(
            np.array([float(rep["mjd_utc"])]),
            [str(rep["obs_code"])],
            obscodes_map,
        )
        t_target = float(t_tdb[0])
        dt = t_target - ep_arr
        r_p, _ = kepler_propagate_vec(r_init, v_init, dt)
        rho = np.linalg.norm(r_p - r_obs_h[0], axis=1)
        r_p, _ = kepler_propagate_vec(r_init, v_init, dt - rho / C_AUD)
        vec = r_p - r_obs_h[0]
        dist = np.linalg.norm(vec, axis=1)
        ra_p = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
        dec_p = np.degrees(np.arcsin(np.clip(vec[:, 2] / dist, -1.0, 1.0)))

        rx, ry = sky_residuals_arcsec(
            np.full(len(ra_p), float(rep["ra_deg"])),
            np.full(len(dec_p), float(rep["dec_deg"])),
            ra_p,
            dec_p,
        )
        best_sep = np.minimum(best_sep, np.hypot(rx, ry))

    hits = []
    for des, sep, a_m, e_m, i_m in zip(sub["desig"], best_sep, sub["a"], sub["e"], sub["inc_deg"]):
        if sep < 3600.0:  # within 1 degree at any checked opposition
            hits.append({"desig": str(des), "sep_arcsec": float(sep), "a": float(a_m), "e": float(e_m), "inc": float(i_m)})
    hits.sort(key=lambda d: d["sep_arcsec"])
    return hits[:10]


def _deg_to_hms_dms(ra_deg: float, dec_deg: float) -> tuple[str, str]:
    ra_h = (ra_deg % 360.0) / 15.0
    hh = int(ra_h)
    mm = int((ra_h - hh) * 60.0)
    ss = ((ra_h - hh) * 60.0 - mm) * 60.0
    sign = "-" if dec_deg < 0 else "+"
    ad = abs(dec_deg)
    dd = int(ad)
    dm = int((ad - dd) * 60.0)
    ds = ((ad - dd) * 60.0 - dm) * 60.0
    return f"{hh:02d} {mm:02d} {ss:05.2f}", f"{sign}{dd:02d} {dm:02d} {ds:04.1f}"


def query_mpchecker(ra_deg: float, dec_deg: float, mjd_utc: float, obs_code: str = "500", radius_arcmin: int = 15) -> dict:
    """Query live MPC MPChecker around (ra_deg, dec_deg) at `mjd_utc` and parse close (<60\") hits."""
    import re
    from astropy.time import Time
    dt = Time(mjd_utc, format="mjd", scale="utc").datetime
    day_frac = dt.day + (dt.hour + (dt.minute + dt.second / 60.0) / 60.0) / 24.0
    ra_s, dec_s = _deg_to_hms_dms(ra_deg, dec_deg)
    r = requests.post(
        MPCHECK_URL,
        data={
            "year": f"{dt.year:04d}",
            "month": f"{dt.month:02d}",
            "day": f"{day_frac:05.2f}",
            "which": "pos",
            "ra": ra_s,
            "decl": dec_s,
            "TextArea": "",
            "radius": str(radius_arcmin),
            "limit": "26.0",
            "oc": obs_code,
            "sort": "d",
            "mot": "h",
            "tmot": "s",
            "pdes": "u",
            "needed": "f",
            "ps": "n",
            "type": "p",
        },
        timeout=45,
    )
    r.raise_for_status()
    txt = r.text
    no_known = "No known minor planets" in txt
    close_hits = []
    if not no_known:
        pre_m = re.search(r"<pre>(.*?)</pre>", txt, flags=re.S | re.I)
        block = pre_m.group(1) if pre_m else txt
        for ln in block.splitlines():
            # MPChecker output lines have offsets like "  0.2E   0.1N" or " 12.3W  4.5S" (in arcminutes)
            m_off = re.search(r"(\d+\.\d+)([EW])\s+(\d+\.\d+)([NS])", ln)
            if m_off:
                dra_arcsec = float(m_off.group(1)) * 60.0
                ddec_arcsec = float(m_off.group(3)) * 60.0
                sep = math.hypot(dra_arcsec, ddec_arcsec)
                if sep <= 60.0:
                    close_hits.append({"sep_arcsec": round(sep, 1), "line": ln.strip()[:120]})
    return {
        "ok": True,
        "no_known_objects": no_known,
        "close_hits_60arcsec": close_hits,
        "raw_snippet": txt[:800],
    }


def query_skybot(ra_deg: float, dec_deg: float, mjd_utc: float, obs_code: str = "500", radius_arcsec: int = 1200) -> dict:
    """Query IMCCE SkyBoT conesearch (`ssp.imcce.fr`) and check close (<60\") matches."""
    jd = mjd_utc + 2400000.5
    r = requests.get(
        SKYBOT_URL,
        params={
            "-ep": f"{jd:.6f}",
            "-ra": f"{ra_deg:.6f}",
            "-dec": f"{dec_deg:.6f}",
            "-rs": str(radius_arcsec),
            "-observer": obs_code,
            "-mime": "text",
        },
        headers={"User-Agent": "itf-tno-hunt/1.0"},
        timeout=45,
    )
    r.raise_for_status()
    lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#") and "No solar system object" not in ln]
    close_hits = []
    for ln in lines:
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) >= 8:
            try:
                sep = float(parts[7])
                if sep <= 60.0:
                    close_hits.append({"name": parts[1], "sep_arcsec": sep, "class": parts[4], "mv": parts[5]})
            except ValueError:
                pass
    return {"ok": True, "n_hits_cone": len(lines), "close_hits_60arcsec": close_hits, "lines": lines[:10]}


def export_mpc_bundle(cand: dict, out_dir: Path, label: str) -> Path:
    """Write 80-column MPC observation block and identification receipt JSON."""
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_df: pd.DataFrame = cand["obs_df"]
    lines80 = [str(x) for x in obs_df["line80"]]
    (out_dir / f"{label}.obs").write_text("\n".join(lines80) + "\n")

    summary = {k: v for k, v in cand.items() if k != "obs_df"}
    (out_dir / f"{label}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out_dir / f"{label}.obs"
