"""Download and parse MPC master files (itf.txt.gz, MPCORB.DAT.gz, ObsCodes.html)."""
from __future__ import annotations

import gzip
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"

MPC_URLS = {
    "itf.txt.gz": "https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz",
    "MPCORB.DAT.gz": "https://www.minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz",
    "ObsCodes.html": "https://www.minorplanetcenter.net/iau/lists/ObsCodes.html",
}

OPTICAL_TYPES = set("CAPEBecpaTX")


def download_mpc_files(cache_dir: Path = CACHE_DIR, force: bool = False) -> dict[str, Path]:
    """Download MPC ITF, MPCORB, and ObsCodes into `cache_dir` if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in MPC_URLS.items():
        dest = cache_dir / fname
        if not force and dest.exists() and dest.stat().st_size > 0:
            paths[fname] = dest
            continue
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest)
        paths[fname] = dest
    return paths


def load_obscodes(path: Path | None = None) -> Dict[str, Tuple[float, float, float, str]]:
    """Parse MPC ObsCodes.html into `{code: (lon_deg, rho_cos_phi, rho_sin_phi, name)}`."""
    if path is None:
        path = CACHE_DIR / "ObsCodes.html"
    codes: Dict[str, Tuple[float, float, float, str]] = {}
    with open(path, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 30 or line.startswith("<") or line.startswith("Code"):
                continue
            code = line[0:3].strip()
            if len(code) != 3:
                continue
            lon_s = line[4:13].strip()
            cos_s = line[13:21].strip()
            sin_s = line[21:30].strip()
            name = line[30:].strip()
            if not (lon_s and cos_s and sin_s):
                continue
            try:
                codes[code] = (float(lon_s), float(cos_s), float(sin_s), name)
            except ValueError:
                continue
    return codes


def ymd_to_mjd(year: int, month: int, day_frac: float) -> float:
    """Convert Gregorian UTC calendar date + day fraction to MJD."""
    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    jdn = int(day_frac) + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return (jdn - 2400001) + (day_frac - int(day_frac))


def _fit_tracklet_tangent(mjd: np.ndarray, ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Fit linear motion on tangent plane around mean epoch."""
    t_mean = float(np.mean(mjd))
    dt = mjd - t_mean

    # Circular mean for RA to handle 0/360 wrap safely
    ra_rad = np.radians(ra_deg)
    ra0 = math.atan2(float(np.mean(np.sin(ra_rad))), float(np.mean(np.cos(ra_rad))))
    if ra0 < 0:
        ra0 += 2.0 * math.pi
    dec0 = math.radians(float(np.mean(dec_deg)))

    dra = (ra_rad - ra0 + math.pi) % (2.0 * math.pi) - math.pi
    ddec = np.radians(dec_deg) - dec0
    cos_d0 = math.cos(dec0)
    xi = dra * cos_d0 * 206264.80624709636
    eta = ddec * 206264.80624709636

    # Ordinary least squares y = a + b * dt
    denom = float(np.dot(dt, dt))
    if denom <= 1e-12:
        return t_mean, math.degrees(ra0), math.degrees(dec0), 0.0, 0.0, 99.0

    xi_0 = float(np.mean(xi))
    eta_0 = float(np.mean(eta))
    v_xi = float(np.dot(dt, xi - xi_0) / denom)      # arcsec / day
    v_eta = float(np.dot(dt, eta - eta_0) / denom)    # arcsec / day

    res_xi = xi - (xi_0 + v_xi * dt)
    res_eta = eta - (eta_0 + v_eta * dt)
    rms = float(math.sqrt(np.mean(res_xi ** 2 + res_eta ** 2)))

    # Recenter (ra, dec) to the fitted intercept at t_mean
    ra_fit = (math.degrees(ra0 + (xi_0 / 206264.80624709636) / max(cos_d0, 1e-6))) % 360.0
    dec_fit = math.degrees(dec0 + eta_0 / 206264.80624709636)
    dra_cosdec_deg_d = v_xi / 3600.0
    ddec_deg_d = v_eta / 3600.0
    return t_mean, ra_fit, dec_fit, dra_cosdec_deg_d, ddec_deg_d, rms


def parse_itf(
    itf_path: Path | None = None,
    obscodes_path: Path | None = None,
    cache_dir: Path = CACHE_DIR,
    max_slow_rate: float = 30.0,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse `itf.txt.gz` into tracklets and slow-mover raw observations, with disk caching."""
    if itf_path is None:
        itf_path = cache_dir / "itf.txt.gz"
    if obscodes_path is None:
        obscodes_path = cache_dir / "ObsCodes.html"

    trk_csv = cache_dir / "itf_tracklets.csv.gz"
    obs_csv = cache_dir / "itf_slow_obs.csv.gz"
    stats_json = cache_dir / "itf_parse_stats.json"

    if not force and trk_csv.exists() and obs_csv.exists() and stats_json.exists():
        import json
        return (
            pd.read_csv(trk_csv),
            pd.read_csv(obs_csv),
            json.loads(stats_json.read_text()),
        )

    obscodes = load_obscodes(obscodes_path)
    grouped: dict[tuple[str, str], list[tuple[float, float, float, float, str, str]]] = defaultdict(list)

    n_lines = 0
    n_skipped_type = 0
    n_skipped_blank_trk = 0
    n_skipped_obscode = 0
    n_skipped_parse = 0

    with gzip.open(itf_path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            n_lines += 1
            if len(line) < 80:
                n_skipped_parse += 1
                continue
            obs_type = line[14]
            if obs_type not in OPTICAL_TYPES:
                n_skipped_type += 1
                continue
            trksub = line[5:12].strip()
            if not trksub:
                n_skipped_blank_trk += 1
                continue
            obs_code = line[77:80].strip()
            if obs_code not in obscodes:
                n_skipped_obscode += 1
                continue
            try:
                yr = int(line[15:19])
                mo = int(line[20:22])
                dy = float(line[23:32])
                mjd = ymd_to_mjd(yr, mo, dy)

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
                mag = float(mag_s) if mag_s else np.nan
                band = line[70].strip() or " "
            except ValueError:
                n_skipped_parse += 1
                continue

            grouped[(trksub, obs_code)].append((mjd, ra_deg, dec_deg, mag, band, line[:80]))

    trk_rows = []
    slow_obs_rows = []
    n_singletons = 0
    n_bad_span = 0
    n_bad_rms = 0

    trk_id = 0
    for (trksub, obs_code), obs_list in grouped.items():
        if len(obs_list) < 2:
            n_singletons += 1
            continue
        obs_list.sort(key=lambda x: x[0])

        # Split if gap > 0.5 d inside same (trksub, obs_code)
        sub_chunks = []
        cur = [obs_list[0]]
        for item in obs_list[1:]:
            if item[0] - cur[-1][0] > 0.5:
                sub_chunks.append(cur)
                cur = [item]
            else:
                cur.append(item)
        sub_chunks.append(cur)

        for chunk in sub_chunks:
            if len(chunk) < 2:
                n_singletons += 1
                continue
            dt_span = chunk[-1][0] - chunk[0][0]
            if dt_span < 0.004 or dt_span > 0.5:
                n_bad_span += 1
                continue

            mjd_arr = np.array([c[0] for c in chunk], dtype=np.float64)
            ra_arr = np.array([c[1] for c in chunk], dtype=np.float64)
            dec_arr = np.array([c[2] for c in chunk], dtype=np.float64)
            mag_arr = np.array([c[3] for c in chunk], dtype=np.float64)

            t_mean, ra_fit, dec_fit, v_ra, v_dec, rms = _fit_tracklet_tangent(mjd_arr, ra_arr, dec_arr)
            if rms > 2.0:
                n_bad_rms += 1
                continue

            rate = math.hypot(v_ra, v_dec) * 3600.0 / 24.0
            valid_mags = mag_arr[np.isfinite(mag_arr)]
            mean_mag = float(np.median(valid_mags)) if len(valid_mags) else np.nan
            yr_approx = int(round(1858.878 + t_mean / 365.2425))

            tid = trk_id
            trk_id += 1
            trk_rows.append({
                "trk_id": tid,
                "trksub": trksub,
                "obs_code": obs_code,
                "t_mean_mjd": t_mean,
                "dt_span_d": dt_span,
                "year": yr_approx,
                "ra_deg": ra_fit,
                "dec_deg": dec_fit,
                "dra_cosdec_deg_d": v_ra,
                "ddec_deg_d": v_dec,
                "rate_arcsec_hr": rate,
                "linear_rms_arcsec": rms,
                "n_obs": len(chunk),
                "mean_mag": mean_mag,
            })

            if rate <= max_slow_rate:
                for mjd_i, ra_i, dec_i, mag_i, band_i, raw80 in chunk:
                    slow_obs_rows.append({
                        "trk_id": tid,
                        "trksub": trksub,
                        "obs_code": obs_code,
                        "mjd_utc": mjd_i,
                        "ra_deg": ra_i,
                        "dec_deg": dec_i,
                        "mag": mag_i,
                        "band": band_i,
                        "line80": raw80,
                    })

    trk_df = pd.DataFrame(trk_rows)
    obs_df = pd.DataFrame(slow_obs_rows)
    trk_df.to_csv(trk_csv, index=False, compression="gzip")
    obs_df.to_csv(obs_csv, index=False, compression="gzip")

    stats = {
        "n_lines": n_lines,
        "n_skipped_type": n_skipped_type,
        "n_skipped_blank_trk": n_skipped_blank_trk,
        "n_skipped_obscode": n_skipped_obscode,
        "n_skipped_parse": n_skipped_parse,
        "n_singletons": n_singletons,
        "n_bad_span": n_bad_span,
        "n_bad_rms": n_bad_rms,
        "n_valid_tracklets": int(len(trk_df)),
        "n_slow_tracklets_le_30": int((trk_df["rate_arcsec_hr"] <= max_slow_rate).sum()),
        "n_slow_obs": int(len(obs_df)),
    }
    import json
    stats_json.write_text(json.dumps(stats, indent=2))
    return trk_df, obs_df, stats
