"""Exact DE440 topocentric geometry, Stumpff 2-body propagator, HelioLinC state mapping, and 9-body integrator."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    BarycentricTrueEcliptic,
    CartesianDifferential,
    CartesianRepresentation,
    EarthLocation,
    SkyCoord,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
from astropy.time import Time
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"

# IAU / DE440 constants in AU, Julian day (TDB)
GM_SUN = 2.959122082855911e-4  # AU^3 / d^2
C_AUD = 173.14463267424034     # AU / d
R_EARTH_AU = 6378136.6 / 149597870700.0
ARCSEC_PER_RAD = 206264.80624709636

# Sun + 8 planets (Earth-Moon Barycenter treated as one smooth body for perturbation)
BODY_GMS = [
    ("sun", GM_SUN),
    ("mercury", GM_SUN / 6023600.0),
    ("venus", GM_SUN / 408523.71),
    ("earth-moon-barycenter", GM_SUN / 328900.5614),
    ("mars", GM_SUN / 3098703.59),
    ("jupiter", GM_SUN / 1047.348644),
    ("saturn", GM_SUN / 3497.898),
    ("uranus", GM_SUN / 22902.98),
    ("neptune", GM_SUN / 19412.24),
]

_SPLINES_CACHE: dict | None = None


def build_or_load_de440_splines(
    mjd_min: float = 51000.0,
    mjd_max: float = 61600.0,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Build or load cached DE440 barycentric position splines (AU) for Sun + 8 planets."""
    global _SPLINES_CACHE
    if _SPLINES_CACHE is not None:
        return _SPLINES_CACHE

    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "de440_bary_splines.npz"
    if npz_path.exists():
        z = np.load(npz_path)
        if float(z["mjd_min"]) <= mjd_min and float(z["mjd_max"]) >= mjd_max:
            t_grid = z["t_grid"]
            t_earth = z["t_earth"]
            splines = {}
            for name, gm in BODY_GMS:
                pos = z[f"pos_{name}"]
                vel = z[f"vel_{name}"]
                splines[name] = {
                    "gm": gm,
                    "pos": CubicSpline(t_grid, pos, axis=0),
                    "vel": CubicSpline(t_grid, vel, axis=0),
                }
            splines["earth_obs"] = {
                "pos": CubicSpline(t_earth, z["pos_earth_obs"], axis=0),
                "vel": CubicSpline(t_earth, z["vel_earth_obs"], axis=0),
            }
            _SPLINES_CACHE = splines
            return splines

    solar_system_ephemeris.set("de440")
    t_grid = np.arange(mjd_min, mjd_max + 0.5, 1.0, dtype=np.float64)
    t_ast = Time(t_grid, format="mjd", scale="tdb")

    save_dict: dict[str, np.ndarray] = {
        "mjd_min": np.array(mjd_min),
        "mjd_max": np.array(mjd_max),
        "t_grid": t_grid,
    }
    splines = {}
    for name, gm in BODY_GMS:
        p, v = get_body_barycentric_posvel(name, t_ast)
        pos_au = p.xyz.to_value(u.AU).T
        vel_aud = v.xyz.to_value(u.AU / u.d).T
        save_dict[f"pos_{name}"] = pos_au
        save_dict[f"vel_{name}"] = vel_aud
        splines[name] = {
            "gm": gm,
            "pos": CubicSpline(t_grid, pos_au, axis=0),
            "vel": CubicSpline(t_grid, vel_aud, axis=0),
        }

    # Finer 0.25 d grid for Earth geocenter (for smooth topocentric observer)
    t_earth = np.arange(mjd_min, mjd_max + 0.125, 0.25, dtype=np.float64)
    p_e, v_e = get_body_barycentric_posvel("earth", Time(t_earth, format="mjd", scale="tdb"))
    pos_e = p_e.xyz.to_value(u.AU).T
    vel_e = v_e.xyz.to_value(u.AU / u.d).T
    save_dict["t_earth"] = t_earth
    save_dict["pos_earth_obs"] = pos_e
    save_dict["vel_earth_obs"] = vel_e
    splines["earth_obs"] = {
        "pos": CubicSpline(t_earth, pos_e, axis=0),
        "vel": CubicSpline(t_earth, vel_e, axis=0),
    }

    np.savez_compressed(npz_path, **save_dict)
    _SPLINES_CACHE = splines
    return splines


def utc_to_tdb_mjd(mjd_utc: np.ndarray | float) -> np.ndarray:
    """Convert UTC MJD array/scalar to TDB MJD."""
    arr = np.atleast_1d(np.asarray(mjd_utc, dtype=np.float64))
    return Time(arr, format="mjd", scale="utc").tdb.mjd


def observer_states(
    mjd_utc: np.ndarray,
    obs_codes: list[str] | np.ndarray,
    obscodes_map: Dict[str, Tuple[float, float, float, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (mjd_tdb, r_obs_helio, v_obs_helio, r_obs_bary, v_obs_bary) in AU and AU/d."""
    splines = build_or_load_de440_splines()
    mjd_utc_arr = np.asarray(mjd_utc, dtype=np.float64)
    t_obj = Time(mjd_utc_arr, format="mjd", scale="utc")
    tdb_mjd = t_obj.tdb.mjd

    r_earth_b = splines["earth_obs"]["pos"](tdb_mjd)
    v_earth_b = splines["earth_obs"]["vel"](tdb_mjd)
    r_sun_b = splines["sun"]["pos"](tdb_mjd)
    v_sun_b = splines["sun"]["vel"](tdb_mjd)

    n = len(mjd_utc_arr)
    topo_pos = np.zeros((n, 3), dtype=np.float64)
    topo_vel = np.zeros((n, 3), dtype=np.float64)

    codes_arr = np.asarray(obs_codes, dtype=str)
    for code in np.unique(codes_arr):
        mask = codes_arr == code
        lon_deg, rcos, rsin, _ = obscodes_map[code]
        lon_rad = math.radians(lon_deg)
        x = R_EARTH_AU * rcos * math.cos(lon_rad)
        y = R_EARTH_AU * rcos * math.sin(lon_rad)
        z = R_EARTH_AU * rsin
        loc = EarthLocation.from_geocentric(x, y, z, unit=u.AU)
        p_g, v_g = loc.get_gcrs_posvel(t_obj[mask])
        topo_pos[mask] = p_g.xyz.to_value(u.AU).T
        topo_vel[mask] = v_g.xyz.to_value(u.AU / u.d).T

    r_bary = r_earth_b + topo_pos
    v_bary = v_earth_b + topo_vel
    r_helio = r_bary - r_sun_b
    v_helio = v_bary - v_sun_b
    return tdb_mjd, r_helio, v_helio, r_bary, v_bary


def radec_to_unit_and_rate(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dra_cosdec_deg_d: np.ndarray,
    ddec_deg_d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert sky (ra, dec) and angular rates to 3D unit vector u and udot (rad/d)."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    ca, sa = np.cos(ra), np.sin(ra)
    cd, sd = np.cos(dec), np.sin(dec)

    u_vec = np.stack([cd * ca, cd * sa, sd], axis=-1)
    # Basis vectors e_ra, e_dec
    e_ra = np.stack([-sa, ca, np.zeros_like(ca)], axis=-1)
    e_dec = np.stack([-sd * ca, -sd * sa, cd], axis=-1)

    v_ra = np.radians(dra_cosdec_deg_d)[:, None]
    v_dec = np.radians(ddec_deg_d)[:, None]
    udot = v_ra * e_ra + v_dec * e_dec
    return u_vec, udot


def tracklet_to_helio_states(
    t_tdb: np.ndarray,
    u_vec: np.ndarray,
    udot: np.ndarray,
    obs_r_helio: np.ndarray,
    obs_v_helio: np.ndarray,
    r0: float,
    rdot0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """HelioLinC algebraic inversion from 4D tracklets + (r0, rdot0) to 6D heliocentric states."""
    b = np.einsum("ij,ij->i", obs_r_helio, u_vec)
    c = np.einsum("ij,ij->i", obs_r_helio, obs_r_helio) - r0 * r0
    disc = b * b - c
    valid = disc > 1e-8
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    rho = -b + sqrt_d
    valid &= rho > 0.05

    r_vec = obs_r_helio + rho[:, None] * u_vec
    t_emit = t_tdb - rho / C_AUD
    rhs = r0 * rdot0 - np.einsum("ij,ij->i", r_vec, obs_v_helio + rho[:, None] * udot)
    rhodot = np.where(valid, rhs / np.maximum(sqrt_d, 1e-8), 0.0)
    v_vec = obs_v_helio + rhodot[:, None] * u_vec + rho[:, None] * udot

    # Allow moderate excess energy during hypothesis screening (short tracklets have noisy udot)
    v2 = np.einsum("ij,ij->i", v_vec, v_vec)
    valid &= v2 < (2.0 * GM_SUN / r0) * 1.8
    return r_vec, v_vec, t_emit, valid


def _stumpff_c2_c3(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Stumpff functions c2(z), c3(z)."""
    if np.all(z > 1e-6):
        sz = np.sqrt(z)
        return (1.0 - np.cos(sz)) / z, (sz - np.sin(sz)) / (sz * z)

    c2 = np.empty_like(z)
    c3 = np.empty_like(z)

    pos = z > 1e-6
    neg = z < -1e-6
    mid = ~(pos | neg)

    if np.any(pos):
        sz = np.sqrt(z[pos])
        c2[pos] = (1.0 - np.cos(sz)) / z[pos]
        c3[pos] = (sz - np.sin(sz)) / (sz * z[pos])
    if np.any(neg):
        sz = np.minimum(np.sqrt(-z[neg]), 40.0)
        nz = np.maximum(-z[neg], 1e-6)
        c2[neg] = (np.cosh(sz) - 1.0) / nz
        c3[neg] = (np.sinh(sz) - sz) / (nz * sz)
    if np.any(mid):
        zm = z[mid]
        c2[mid] = 0.5 - zm / 24.0 + (zm * zm) / 720.0
        c3[mid] = 1.0 / 6.0 - zm / 120.0 + (zm * zm) / 5040.0
    return c2, c3


def kepler_propagate_vec(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: np.ndarray | float,
    mu: float = GM_SUN,
    max_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized universal-variable 2-body propagation for N states."""
    r0 = np.atleast_2d(np.asarray(r0, dtype=np.float64))
    v0 = np.atleast_2d(np.asarray(v0, dtype=np.float64))
    dt_arr = np.broadcast_to(np.asarray(dt, dtype=np.float64), (r0.shape[0],)).copy()

    r0_norm = np.linalg.norm(r0, axis=1)
    v0_sq = np.einsum("ij,ij->i", v0, v0)
    rdotv0 = np.einsum("ij,ij->i", r0, v0)
    alpha = 2.0 / r0_norm - v0_sq / mu
    sqrt_mu = math.sqrt(mu)

    # Initial guess for universal anomaly chi
    chi = np.where(
        alpha > 1e-6,
        sqrt_mu * dt_arr * alpha,
        np.sign(dt_arr) * np.sqrt(np.maximum(1e-8, mu)) * np.abs(dt_arr) / r0_norm,
    )

    for _ in range(max_iter):
        z = np.clip(alpha * chi * chi, -1600.0, 1e6)
        c2, c3 = _stumpff_c2_c3(z)
        chi2 = chi * chi
        chi3 = chi2 * chi
        r_val = chi2 * c2 + (rdotv0 / sqrt_mu) * chi * (1.0 - z * c3) + r0_norm * (1.0 - z * c2)
        f_chi = (
            (r0_norm * rdotv0 / sqrt_mu) * chi2 * c2
            + (1.0 - alpha * r0_norm) * chi3 * c3
            + r0_norm * chi
            - sqrt_mu * dt_arr
        )
        step = np.clip(f_chi / np.maximum(np.abs(r_val), 1e-12), -5.0, 5.0)
        chi -= step
        if np.max(np.abs(step)) < 1e-9:
            break

    z = alpha * chi * chi
    c2, c3 = _stumpff_c2_c3(z)
    chi2 = chi * chi
    chi3 = chi2 * chi

    f = 1.0 - (chi2 / r0_norm) * c2
    g = dt_arr - (chi3 / sqrt_mu) * c3
    r = f[:, None] * r0 + g[:, None] * v0
    r_norm = np.linalg.norm(r, axis=1)
    fdot = (sqrt_mu / (r_norm * r0_norm)) * (z * c3 - 1.0) * chi
    gdot = 1.0 - (chi2 / r_norm) * c2
    v = fdot[:, None] * r0 + gdot[:, None] * v0
    return r, v


def predict_sky_2body(
    r0: np.ndarray,
    v0: np.ndarray,
    t0_tdb: float,
    t_obs_tdb: np.ndarray,
    obs_r_helio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict topocentric (ra_deg, dec_deg) with 2-pass light-travel-time correction."""
    n = len(t_obs_tdb)
    r_init = np.broadcast_to(r0, (n, 3))
    v_init = np.broadcast_to(v0, (n, 3))

    dt = t_obs_tdb - t0_tdb
    r_obj, v_obj = kepler_propagate_vec(r_init, v_init, dt)
    rho = np.linalg.norm(r_obj - obs_r_helio, axis=1)
    vec = (r_obj - v_obj * (rho[:, None] / C_AUD)) - obs_r_helio
    dist = np.linalg.norm(vec, axis=1)
    ra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(vec[:, 2] / dist, -1.0, 1.0)))
    return ra, dec


def sky_residuals_arcsec(
    ra_obs: np.ndarray, dec_obs: np.ndarray, ra_pred: np.ndarray, dec_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tangent-plane (dra*cosdec, ddec) residuals in arcsec."""
    dra = ((ra_obs - ra_pred + 180.0) % 360.0) - 180.0
    ddec = dec_obs - dec_pred
    cosd = np.cos(np.radians(dec_obs))
    return dra * cosd * 3600.0, ddec * 3600.0


def state_to_ecliptic_elements(r_helio: np.ndarray, v_helio: np.ndarray, t_tdb: float) -> dict:
    """Convert heliocentric ICRS state (AU, AU/d) to heliocentric ecliptic J2000 elements."""
    sc = SkyCoord(
        x=r_helio[0] * u.AU,
        y=r_helio[1] * u.AU,
        z=r_helio[2] * u.AU,
        v_x=v_helio[0] * (u.AU / u.d),
        v_y=v_helio[1] * (u.AU / u.d),
        v_z=v_helio[2] * (u.AU / u.d),
        representation_type="cartesian",
        differential_type="cartesian",
        frame="icrs",
    ).transform_to(BarycentricTrueEcliptic(equinox="J2000"))

    r_vec = sc.cartesian.xyz.to_value(u.AU)
    v_vec = sc.velocity.d_xyz.to_value(u.AU / u.d)
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    rv = float(np.dot(r_vec, v_vec))

    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    n = float(np.linalg.norm(n_vec))

    e_vec = ((v2 - GM_SUN / r) * r_vec - rv * v_vec) / GM_SUN
    e = float(np.linalg.norm(e_vec))
    energy = v2 / 2.0 - GM_SUN / r
    a = -GM_SUN / (2.0 * energy) if abs(energy) > 1e-12 else float("inf")
    q = a * (1.0 - e) if np.isfinite(a) else r

    inc = math.degrees(math.acos(np.clip(h_vec[2] / max(h, 1e-15), -1.0, 1.0)))
    if n > 1e-12:
        omega_node = math.degrees(math.acos(np.clip(n_vec[0] / n, -1.0, 1.0)))
        if n_vec[1] < 0:
            omega_node = 360.0 - omega_node
        arg_peri = math.degrees(math.acos(np.clip(np.dot(n_vec, e_vec) / max(n * e, 1e-15), -1.0, 1.0)))
        if e_vec[2] < 0:
            arg_peri = 360.0 - arg_peri
    else:
        omega_node = 0.0
        arg_peri = 0.0

    nu = math.acos(np.clip(np.dot(e_vec, r_vec) / max(e * r, 1e-15), -1.0, 1.0))
    if rv < 0:
        nu = 2.0 * math.pi - nu

    if e < 1.0:
        E = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(nu / 2.0))
        M = math.degrees(E - e * math.sin(E)) % 360.0
    else:
        M = 0.0

    return {
        "epoch_mjd_tdb": float(t_tdb),
        "r_helio": r,
        "a": float(a),
        "e": e,
        "q": float(q),
        "Q": float(a * (1.0 + e)) if (np.isfinite(a) and e < 1.0) else float("inf"),
        "inc": inc,
        "Omega": omega_node,
        "omega": arg_peri,
        "M": M,
    }


def fit_orbit_2body(
    obs_tdb: np.ndarray,
    obs_ra: np.ndarray,
    obs_dec: np.ndarray,
    obs_r_helio: np.ndarray,
    r_init: np.ndarray,
    v_init: np.ndarray,
    t_ref: float,
    max_nfev: int = 120,
    bound_prior: bool = True,
    short_arc_prior: bool = False,
) -> dict:
    """Fast 6D bound 2-body nonlinear least-squares orbit fit."""
    # Scale state for numerical stability: position in AU, velocity in AU/(100 d)
    v_scale = 100.0
    x0 = np.concatenate([r_init, v_init * v_scale])

    def fun(x: np.ndarray) -> np.ndarray:
        r0 = x[:3]
        v0 = x[3:] / v_scale
        ra_p, dec_p = predict_sky_2body(r0, v0, t_ref, obs_tdb, obs_r_helio)
        rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
        res_vec = np.concatenate([rx, ry])
        if bound_prior or short_arc_prior:
            rn = float(np.linalg.norm(r0))
            v2 = float(np.dot(v0, v0))
            v_esc2 = 2.0 * GM_SUN / max(rn, 0.2)
            extras = []
            if bound_prior:
                # Soft barrier keeps short arcs from wandering into hyperbolic/sungrazing solutions
                extras.append(max(0.0, (v2 / v_esc2) - 0.92) * 50.0)
                extras.append(max(0.0, 1.5 - rn) * 50.0)
            if short_arc_prior:
                # Gentle eccentricity & circular-speed regularizer for degenerate single-opp arcs
                rv = float(np.dot(r0, v0))
                e_vec = ((v2 - GM_SUN / max(rn, 0.2)) * r0 - rv * v0) / GM_SUN
                e_inst = float(np.linalg.norm(e_vec))
                v_circ = math.sqrt(GM_SUN / max(rn, 0.2))
                extras.append(0.35 * e_inst)
                extras.append(0.25 * (math.sqrt(v2) - v_circ) / max(v_circ, 1e-6))
            res_vec = np.append(res_vec, extras)
        return res_vec

    res = least_squares(fun, x0, method="lm", max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
    r_fit = res.x[:3]
    v_fit = res.x[3:] / v_scale

    ra_p, dec_p = predict_sky_2body(r_fit, v_fit, t_ref, obs_tdb, obs_r_helio)
    rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
    tot = np.hypot(rx, ry)
    rms = float(np.sqrt(np.mean(tot ** 2)))
    max_r = float(np.max(tot))
    el = state_to_ecliptic_elements(r_fit, v_fit, t_ref)

    return {
        "r_helio_vec": r_fit,
        "v_helio_vec": v_fit,
        "t_ref": float(t_ref),
        "elements": el,
        "rms_arcsec": rms,
        "max_resid_arcsec": max_r,
        "resids_arcsec": tot,
        "success": bool(res.success),
    }


def _nbody_rhs(t: float, y: np.ndarray, splines: dict) -> np.ndarray:
    """9-body DE440 barycentric gravitational acceleration (AU/d^2)."""
    r = y[:3]
    acc = np.zeros(3, dtype=np.float64)
    for name, _ in BODY_GMS:
        sp = splines[name]
        rb = sp["pos"](t)
        d = rb - r
        dist2 = float(np.dot(d, d))
        acc += sp["gm"] * d / (dist2 * math.sqrt(dist2))
    return np.concatenate([y[3:], acc])


def propagate_nbody(
    r_bary: np.ndarray,
    v_bary: np.ndarray,
    t0_tdb: float,
    t_eval_tdb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate barycentric ICRS state under 9-body DE440 gravity."""
    splines = build_or_load_de440_splines()
    t_eval = np.asarray(t_eval_tdb, dtype=np.float64)
    y0 = np.concatenate([r_bary, v_bary])

    pos_out = np.empty((len(t_eval), 3), dtype=np.float64)
    vel_out = np.empty((len(t_eval), 3), dtype=np.float64)

    fwd = t_eval >= t0_tdb
    bwd = t_eval < t0_tdb

    for mask, sign in ((fwd, 1.0), (bwd, -1.0)):
        if not np.any(mask):
            continue
        ts = t_eval[mask]
        ts_unique, inv_idx = np.unique(ts, return_inverse=True)
        if sign < 0:
            ts_sorted = ts_unique[::-1]
            # map inv_idx from ascending unique to descending ts_sorted
            inv_sorted = (len(ts_unique) - 1) - inv_idx
        else:
            ts_sorted = ts_unique
            inv_sorted = inv_idx
        t_end = float(ts_sorted[-1]) + sign * 0.05
        sol = solve_ivp(
            _nbody_rhs,
            (t0_tdb, t_end),
            y0,
            method="DOP853",
            t_eval=ts_sorted,
            args=(splines,),
            rtol=1e-11,
            atol=1e-13,
        )
        if not sol.success:
            raise RuntimeError(f"DOP853 integration failed: {sol.message}")
        idx = np.flatnonzero(mask)
        pos_out[idx] = sol.y[:3, inv_sorted].T
        vel_out[idx] = sol.y[3:, inv_sorted].T

    return pos_out, vel_out


def predict_sky_nbody(
    r0_bary: np.ndarray,
    v0_bary: np.ndarray,
    t0_tdb: float,
    t_obs_tdb: np.ndarray,
    obs_r_bary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict topocentric (ra_deg, dec_deg) under 9-body DE440 with 2-pass light time."""
    r_obj, _ = propagate_nbody(r0_bary, v0_bary, t0_tdb, t_obs_tdb)
    rho = np.linalg.norm(r_obj - obs_r_bary, axis=1)
    r_obj, _ = propagate_nbody(r0_bary, v0_bary, t0_tdb, t_obs_tdb - rho / C_AUD)

    vec = r_obj - obs_r_bary
    dist = np.linalg.norm(vec, axis=1)
    ra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(vec[:, 2] / dist, -1.0, 1.0)))
    return ra, dec


def fit_orbit_nbody(
    obs_tdb: np.ndarray,
    obs_ra: np.ndarray,
    obs_dec: np.ndarray,
    obs_r_bary: np.ndarray,
    r_init_bary: np.ndarray,
    v_init_bary: np.ndarray,
    t_ref: float,
    max_nfev: int = 60,
) -> dict:
    """Full 9-body DE440 Levenberg-Marquardt orbit fit + covariance matrix."""
    splines = build_or_load_de440_splines()
    v_scale = 100.0
    x0 = np.concatenate([r_init_bary, v_init_bary * v_scale])

    def fun(x: np.ndarray) -> np.ndarray:
        r0 = x[:3]
        v0 = x[3:] / v_scale
        ra_p, dec_p = predict_sky_nbody(r0, v0, t_ref, obs_tdb, obs_r_bary)
        rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
        return np.concatenate([rx, ry])

    res = least_squares(fun, x0, method="lm", max_nfev=max_nfev, xtol=1e-9, ftol=1e-9, diff_step=1e-7)
    r_fit_b = res.x[:3]
    v_fit_b = res.x[3:] / v_scale

    ra_p, dec_p = predict_sky_nbody(r_fit_b, v_fit_b, t_ref, obs_tdb, obs_r_bary)
    rx, ry = sky_residuals_arcsec(obs_ra, obs_dec, ra_p, dec_p)
    tot = np.hypot(rx, ry)
    rms = float(np.sqrt(np.mean(tot ** 2)))
    max_r = float(np.max(tot))

    # Heliocentric state at t_ref for standard orbital elements
    r_sun = splines["sun"]["pos"](t_ref)
    v_sun = splines["sun"]["vel"](t_ref)
    el = state_to_ecliptic_elements(r_fit_b - r_sun, v_fit_b - v_sun, t_ref)

    # Covariance in (r_bary, v_bary)
    dof = max(1, len(res.fun) - 6)
    s2 = float(np.sum(res.fun ** 2)) / dof
    try:
        jtj = res.jac.T @ res.jac
        cov_scaled = s2 * np.linalg.pinv(jtj)
        scale_vec = np.array([1.0, 1.0, 1.0, 1.0 / v_scale, 1.0 / v_scale, 1.0 / v_scale])
        cov = cov_scaled * np.outer(scale_vec, scale_vec)
    except Exception:
        cov = np.eye(6) * 1e-6

    return {
        "r_bary_vec": r_fit_b,
        "v_bary_vec": v_fit_b,
        "t_ref": float(t_ref),
        "elements": el,
        "rms_arcsec": rms,
        "max_resid_arcsec": max_r,
        "resids_arcsec": tot,
        "cov_6x6": cov,
        "success": bool(res.success),
    }


def helio_to_bary(r_helio: np.ndarray, v_helio: np.ndarray, t_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert heliocentric state to barycentric state at `t_ref` TDB."""
    splines = build_or_load_de440_splines()
    return r_helio + splines["sun"]["pos"](t_ref), v_helio + splines["sun"]["vel"](t_ref)
