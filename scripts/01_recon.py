"""Step 2: Live endpoint reconnaissance for DECam archival TNO hunting."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pandas as pd
import requests

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TAP_URL = "https://datalab.noirlab.edu/tap/sync"
SIA_URL = "https://datalab.noirlab.edu/sia/nsc_dr2"
CUTOUT_URL = "https://datalab.noirlab.edu/svc/cutout"
ASTROARCHIVE_URL = "https://astroarchive.noirlab.edu/api/advsearch/find/"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SKYBOT_URL = "https://vo.imcce.fr/webservices/skybot/skybotconesearch_query.php"
MPCHECK_URL = "https://cgi.minorplanetcenter.net/cgi-bin/mpcheck.cgi"
LS_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.fits"


def tap_csv(adql: str, timeout: int = 60) -> tuple[pd.DataFrame, float]:
    t0 = time.time()
    r = requests.post(
        TAP_URL,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=timeout,
    )
    dt = time.time() - t0
    r.raise_for_status()
    text = r.text
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"TAP returned XML/HTML error: {text[:400]}")
    return pd.read_csv(io.StringIO(text)), dt


def main() -> None:
    status: dict = {}

    # 1. NOIRLab nsc_dr2 schemas
    print("=== 1. NOIRLab nsc_dr2 TAP schemas ===")
    schemas = {}
    for tbl in ("nsc_dr2.exposure", "nsc_dr2.meas", "nsc_dr2.object"):
        try:
            df, dt = tap_csv(f"SELECT TOP 3 * FROM {tbl}")
            schemas[tbl] = {"ok": True, "dt_s": round(dt, 2), "columns": list(df.columns)}
            print(f"{tbl}: OK ({dt:.2f}s), {len(df.columns)} cols: {list(df.columns)}")
            print(df.head(2).to_string(index=False))
        except Exception as exc:
            schemas[tbl] = {"ok": False, "error": repr(exc)}
            print(f"{tbl}: FAILED: {exc!r}")
    status["nsc_schemas"] = schemas

    # Test single DECam exposure + orphan join
    print("\n=== 1b. Single-exposure orphan join test ===")
    sample_exp = None
    try:
        exp_df, dt = tap_csv(
            "SELECT TOP 5 exposure, instrument, filter, exptime, mjd_obs, ra, dec, propid "
            "FROM nsc_dr2.exposure "
            "WHERE instrument = 'c4d' AND exptime >= 60 AND filter IN ('g','r','i','VR') "
            "AND mjd_obs BETWEEN 57069 AND 57096 AND ra BETWEEN 140 AND 150 AND dec BETWEEN -10 AND 0"
        )
        print(f"Exposure query ({dt:.2f}s):")
        print(exp_df.to_string(index=False))
        if not exp_df.empty:
            sample_exp = exp_df.iloc[0].to_dict()
            exp_name = str(sample_exp["exposure"])
            j_df, j_dt = tap_csv(
                "SELECT TOP 20 m.measid, m.exposure, m.objectid, m.mjd, m.ra, m.dec, "
                "m.ccdnum, m.x, m.y, m.mag_auto, m.magerr_auto, m.class_star, m.flags, "
                "o.ndet, o.deltamjd "
                "FROM nsc_dr2.meas AS m "
                "JOIN nsc_dr2.object AS o ON m.objectid = o.id "
                f"WHERE m.exposure = '{exp_name}' AND o.ndet <= 4 AND o.deltamjd < 0.25 AND m.flags = 0"
            )
            print(f"Join query for {exp_name}: {len(j_df)} rows in {j_dt:.2f}s")
            print(j_df.head(3).to_string(index=False))
            status["nsc_join_test"] = {"ok": True, "exposure": exp_name, "rows": len(j_df), "dt_s": round(j_dt, 2)}
    except Exception as exc:
        status["nsc_join_test"] = {"ok": False, "error": repr(exc)}
        print(f"Join test FAILED: {exc!r}")

    # 2. NOIRLab SIA / Cutout / AstroArchive FITS test
    print("\n=== 2. NOIRLab FITS cutout & TPV WCS test ===")
    try:
        from astropy.io import fits
        from astropy.wcs import WCS

        ra_t = float(sample_exp["ra"]) if sample_exp else 145.0
        dec_t = float(sample_exp["dec"]) if sample_exp else -6.0
        sia_r = requests.get(SIA_URL, params={"POS": f"{ra_t},{dec_t}", "SIZE": "0.1"}, timeout=45)
        sia_r.raise_for_status()
        print(f"SIA nsc_dr2 status={sia_r.status_code}, len={len(sia_r.text)}")

        # Also test AstroArchive advsearch for raw/cal DECam frames
        payload = {
            "outfields": ["archive_filename", "md5sum", "caldat", "dateobs_center", "ra_center", "dec_center", "ifilter", "exptime", "proc_type", "prod_type"],
            "search": [
                ["instrument", "decam"],
                ["proc_type", "instcal"],
                ["prod_type", "image"],
                ["ra_center", ra_t - 0.5, ra_t + 0.5],
                ["dec_center", dec_t - 0.5, dec_t + 0.5],
            ],
        }
        aa_r = requests.post(ASTROARCHIVE_URL, json=payload, params={"limit": 3}, timeout=45)
        aa_r.raise_for_status()
        aa_json = aa_r.json()
        print(f"AstroArchive hits: {len(aa_json.get('results', []))}")

        # Test datalab /svc/cutout with SIA access_url or SIA xml parsing
        # Extract first .fits URL from SIA XML
        import re
        urls = re.findall(r"https://datalab\.noirlab\.edu/svc/cutout\?[^\s<\"']+", sia_r.text)
        if not urls:
            # try generic fits URL or archive URL
            urls = re.findall(r"https?://[^\s<\"']+cutout[^\s<\"']+", sia_r.text)
        print(f"SIA cutout URLs found: {len(urls)}")
        cutout_ok = False
        if urls:
            u = urls[0].replace("&amp;", "&")
            f_r = requests.get(u, timeout=60)
            f_r.raise_for_status()
            hdul = fits.open(io.BytesIO(f_r.content))
            hdr = hdul[1].header if len(hdul) > 1 else hdul[0].header
            w = WCS(hdr)
            px, py = w.world_to_pixel_values(ra_t, dec_t)
            print(f"Cutout FITS HDUs={len(hdul)}, CTYPE1={hdr.get('CTYPE1')}, shape={(hdul[1].data if len(hdul)>1 else hdul[0].data).shape}, center_px=({px:.1f},{py:.1f})")
            cutout_ok = True
        status["noirlab_cutout"] = {"ok": cutout_ok, "sia_urls": len(urls), "aa_hits": len(aa_json.get("results", []))}
    except Exception as exc:
        status["noirlab_cutout"] = {"ok": False, "error": repr(exc)}
        print(f"NOIRLab cutout test FAILED: {exc!r}")

    # 3. JPL Horizons & astropy DE440 test
    print("\n=== 3. JPL Horizons & astropy DE440 ===")
    try:
        from astropy.coordinates import solar_system_ephemeris, get_body_barycentric_posvel
        from astropy.time import Time

        solar_system_ephemeris.set("de440")
        t = Time(56950.0, format="mjd", scale="tdb")
        pos, vel = get_body_barycentric_posvel("earth", t)
        print(f"DE440 Earth barycentric pos at MJD 56950: {pos.xyz.to_value('au')}")

        h_r = requests.get(
            HORIZONS_URL,
            params={
                "format": "json",
                "COMMAND": "'2014 UZ224'",
                "OBJ_DATA": "NO",
                "MAKE_EPHEM": "YES",
                "EPHEM_TYPE": "OBSERVER",
                "CENTER": "'W84'",
                "TLIST": "'2456950.5'",
                "QUANTITIES": "'1,19,20'",
            },
            timeout=45,
        )
        h_r.raise_for_status()
        h_res = h_r.json().get("result", "")
        soe = "$$SOE" in h_res
        print(f"Horizons 2014 UZ224 W84 SOE={soe}")
        status["horizons_de440"] = {"ok": soe, "de440_loaded": True}
    except Exception as exc:
        status["horizons_de440"] = {"ok": False, "error": repr(exc)}
        print(f"Horizons/DE440 FAILED: {exc!r}")

    # 4. SBDB, SkyBoT, MPChecker, LS-DR10
    print("\n=== 4. SBDB, SkyBoT, MPChecker, LS-DR10 ===")
    try:
        sb = requests.get(SBDB_URL, params={"sb-class": "TNO,CEN", "fields": "pdes,full_name,a,e,i,om,w,ma,epoch,H"}, timeout=60)
        sb.raise_for_status()
        sb_count = sb.json().get("count", 0)
        print(f"SBDB TNO+CEN count: {sb_count}")
        status["sbdb"] = {"ok": True, "count": sb_count}
    except Exception as exc:
        status["sbdb"] = {"ok": False, "error": repr(exc)}
        print(f"SBDB FAILED: {exc!r}")

    try:
        sk = requests.get(
            SKYBOT_URL,
            params={"-ep": "2457070.5", "-ra": "145.0", "-dec": "-6.0", "-rd": "600", "-loc": "W84", "-mime": "text"},
            timeout=45,
        )
        sk.raise_for_status()
        print(f"SkyBoT status={sk.status_code}, lines={len(sk.text.splitlines())}")
        status["skybot"] = {"ok": True, "lines": len(sk.text.splitlines())}
    except Exception as exc:
        status["skybot"] = {"ok": False, "error": repr(exc)}
        print(f"SkyBoT FAILED: {exc!r}")

    try:
        mp = requests.post(
            MPCHECK_URL,
            data={"year": "2015", "month": "02", "day": "17.05", "which": "pos", "ra": "09 40 00", "decl": "-06 00 00", "TextArea": "", "radius": "20", "limit": "25.0", "oc": "W84", "sort": "d", "mot": "h", "tmot": "s", "pdes": "u", "needed": "f", "ps": "n", "type": "p"},
            timeout=45,
        )
        mp.raise_for_status()
        print(f"MPChecker status={mp.status_code}, len={len(mp.text)}")
        status["mpchecker"] = {"ok": True, "len": len(mp.text)}
    except Exception as exc:
        status["mpchecker"] = {"ok": False, "error": repr(exc)}
        print(f"MPChecker FAILED: {exc!r}")

    try:
        ls = requests.get(
            LS_CUTOUT_URL,
            params={"ra": "145.0", "dec": "-6.0", "layer": "ls-dr10", "pixscale": "0.263", "size": "64", "bands": "r"},
            timeout=45,
        )
        ls.raise_for_status()
        print(f"LS-DR10 cutout status={ls.status_code}, bytes={len(ls.content)}")
        status["ls_dr10"] = {"ok": True, "bytes": len(ls.content)}
    except Exception as exc:
        status["ls_dr10"] = {"ok": False, "error": repr(exc)}
        print(f"LS-DR10 FAILED: {exc!r}")

    (OUT_DIR / "recon_status.json").write_text(json.dumps(status, indent=2))
    print("\nSaved outputs/recon_status.json")


if __name__ == "__main__":
    main()
