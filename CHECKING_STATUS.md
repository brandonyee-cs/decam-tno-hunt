# Checking Submission Status

Seven candidates are pending acceptance by the Minor Planet Center: `CAND_002`, `MN_001`, `MBA_001`, `MBA_002`, `MBA_003`, `MBA_004`, and `MBA_005`.

## WAMO API

Query the "Where Are My Observations?" (WAMO) API to check processing status.

```python
import requests

candidates = ["CAND_002", "MN_001", "MBA_001", "MBA_002", "MBA_003", "MBA_004", "MBA_005"]

for cand in candidates:
    url = f"https://data.minorplanetcenter.net/api/wamo"
    response = requests.post(url, data={"obs_id": cand})
    print(f"{cand}: {response.status_code}")
    print(response.json())
```

## Pipeline Status Pages

Check the general NEOCP delay page to see current MPC processing lags:
`https://minorplanetcenter.net/iau/delays/neocp_delay.html`

## Final Verification

Once accepted and published in an MPEC, verify the orbital elements in the JPL Small-Body Database:
`https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html`
