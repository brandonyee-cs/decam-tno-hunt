# Extragalactic Discovery Pipeline

This repository implements an extragalactic discovery pipeline.

## Architecture

1.  **ITF Pivot:** Downloads the Minor Planet Center (MPC) Isolated Tracklet File (ITF). Replaces previous NOIRLab TAP queries.
2.  **Orbit Determination:** Uses a 9-body DE440 ephemeris model for precision orbit linking.
3.  **Calibration:** Performs injection recovery of known objects to validate pipeline detection efficiency.
4.  **Search Scripts:**
    -   `03_hunt_itf.py`: Main ITF search.
    -   `04_hunt_multinight_seeds.py`: Multi-night linkage.
    -   `05_hunt_mba_seeds.py`: Main Belt Asteroid (MBA) seeds.
    -   `06_hunt_mba_sameopp.py`: MBA same-opposition extensions.
5.  **Vetting:** Multi-layer validation against SkyBoT, MPChecker, and WAMO to reject known objects and artifacts.

## Reproduction

Run the scripts in numerical order:

```bash
python scripts/01_recon.py
python scripts/01b_fetch_mpc.py
python scripts/02_calibrate_itf.py
python scripts/03_hunt_itf.py
python scripts/04_hunt_multinight_seeds.py
python scripts/05_hunt_mba_seeds.py
python scripts/06_hunt_mba_sameopp.py
```
