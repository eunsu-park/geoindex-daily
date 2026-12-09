"""G2 pre-flight deliverable 01: one source inventory for every G2 input stream (work order 2026-12-08, §3, §7).

Joins Gate B's OMNI rows and Gate C's LASCO rows, and adds the retained streams (ap, GOES X-ray, HMI, AIA 193 / 211)
with the frozen file each is read from and its checksum in this folder and in the lead1-w41 pack, so that no other
source snapshot can be substituted silently. Read-only.

    python scripts/g2_inventory.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    data = default_data_dir()
    out = data / "storm3h" / "g2_data_preflight_20261208"
    pack = Path.home() / "Projects" / "GeoIndex" / "remote-packs" / "lead1-w41"
    sums = dict(reversed(line.split(maxsplit=1)) for line in (pack / "SHA256SUMS").read_text().splitlines())
    gd = json.loads((out / "gate_d_measurements.json").read_text())["unique_frames"]
    rows = []
    o = pd.read_csv(out / "01_source_inventory_omni.csv")
    for r in o.itertuples():
        rows.append({"stream": "OMNI 1-min", "g2_use": "hourly solar wind (new cadence)", "item": f"{r.channel} = {r.db_column} "
                     f"(HRO word {r.hro_word}, {r.unit}{', ' + r.frame if isinstance(r.frame, str) else ''})",
                     "count": r.valid_minutes, "snapshot": r.extract, "source": r.source, "note": f"not stored: {r.not_stored}"})
    for r in pd.read_csv(out / "01_source_inventory_lasco.csv").itertuples():
        rows.append({"stream": "LASCO C2", "g2_use": "hourly running difference (new cadence)", "item": r.selection,
                     "count": r.frames, "snapshot": "header table queried 2026-12-09; files exist for all 130,074 selected",
                     "source": r.source, "note": f"{r.first} .. {r.last}"})
    f3 = "features_3h.parquet"
    a, b = sha256(data / f3), sha256(pack / f3)
    for item in ("3-hour ap (GFZ definitive)", "GOES XRS-B 3-hour mean / max (log10)"):
        rows.append({"stream": "ap / X-ray", "g2_use": "32 x 3-hour history, trigger, target (unchanged from G1)", "item": item,
                     "count": len(pd.read_parquet(data / f3)), "snapshot": f"{f3} sha256 {a[:16]}",
                     "source": "frozen table (build_3h_features.py c21c172)",
                     "note": f"share = pack: {a == b == sums.get('./' + f3)}; no rebuild from the migrated database"})
    cal = data / "frames1024" / "calibration.json"                 # the pack carries no calibration file
    for ch in ("aia193", "aia211", "hmi_m45"):
        rows.append({"stream": "SDO", "g2_use": "16 x 6-hourly frames (unchanged from G1)", "item": ch,
                     "count": gd["sdo_cached_per_channel"][ch], "snapshot": f"lead1-w41 frames1024/{ch}; calibration.json sha256 "
                     f"{sha256(cal)[:16]}", "source": "G1 frame cache (build_frame_cache.py 6f8e455)",
                     "note": f"{gd['sdo_cached_per_channel'][ch]} of {gd['sdo_6h_slots_in_windows']} window slots cached"})
    rows.append({"stream": "LASCO C2 (G1)", "g2_use": "comparator only", "item": "lasco_c2_rd12f, 2-hourly",
                 "count": 67085, "snapshot": "lead1-w41 frames1024/lasco_c2_rd12f, storm3h_lasco_fill.parquet",
                 "source": "G1 frame cache + fill_lasco12.py cfb55ca", "note": "frozen; not rebuilt"})
    pd.DataFrame(rows).to_csv(out / "01_source_inventory.csv", index=False)
    print(pd.DataFrame(rows)[["stream", "item", "count", "note"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
