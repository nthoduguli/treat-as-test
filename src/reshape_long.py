"""Reshape a Qualtrics CSV export (1-7 sliders) to one row per participant x case.

Usage: python src/reshape_long.py [export.csv] [out_long.csv]
  defaults: the newest CSV in data/raw/  ->  data/processed/long.csv

Export from Qualtrics as CSV (choice text or numeric values both work). Tick
'Export randomized viewing order' to also get each case's position.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else max((ROOT / "data" / "raw").glob("*.csv"),
                                                      key=lambda p: p.stat().st_mtime)
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "processed" / "long.csv"

df = pd.read_csv(raw, skiprows=[1, 2])          # Qualtrics adds 2 extra header rows
if "Finished" in df: df = df[df["Finished"].astype(str).isin(["1", "True", "TRUE"])]
if "DistributionChannel" in df: df = df[df["DistributionChannel"] != "preview"]  # survey previews/tests
df = df.reset_index(drop=True)
cases = pd.read_csv(ROOT / "data" / "cases.csv").rename(columns={"id": "case"})
do_col = next((c for c in df.columns if c.startswith("FL_") and c.endswith("_DO")
               and df[c].astype(str).str.contains("Case").any()), None)

def col(base):  # sliders export as <tag>_1
    return base + "_1" if base + "_1" in df.columns else base

rows = []
for i, r in df.iterrows():
    order = [int(m) for m in re.findall(r"Case\s*(\d)", str(r[do_col]))] if do_col else []
    for n in range(1, 9):
        choice = str(r[f"c{n}_treat"])
        rows.append({
            "participant_id": f"P{i + 1:02d}",  # anonymous id (Qualtrics ResponseId not kept)
            "case": n,
            "position": order.index(n) + 1 if n in order else None,
            "choice": choice,
            "treated": choice.startswith("Yes") or choice == "1",
            "diag_slider": pd.to_numeric(r[col(f"c{n}_diag")], errors="coerce"),  # 1 = autoimmune, 4 = unsure, 7 = infection
            "confidence": pd.to_numeric(r[col(f"c{n}_conf")], errors="coerce"),   # 1-7
        })
long = pd.DataFrame(rows).merge(cases, on="case")
long["outcome_seen"] = long.outcome_T.where(long.treated, long.outcome_N)
long["p_infection"] = (long.diag_slider - 1) / 6   # 0 = autoimmune, 0.5 = unsure, 1 = infection
out.parent.mkdir(parents=True, exist_ok=True)
long.to_csv(out, index=False)
print(f"{df.shape[0]} participants -> {len(long)} rows written to {out}")
print(long.head(8).to_string(index=False))
