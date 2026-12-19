"""R2 within each site (log10 chl), averaged over the five models, from results/<target>/predictions.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
for tgt in sys.argv[1:] or ["chl_sat", "chl_model"]:
    p = pd.read_csv(ROOT / "results" / tgt / "predictions.csv")
    p["ly"], p["lp"] = np.log10(p.observed), np.log10(p.predicted)
    r = (p.groupby(["horizon", "approach", "site", "model"])
          .apply(lambda g: r2_score(g.ly, g.lp), include_groups=False)
          .groupby(["horizon", "approach", "site"]).mean().unstack("approach"))
    r.columns = ["R2_approach1_chl_only", "R2_approach2_env"]
    r["test_months"] = p[(p.model == "Extra Trees") & p.approach.str.startswith("1")].groupby(["horizon", "site"]).size()
    r.round(3).to_csv(ROOT / "results" / tgt / "r2_within_site.csv")
    print(tgt)
    print(r.round(2).to_string())
