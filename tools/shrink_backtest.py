"""Walk-forward backtest: how much of the model's disagreement with the market is real?
Fits the NFL model (train.fit_bundle) before each week, predicts that week, and compares to the closing line.
Base model only (no QB / situational adjustments). Usage: python tools/shrink_backtest.py [first_test_season]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import build_features
from train import fit_bundle, predict_frame

FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 2022
df = build_features().sort_values(["season", "week"]).reset_index(drop=True)
df = df[df.spread_line.notna() & df.total_line.notna()]
rows = []
for (s, w), wk in df[df.season >= FIRST].groupby(["season", "week"]):
    wk = wk[wk.home_score.notna()]
    if wk.empty:
        continue
    train = df[(df.season < s) | ((df.season == s) & (df.week < w))]
    train = train[train.home_score.notna()]
    p = predict_frame(fit_bundle(train), wk)
    rows.append(p)
P = pd.concat(rows)
P["gap_m"] = P.model_margin - P.spread_line          # + = model likes home more than the market
P["res_m"] = P.margin - P.spread_line
P["gap_t"] = P.model_total - P.total_line            # + = model above the market total
P["res_t"] = P.total_pts - P.total_line
P.to_csv(Path(__file__).resolve().parent.parent / "outputs" / "shrink_backtest_rows.csv", index=False)

def slope(x, y):
    b = (x * y).sum() / (x * x).sum(); r = y - b * x
    return b, np.sqrt((r ** 2).sum() / (len(x) - 1) / (x * x).sum())
def roi(win, loss): return (win * 0.9091 - loss) / max(win + loss, 1)
print(f"games {len(P)}  seasons {sorted(P.season.unique())}")
print(f"MAE margin: model {(P.margin-P.model_margin).abs().mean():.2f}  market {(P.margin-P.spread_line).abs().mean():.2f}")
print(f"MAE total : model {(P.total_pts-P.model_total).abs().mean():.2f}  market {(P.total_pts-P.total_line).abs().mean():.2f}")
for nm, g, r in (("SPREAD", "gap_m", "res_m"), ("TOTAL", "gap_t", "res_t")):
    b, se = slope(P[g], P[r]); print(f"\n{nm}: actual-minus-line = {b:.2f} x model gap (se {se:.2f})")
    for s, d in P.groupby("season"):
        b2, se2 = slope(d[g], d[r]); print(f"   {s}: slope {b2:.2f} (se {se2:.2f}, n={len(d)})")
    print(f"   {nm} betting the model side by edge size (all seasons):")
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99)):
        d = P[(P[g].abs() >= lo) & (P[g].abs() < hi)]
        side = np.sign(d[g]); res = side * d[r]
        w, l, pu = (res > 0).sum(), (res < 0).sum(), (res == 0).sum()
        print(f"     edge {lo}-{hi}: n={len(d)}  {w}-{l}-{pu}  {w/max(w+l,1):.1%}  ROI {roi(w,l):+.1%}")
