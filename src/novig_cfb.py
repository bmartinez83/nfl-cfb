"""Snapshot Novig's college-football (NCAAF) prices into outputs/novig_cfb_games.csv - used as a FALLBACK line source
for games (bowls/playoff) that CollegeFootballData has no book lines for yet. No API key needed.

  python src/novig_cfb.py [--days 30]

One row per game per run: Novig-implied home win prob, home spread and total (where the 50/50 point of the strike
ladder sits). home_spread follows the CFBD convention used by cfb_weekly: NEGATIVE = home favored.
Novig's 'home' is whoever its listing calls home; for neutral-site bowls that can differ from CFBD, and the matcher
in cfb_weekly.novig_lines() flips signs when that happens. Novig is an exchange: its line is a benchmark, not a book price."""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from novig_snapshot import get, mid, crossing  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLS = ["ts_utc", "event_id", "event", "starts_ts", "away", "home", "ml_home_prob", "home_spread", "total_line",
        "n_spread_pts", "n_total_pts"]


MAX_WIDTH = 0.08      # ignore strikes whose bid+bid leaves more than 8c of gap: the "mid" of a thin market is noise
SD_MARGIN = 16.0      # CFB margin SD used only for the moneyline-vs-spread sanity check
MAX_ML_GAP = 4.0      # points; spread ladder disagreeing with the moneyline by more than this -> no line


def _width(by, a, b) -> float | None:
    x, y = (by[a].get("bid") or {}).get("price"), (by[b].get("bid") or {}).get("price")
    return None if x is None or y is None else 1.0 - float(x) - float(y)


def summarize(markets: list[dict]) -> dict:
    out = {"ml_home_prob": None, "home_spread": None, "total_line": None, "n_spread_pts": 0, "n_total_pts": 0}
    sp, tot = [], []
    for m in markets:
        outs = m.get("outcomes", [])
        if len(outs) != 2 or m.get("status") not in (None, "OPEN"):
            continue
        by = {o.get("side"): o for o in outs}
        t = m.get("marketType")
        if t == "MONEY" and "HOME" in by and "AWAY" in by:
            out["ml_home_prob"] = mid(by["HOME"], by["AWAY"])
        elif t == "SPREAD" and "HOME" in by and "AWAY" in by:
            mt = re.search(r"([+-]\d+(?:\.\d+)?)\s*$", by["HOME"]["name"].strip())
            p, w = mid(by["HOME"], by["AWAY"]), _width(by, "HOME", "AWAY")
            if mt and p is not None and w is not None and w <= MAX_WIDTH:
                sp.append((-float(mt.group(1)), p))      # x = margin home needs; p = P(home covers)
        elif t == "TOTAL" and "OVER" in by and "UNDER" in by:
            mt = re.search(r"(\d+(?:\.\d+)?)\s*$", by["OVER"]["name"].strip())
            p, w = mid(by["OVER"], by["UNDER"]), _width(by, "OVER", "UNDER")
            if mt and p is not None and w is not None and w <= MAX_WIDTH:
                tot.append((float(mt.group(1)), p))
    out["n_spread_pts"], out["n_total_pts"] = len(sp), len(tot)
    x = crossing(sp, True)
    out["home_spread"] = None if x is None else -x       # nflverse sign (+ = home favored) -> CFBD sign (- = home favored)
    out["total_line"] = crossing(tot, False)
    ml = out["ml_home_prob"]
    if ml is not None and out["home_spread"] is not None and 0.02 < ml < 0.98:
        from statistics import NormalDist
        ml_spread = -SD_MARGIN * NormalDist().inv_cdf(ml)       # CFBD sign: negative = home favored
        if abs(ml_spread - out["home_spread"]) > MAX_ML_GAP:
            out["note"] = f"spread ladder {out['home_spread']:+.1f} vs moneyline-implied {ml_spread:+.1f}: dropped"
            out["home_spread"] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ev = get("/v3/public/catalog/events",
             f"league=NCAAF&status=OPEN_PREGAME&startsAfter={now_ms}&startsBefore={now_ms + args.days * 86400000}&limit=500")
    rows = []
    for e in ev.get("items", []):
        if "@" not in e["description"]:
            continue
        away, home = [s.strip() for s in e["description"].split("@", 1)]
        m = get("/v3/public/catalog/markets", f"event={e['eventId']}&limit=2000").get("items", [])
        s = summarize(m)
        if s.pop("note", None):
            print(f"  [dropped] {e['description']}: inconsistent spread vs moneyline")
        rows.append({"ts_utc": ts, "event_id": e["eventId"], "event": e["description"], "starts_ts": e["startsTs"],
                     "away": away, "home": home, **s})
    path = out / "novig_cfb_games.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    with_line = sum(1 for r in rows if r["home_spread"] is not None and r["total_line"] is not None)
    print(f"{len(rows)} Novig NCAAF games ({with_line} with spread+total) -> {path}")
    for r in sorted(rows, key=lambda r: r["starts_ts"]):
        f = lambda v: " n/a" if v is None else f"{v:.1f}"  # noqa: E731
        print(f"  {r['away']} @ {r['home']}: home spread {f(r['home_spread'])} | total {f(r['total_line'])} | "
              f"ML home {('n/a' if r['ml_home_prob'] is None else format(r['ml_home_prob'], '.0%'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
