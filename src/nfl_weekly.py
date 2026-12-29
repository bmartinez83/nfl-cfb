"""NFL weekly scorer + logger + grader (mirrors cfb_weekly.py).

  python src/nfl_weekly.py                 # score the next --days days, append to the log
  python src/nfl_weekly.py --refresh       # re-download nflverse data first (needs internet)
  python src/nfl_weekly.py --grade         # grade logged leans against final scores (use --refresh first)

What it does
  * Fits the existing NFL model (train.fit_bundle) on every played game, prices upcoming games,
    and compares to the CURRENT market line in the nflverse schedules file.
  * Every run appends a snapshot row per game ONLY when the market line/total/moneyline changed
    since the last snapshot, so the log doubles as your own line-history (open -> latest).
  * --grade scores each lean at its FIRST logged line (what you could have bet) and reports CLV
    versus the LAST logged line (a proxy for the close; only meaningful if you ran a snapshot
    shortly before kickoff).

Honest status: testing found NO edge from this model against the closing line. These are leans to
LOG and GRADE, not bets. Hundreds of graded games are needed before any record means anything.

Spread convention (nflverse): spread_line is POSITIVE when the HOME team is favored (home margin
the market expects). Home covers when actual margin > spread_line.
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/New_York")

LOG_COLS = ["run_ts_utc", "season", "week", "game_id", "gameday", "gametime", "away", "home",
            "spread_line", "total_line", "home_ml", "away_ml",
            "model_margin", "model_total", "model_prob_home",
            "gap_spread", "gap_total", "spread_lean", "total_lean", "inj_hold", "inj_note", "wx_note", "rest_note", "qb_adj", "qb_hold", "qb_note", "sit_adj", "sit_note"]
LINE_COLS = ["spread_line", "total_line", "home_ml", "away_ml", "inj_note", "qb_note"]


def _now(args_now: str | None) -> datetime:
    if args_now:
        d = datetime.fromisoformat(args_now)
        return d.replace(tzinfo=ET) if d.tzinfo is None else d
    return datetime.now(timezone.utc)


def _load_log(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
        for c in LOG_COLS:                      # older logs predate newer columns (e.g. inj_note)
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=LOG_COLS)


def _same(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):      # text columns (injury note): blank == missing
        return (a if isinstance(a, str) else "") == (b if isinstance(b, str) else "")
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) < 1e-9


def run_refresh() -> None:
    import ingest
    rc = ingest.main()
    if rc != 0:
        raise SystemExit("data refresh failed (schedules file is required)")


def run_score(args) -> None:
    from features import build_features
    from train import fit_bundle, predict_frame

    now = _now(getattr(args, "now", None))
    today = now.astimezone(ET).date()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = build_features()
    if "gametime" not in df.columns:
        gt = pd.read_csv(Path(args.data) / "games.csv", usecols=["game_id", "gametime"])
        df = df.merge(gt, on="game_id", how="left")
    if "roof" not in df.columns:
        rl = pd.read_csv(Path(args.data) / "games.csv", usecols=["game_id", "roof", "location"])
        df = df.merge(rl, on="game_id", how="left")
    if "home_rest" not in df.columns or "away_rest" not in df.columns:
        rs = pd.read_csv(Path(args.data) / "games.csv", usecols=["game_id", "home_rest", "away_rest"])
        df = df.merge(rs, on="game_id", how="left")
    played = df[df["home_score"].notna()]
    upcoming = df[df["home_score"].isna()].copy()
    upcoming["gd"] = pd.to_datetime(upcoming["gameday"]).dt.date

    stale = upcoming[upcoming["gd"] < today - timedelta(days=1)]
    if len(stale):
        print(f"WARNING: STALE DATA - {len(stale)} game(s) dated before {today} have no final score yet "
              f"(e.g. {stale.iloc[0].away_team} @ {stale.iloc[0].home_team}). Run with --refresh.")
    upcoming = upcoming[(upcoming["gd"] >= today) & (upcoming["gd"] <= today + timedelta(days=args.days))]
    upcoming = upcoming[upcoming["spread_line"].notna() & upcoming["total_line"].notna()]
    if upcoming.empty:
        print(f"No upcoming games with lines in the next {args.days} days (today {today}).")
        return

    bundle = fit_bundle(played)
    pred = predict_frame(bundle, upcoming)
    print(f"data as of: last played game {played['gameday'].max()} | today (ET) {today}")
    print(f"model trained on {bundle['n_train']} games through {bundle['trained_through']}")

    pred = _apply_qb(pred, played, bundle["margin_sd"])
    pred = _apply_situational(pred, bundle["margin_sd"])
    pred["gap_spread"] = pred["model_margin"] - pred["spread_line"]
    pred["gap_total"] = pred["model_total"] - pred["total_line"]
    pred["spread_lean"] = np.where(pred["gap_spread"] > 0, "home", "away")
    pred["total_lean"] = np.where(pred["gap_total"] > 0, "over", "under")
    # UNCALIBRATED expected value if the model's win chance were right (-110 both sides). The model
    # overstates its confidence (its biggest disagreements won ~50% in testing), so this is what the
    # model BELIEVES, not a real expectation.
    from math import erf, sqrt

    def _ev(gap, sd):
        p_pos = gap.map(lambda x: 0.5 * (1 + erf(x / (sd * sqrt(2)))))
        p = np.where(gap > 0, p_pos, 1 - p_pos)
        return (100 * (p * (100 / 110) - (1 - p))).round(1)

    pred["ev_spread_pct"] = _ev(pred["gap_spread"], bundle["margin_sd"])
    pred["ev_total_pct"] = _ev(pred["gap_total"], bundle["total_sd"])
    # honest version: count only SHRINK of the model's gap (the backtest found ~3% of it is real)
    pred["ev_spread_adj_pct"] = _ev(pred["gap_spread"] * picks.SHRINK, bundle["margin_sd"])
    pred["ev_total_adj_pct"] = _ev(pred["gap_total"] * picks.SHRINK, bundle["total_sd"])
    import injuries
    pred = injuries.flag_games(pred, int(pred["season"].iloc[0]))
    import weather
    pred = weather.flag_games(pred)
    import rest
    pred = rest.nfl_flag_games(pred)
    pred = pred.sort_values(["gameday", "gametime", "game_id"])
    # LOCK WINDOW: inside LOCK_HOURS of kickoff a game is shown but NOT logged and gets no lean. Early-week leans are the
    # record; a lean that first appears hours before the close is line-chasing, not a read (e.g. a late +9.5 that was
    # never a lean all week). --lock-hours 0 turns this off.
    lock_h = float(getattr(args, "lock_hours", 12))
    ko = pd.to_datetime(pred["gameday"].astype(str) + " " + pred["gametime"].fillna("13:00").astype(str),
                        errors="coerce").dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT")
    pred["late"] = ((ko - pd.Timestamp(now)).dt.total_seconds() / 3600 < lock_h).fillna(False).to_numpy() if lock_h > 0 else False

    rows = pd.DataFrame({
        "run_ts_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "season": pred["season"].astype(int), "week": pred["week"].astype(int),
        "game_id": pred["game_id"], "gameday": pred["gameday"], "gametime": pred.get("gametime"),
        "away": pred["away_team"], "home": pred["home_team"],
        "spread_line": pred["spread_line"], "total_line": pred["total_line"],
        "home_ml": pred.get("home_moneyline"), "away_ml": pred.get("away_moneyline"),
        "model_margin": pred["model_margin"].round(2), "model_total": pred["model_total"].round(2),
        "model_prob_home": pred["model_prob_home"].round(4),
        "gap_spread": pred["gap_spread"].round(2), "gap_total": pred["gap_total"].round(2),
        "spread_lean": pred["spread_lean"], "total_lean": pred["total_lean"],
        "inj_hold": pred["inj_hold"], "inj_note": pred["inj_note"], "wx_note": pred["wx_note"],
        "rest_note": pred["rest_note"],
        "qb_adj": pred["qb_adj"], "qb_hold": pred["qb_hold"], "qb_note": pred["qb_note"],
        "sit_adj": pred["sit_adj"].round(2), "sit_note": pred["sit_note"],
    })[LOG_COLS]

    rows = rows[~pred["late"].to_numpy(dtype=bool)]
    log_path = out / "nfl_log.csv"
    old = _load_log(log_path)
    last = old.groupby("game_id").tail(1).set_index("game_id") if len(old) else pd.DataFrame()
    keep = []
    for r in rows.itertuples(index=False):
        if r.game_id in last.index:
            p = last.loc[r.game_id]
            if all(_same(getattr(r, c), p[c]) for c in LINE_COLS):
                continue
        keep.append(r._asdict())
    if keep:
        new = pd.DataFrame(keep)[LOG_COLS]
        pd.concat([old, new], ignore_index=True).to_csv(log_path, index=False)
    print(f"log: {len(keep)} new snapshot rows (lines changed or first seen) -> {log_path} "
          f"(total rows {len(old) + len(keep)})")

    view = pred.assign(
        kickoff=pred["gameday"].astype(str) + " " + pred["gametime"].fillna("").astype(str),
        game=pred["away_team"] + " @ " + pred["home_team"])
    view.loc[view["qb_hold"].astype(bool), ["ev_spread_pct", "ev_total_pct", "ev_spread_adj_pct", "ev_total_adj_pct"]] = np.nan   # model EV is meaningless here
    NOQB = "NO LEAN - QB CHANGE"
    LATE = "LATE - not logged"
    view["spread_pick"] = [LATE if r.late else NOQB if r.qb_hold else
                           picks.spread_pick(r.home_team, r.away_team, r.spread_lean, -r.spread_line, r.gap_spread)
                           if abs(r.gap_spread) >= 0.5 else "" for r in view.itertuples()]
    view["total_pick"] = [LATE if r.late else NOQB if r.qb_hold else picks.total_pick(r.total_lean, r.total_line, r.model_total)
                          if abs(r.gap_total) >= 0.5 else "" for r in view.itertuples()]
    cols = ["kickoff", "game", "spread_pick", "total_pick", "spread_line", "model_margin", "gap_spread", "spread_lean",
            "ev_spread_pct", "ev_spread_adj_pct", "total_line", "model_total", "gap_total", "total_lean", "ev_total_pct", "ev_total_adj_pct",
            "inj_hold", "inj_note", "qb_hold", "qb_note", "wx_note", "wx_flag", "rest_note"]
    rows_ = []
    for r in view.itertuples():
        fl = []
        if r.qb_hold: fl.append("QB change")
        elif r.inj_hold: fl.append("check QB/injuries")
        if getattr(r, "wx_flag", None) is True: fl.append("weather")
        if r.rest_note: fl.append(str(r.rest_note).replace("rest: ", ""))
        if "to throw" in str(r.sit_note): fl.append("pocket: " + str(r.sit_note).split(" | ", 1)[1])
        rows_.append({"kickoff": r.kickoff, "game": r.game, "line": f"{r.home_team} {-r.spread_line:+g}",
                      "held": LATE if r.late else "NO LEAN - QB CHANGE" if r.qb_hold else "",
                      "spread": "" if r.late else (picks.spread_short(r.home_team, r.away_team, r.spread_lean, -r.spread_line, r.gap_spread) + " " + picks.ev_text(r.ev_spread_adj_pct)).strip() if abs(r.gap_spread) >= 0.5 else "",
                      "total": "" if r.late else (picks.total_short(r.total_lean, r.total_line, r.model_total) + " " + picks.ev_text(r.ev_total_adj_pct)).strip() if abs(r.gap_total) >= 0.5 else "",
                      "flags": fl})
    print("\n" + picks.card(rows_))
    print("\nEV = dollars on a $25 bet at -110 if you count only 15% of the model's gap (the backtest found ~3% of it is real), so it\n"
          "sits near the vig. Market EV with real prices: python tools/ev_calc.py (uses the 4C percentages).")
    print("\nsp = bet that team against the point spread (not the moneyline); number in () = model edge in points. "
          "Over/Under (n) = posted total, (n) = model's own total. Full columns: outputs/nfl_weekly_predictions.csv.\n"
          "NO edge was found in testing: these are leans to LOG and grade, not bets.")
    view[cols].round(2).to_csv(out / "nfl_weekly_predictions.csv", index=False)
    print("\nspread_line is the HOME margin the market expects (positive = home favored). "
          "gap = model minus market.\nev_*_pct = UNCALIBRATED expected value per 100 risked at -110 IF the "
          "model's win chance were right.\nThe model overstates its confidence, so large positive numbers are "
          "NOT real.\nwx_note = forecast at kickoff (wind/temp/rain); wx_flag=True when wind 15+ mph, gusts 25+, rain 60%+ or 25F or colder.\n"
          "rest_note = short week (5 days or less), bye, or a 3+ day rest gap; blank when rest is normal. Context only: rest did not predict results in testing.\n"
          "Weather is shown for context only: it did not predict totals out of sample in testing.\n"
          "inj_hold=True: a QB is Out/Doubtful/Questionable or 3+ starters are out - the model's ratings "
          "may be stale, so check that lean by hand.\nNO edge was found in testing: these are leans to LOG and grade, not bets.")


def _wilson(w: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = w / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _tally(name: str, win: pd.Series, push: pd.Series) -> None:
    w, l, p = int(win.sum()), int((~win & ~push).sum()), int(push.sum())
    n = w + l
    if n == 0:
        print(f"{name}: no graded games yet")
        return
    lo, hi = _wilson(w, n)
    roi = (w * (100 / 110) - l) / n * 100
    print(f"{name}: {w}-{l}-{p}  win% {100 * w / n:.1f} (95% CI {100 * lo:.1f}-{100 * hi:.1f}, "
          f"breakeven 52.4)  ROI at -110 {roi:+.1f}%\n    [{picks.proof_text(w, l)}]")


def _novig_clv(fin: pd.DataFrame, out: Path) -> None:
    """CLV measured inside ONE source: Novig's hourly snapshots. Entry = the Novig snapshot nearest our first
    logged run; close = the last Novig snapshot before kickoff. Same-source, so no cross-book bias."""
    path = out / "novig_nfl_games.csv"
    if not path.exists():
        return
    ng = pd.read_csv(path, low_memory=False)
    ng["ts"] = pd.to_datetime(ng["ts_utc"], utc=True, errors="coerce")
    ng["ko"] = pd.to_datetime(ng["starts_ts"], unit="ms", utc=True, errors="coerce")
    ng = ng[ng["ts"] < ng["ko"]]                      # pre-kickoff snapshots only
    rows = []
    for _, r in fin.iterrows():
        h = ng[(ng["home"] == r["home"]) & (ng["away"] == r["away"])].sort_values("ts")
        if len(h) < 2:
            continue
        t0 = pd.to_datetime(r["run_ts_utc"], utc=True, errors="coerce")
        entry = h.iloc[(h["ts"] - t0).abs().argmin()]
        close = h.iloc[-1]
        if entry["ts"] >= close["ts"]:
            continue
        rows.append({
            "hrs": (close["ts"] - entry["ts"]).total_seconds() / 3600,
            "sp": (close["home_spread_line"] - entry["home_spread_line"]) * (1 if r["spread_lean"] == "home" else -1),
            "tt": (close["total_line"] - entry["total_line"]) * (1 if r["total_lean"] == "over" else -1)})
    d = pd.DataFrame(rows)
    print("\nCLV vs NOVIG close (same-source: our entry time -> last Novig snapshot before kickoff)")
    if d.empty:
        print("  not enough Novig snapshots yet for finished games")
        return
    for name, col in (("spread", "sp"), ("total", "tt")):
        x = d[col].dropna()
        if x.empty:
            continue
        print(f"  Novig CLV {name}: avg {x.mean():+.2f} pts over {len(x)} games | in your favor "
              f"{int((x > 0).sum())}, against {int((x < 0).sum())}, unchanged {int((x == 0).sum())}")
    print(f"  (avg window {d['hrs'].mean():.0f}h between entry and close; positive = the market moved toward our lean)")


def _max_profit(prices) -> float:
    """LeetCode 121 (best time to buy and sell): largest later-minus-earlier gain in one pass, tracking the lowest price so far."""
    lo, best = prices[0], 0.0
    for p in prices[1:]:
        best = max(best, p - lo)
        lo = min(lo, p)
    return best


def _best_entry(fin: pd.DataFrame, out: Path) -> None:
    """Hindsight check of entry timing, in line points on our lean side. For each graded game, using Novig's pre-kickoff
    snapshots (thin ladders with <5 price points dropped): best possible entry vs the close (LeetCode 121 on the lean-signed
    line), what our own first-logged entry captured, and the biggest swing available anywhere in the window."""
    path = out / "novig_nfl_games.csv"
    if not path.exists():
        return
    ng = pd.read_csv(path, low_memory=False)
    ng["ts"] = pd.to_datetime(ng["ts_utc"], utc=True, errors="coerce")
    ng["ko"] = pd.to_datetime(ng["starts_ts"], unit="ms", utc=True, errors="coerce")
    ng = ng[ng["ts"] < ng["ko"]]
    rows = []
    for _, r in fin.iterrows():
        h = ng[(ng["home"] == r["home"]) & (ng["away"] == r["away"])].sort_values("ts")
        t0 = pd.to_datetime(r["run_ts_utc"], utc=True, errors="coerce")
        for name, col, npts, sign in (
                ("spread", "home_spread_line", "n_spread_pts", 1 if r["spread_lean"] == "home" else -1),
                ("total", "total_line", "n_total_pts", 1 if r["total_lean"] == "over" else -1)):
            g = h[(h[npts] >= 5) & h[col].notna()]
            if len(g) < 3:
                continue
            v = (sign * g[col]).tolist()                  # higher = better for our side
            entry = g.iloc[(g["ts"] - t0).abs().argmin()]
            ours = v[-1] - sign * entry[col]
            # best entry for the close = close minus the lowest earlier value; mirror the series so LeetCode 121 finds it
            best_close = v[-1] - min(v[:-1])
            rows.append({"kind": name, "ours": ours, "best": max(best_close, 0.0), "swing": _max_profit(v)})
    d = pd.DataFrame(rows)
    print("\nBEST-TIMED ENTRY (hindsight; Novig snapshots, thin ladders dropped; points on our lean side)")
    if d.empty:
        print("  not enough Novig snapshots yet")
        return
    for name in ("spread", "total"):
        x = d[d["kind"] == name]
        if x.empty:
            continue
        print(f"  {name}: {len(x)} games | our entry vs close: median {x['ours'].median():+.2f}, mean {x['ours'].mean():+.2f} | "
              f"best possible entry: median {x['best'].median():.2f}, mean {x['best'].mean():.2f} | "
              f"biggest buy-low/sell-high swing: median {x['swing'].median():.2f}")
    print("  Hindsight only: the best entry is only known afterward, so this is a ceiling on timing, not a strategy.")


def _apply_situational(pred: pd.DataFrame, margin_sd: float) -> pd.DataFrame:
    """Nudge model_margin by the 4th-down / pass-rush matchup (see situational.py). Skips (no change) on any failure."""
    from math import erf, sqrt
    pred = pred.copy()
    pred["sit_adj"], pred["sit_note"] = 0.0, ""
    try:
        import situational
        season = int(pred["season"].iloc[0])
        tg = situational.team_games([season - 1, season], ROOT / "data" / "raw")
        try:
            ttt = situational.ttt_table([season - 1, season])
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: time-to-throw unavailable ({e.__class__.__name__}) - pocket-stress term skipped")
            ttt = None
        pred = situational.adjust(pred, tg, ttt)
        phi = lambda m: 0.5 * (1 + np.vectorize(erf)(m / (margin_sd * sqrt(2))))  # noqa: E731
        old = pred["model_margin"].astype(float)
        pred["model_margin"] = old + pred["sit_adj"]
        pred["model_prob_home"] = np.clip(pred["model_prob_home"] + phi(pred["model_margin"]) - phi(old), 0.01, 0.99)
        print(f"Situational adjustment applied to {int((pred['sit_adj'].abs() >= 0.05).sum())} game(s); "
              f"max |adj| {pred['sit_adj'].abs().max():.2f} pts")
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: situational adjustment skipped ({e.__class__.__name__}: {e})")
        pred["sit_adj"], pred["sit_note"] = 0.0, "situational data unavailable - no adjustment"
    return pred


def _apply_qb(pred: pd.DataFrame, played: pd.DataFrame, margin_sd: float) -> pd.DataFrame:
    """Adjust model_margin for the QB actually starting (see qb.py). Never breaks the scan: on any failure the
    model is left as it was and the note says so."""
    from math import erf, sqrt
    pred = pred.copy()
    pred["qb_adj"], pred["qb_hold"], pred["qb_note"] = 0.0, False, ""
    try:
        import injuries
        import qb
        season = int(pred["season"].iloc[0])
        stats = qb.fetch_qb_games(range(season - 2, season + 1), ROOT / "data" / "raw" / "qb_week.csv")
        if stats.empty:
            raise RuntimeError("no QB stats")
        inj, dc = injuries.load(season)
        pred = qb.adjust(pred, stats, dc, inj, season)
        phi = lambda m: 0.5 * (1 + np.vectorize(erf)(m / (margin_sd * sqrt(2))))  # noqa: E731
        old = pred["model_margin"].astype(float)
        pred["model_margin"] = old + pred["qb_adj"]
        pred["model_prob_home"] = np.clip(pred["model_prob_home"] + phi(pred["model_margin"]) - phi(old), 0.01, 0.99)
        n = int((pred["qb_adj"].abs() > 0).sum())
        print(f"QB adjustment applied to {n} game(s); {int(pred['qb_hold'].sum())} marked QB change (no lean)")
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: QB adjustment skipped ({e.__class__.__name__}: {e})")
        pred["qb_adj"], pred["qb_hold"], pred["qb_note"] = 0.0, False, "QB data unavailable - no QB adjustment"
    return pred


def run_grade(args) -> None:
    out = Path(args.out)
    log = _load_log(out / "nfl_log.csv")
    if log.empty:
        print("log is empty - nothing to grade")
        return
    games = pd.read_csv(Path(args.data) / "games.csv", low_memory=False)
    games = games[["game_id", "home_score", "away_score"]]
    log = log.sort_values(["game_id", "run_ts_utc"])
    first = log.groupby("game_id").head(1).set_index("game_id")
    lastr = log.groupby("game_id").tail(1).set_index("game_id")
    g = first.join(lastr[["spread_line", "total_line"]].rename(
        columns={"spread_line": "close_spread", "total_line": "close_total"}))
    g = g.reset_index().merge(games, on="game_id", how="left")
    fin = g[g["home_score"].notna()].copy()
    print(f"games logged: {len(g)} | finished and gradeable: {len(fin)} | pending: {len(g) - len(fin)}")
    if fin.empty:
        return
    fin["margin"] = fin["home_score"] - fin["away_score"]
    fin["pts"] = fin["home_score"] + fin["away_score"]

    cover = fin["margin"] - fin["spread_line"]
    push = cover == 0
    win = ((cover > 0) & (fin["spread_lean"] == "home")) | ((cover < 0) & (fin["spread_lean"] == "away"))
    diff = fin["pts"] - fin["total_line"]
    push_t = diff == 0
    win_t = ((diff > 0) & (fin["total_lean"] == "over")) | ((diff < 0) & (fin["total_lean"] == "under"))
    # games flagged "QB change" when logged are shown separately: the model is least reliable there
    hold = fin["qb_hold"].astype(str).str.lower().eq("true")
    print()
    _tally("SPREAD leans (ATS at first logged line)", win[~hold], push[~hold])
    _tally("TOTAL leans (at first logged line)", win_t[~hold], push_t[~hold])
    if hold.any():
        print(f"QB-change games (flagged NO LEAN, not counted above): {int(hold.sum())} games | "
              f"spread leans {int((win & hold).sum())}-{int((~win & ~push & hold).sum())} | "
              f"total leans {int((win_t & hold).sum())}-{int((~win_t & ~push_t & hold).sum())}")

    sp_move = fin["close_spread"] - fin["spread_line"]
    clv_s = np.where(fin["spread_lean"] == "home", sp_move, -sp_move)
    tt_move = fin["close_total"] - fin["total_line"]
    clv_t = np.where(fin["total_lean"] == "over", tt_move, -tt_move)
    for name, clv in (("spread", clv_s), ("total", clv_t)):
        moved = clv != 0
        print(f"CLV {name}: avg {np.mean(clv):+.2f} pts vs last logged line | "
              f"line moved in your favor {int((clv > 0).sum())}, against {int((clv < 0).sum())}, "
              f"unchanged {int((~moved).sum())}")
    print("\n(The CLV above uses our own LAST logged line as the close - a weak proxy.)")
    _novig_clv(fin, out)
    try:
        _best_entry(fin, out)
    except Exception as e:  # noqa: BLE001
        print(f"  best-entry check skipped ({e.__class__.__name__}: {e})")
    fin.drop(columns=["pts"]).to_csv(out / "nfl_graded.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--lock-hours", dest="lock_hours", type=float, default=12.0,
                    help="no leans are shown/logged for games kicking off within this many hours (0 = off)")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--now", default=None, help="ISO time (ET if naive) for testing")
    args = ap.parse_args()
    if args.refresh:
        run_refresh()
    (run_grade if args.grade else run_score)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
