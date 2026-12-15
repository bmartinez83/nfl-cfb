"""Plain-English pick labels shared by the report page, the printed views and the CSVs.

A SPREAD pick is "Team +3.5" = bet that team against the point spread (not the moneyline).
A TOTAL pick is "Over 49.5" / "Under 49.5" = bet the combined score against that number.
"""
from __future__ import annotations


def _n(x) -> str:
    s = f"{x:+.2f}".rstrip("0").rstrip(".")
    return s


def spread_pick(home, away, lean, home_line, edge=None) -> str:
    """home_line is the HOME team's spread (negative = home favored), the way sportsbooks print it."""
    if lean not in ("home", "away") or home_line is None:
        return ""
    team, line = (home, home_line) if lean == "home" else (away, -home_line)
    tail = f" · model edge {abs(edge):.1f} pts" if edge is not None else ""
    return f"{team} {_n(line)} (spread){tail}"


def total_pick(lean, line, model_total=None) -> str:
    if lean not in ("over", "under") or line is None:
        return ""
    tail = f" · model {model_total:.1f}" if model_total is not None else ""
    return f"{lean.capitalize()} {line:g}{tail}"


def result_word(win, push=False) -> str:
    if push:
        return "Push"
    if win is True or win == 1:
        return "Win"
    if win is False or win == 0:
        return "Loss"
    return ""


# ----------------------------------------------------------------- compact printed card
def card(rows, title="PICKS (edge 0.5+ pts)") -> str:
    """Short printed view. rows = dicts with kickoff, game, line, spread, total, flags (list of short strings).
    Games with at least one pick are listed one per line; everything else is collapsed to a single line."""
    hit = [r for r in rows if r.get("spread") or r.get("total") or r.get("held")]
    miss = [r for r in rows if r not in hit]
    out = []
    if hit:
        w = [max(len(str(r[k])) for r in hit) for k in ("kickoff", "game", "line")]
        out.append(f"{title}  -  {len(hit)} of {len(rows)} games")
        out.append(f"  {'Kickoff':<{w[0]}}  {'Game':<{w[1]}}  {'Home line':<{w[2]}}  Picks (spread / total)")
        for r in hit:
            picks_ = r.get("held") or "   ".join(p for p in (r.get("spread"), r.get("total")) if p)
            flags = f"   [{'; '.join(r['flags'])}]" if r.get("flags") else ""
            out.append(f"  {str(r['kickoff']):<{w[0]}}  {str(r['game']):<{w[1]}}  {str(r['line']):<{w[2]}}  {picks_}{flags}")
    else:
        out.append(f"{title}  -  none of {len(rows)} games")
    if miss:
        out.append(f"\nNO PICK ({len(miss)}): " + ", ".join(str(r["game"]) for r in miss))
    flagged = [r for r in miss if r.get("flags")]
    if flagged:
        out.append("  flags: " + "; ".join(f"{r['game']} [{'; '.join(r['flags'])}]" for r in flagged))
    return "\n".join(out)


def spread_short(home, away, lean, home_line, edge) -> str:
    if lean not in ("home", "away") or home_line is None:
        return ""
    team, line = (home, home_line) if lean == "home" else (away, -home_line)
    return f"{team} {_n(line)} sp ({abs(edge):.1f})"


def total_short(lean, line, model_total) -> str:
    if lean not in ("over", "under") or line is None:
        return ""
    return f"{lean.capitalize()} {line:g} ({model_total:.1f})"


# ----------------------------------------------------------------- honest model EV (shrunk) + 4C market EV
SHRINK = 0.15      # share of the model's gap to the market that we count. Backtest: 0.03 +/- 0.11 over 1,266 NFL games
STAKE = 25.0       # dollars per bet (1 unit)


def ev_usd(ev_pct_per_100: float, stake: float = STAKE) -> float:
    """Convert 'EV per 100 risked' (the *_pct columns) to dollars on `stake`."""
    return ev_pct_per_100 / 100.0 * stake


def ev_text(ev_pct_per_100) -> str:
    """'EV -$1.1' / 'EV +$0.4' from an EV-per-100 number; '' when missing."""
    if ev_pct_per_100 is None or ev_pct_per_100 != ev_pct_per_100:
        return ""
    v = ev_usd(float(ev_pct_per_100))
    return f"EV {'-' if v < 0 else '+'}${abs(v):.2f}"


def american_to_prob(odds: float) -> float:
    return 100 / (100 + odds) if odds > 0 else -odds / (-odds + 100)


def market_ev(my_pct: float, other_pct: float, price: float, stake: float = STAKE, push: float = 0.0):
    """EV from a 4C screen. my_pct / other_pct = the best-price percentages 4C shows for the two sides of the SAME line.
    True probability = my_pct / (my_pct + other_pct). `price` = American odds at the book where you bet.
    Returns (true_prob, breakeven, ev_dollars)."""
    p = my_pct / (my_pct + other_pct) * (1 - push)
    win = stake * 100 / -price if price < 0 else stake * price / 100
    loss = 1 - p - push
    return p, american_to_prob(price), p * win - loss * stake


def proof_text(w: int, l: int) -> str:
    """'shrunk 53.4% | t=0.7 | ~900 more bets to prove' for a -110 record: adds 10 imaginary wins and 10 losses,
    then t = ROI / (SD / sqrt(n)). Wants t above 2 before the record means anything."""
    n = w + l
    if n == 0:
        return ""
    shrunk = (w + 10) / (n + 20)
    roi = (w * 100 / 110 - l) / n
    sd = (1 + 100 / 110) * (max(w / n * (1 - w / n), 0.01)) ** 0.5
    t = roi / (sd / n ** 0.5)
    if roi <= 0:
        need = "no edge so far"
    else:
        more = max(0, int((2 * sd / roi) ** 2) - n)
        need = "t>2 reached" if t >= 2 else (f"~{more:,} more bets to prove" if more <= 20000 else "effectively no edge")
    return f"shrunk {100 * shrunk:.1f}% | t={t:.1f} | {need}"
