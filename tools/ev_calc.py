"""EV from a 4C Odds screen (true probability = no-vig market), the way we do it in chat.

  python tools/ev_calc.py --mine 51.2 --other 51.5 --price -110 [--stake 25] [--push 0.08]

--mine / --other : the two best-price percentages 4C shows for the SAME line (your side, then the other side)
--price          : American odds at the book where you actually bet (e.g. -110, +120)
Prints the true probability, your price's break-even, and EV in dollars and percent."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import picks

ap = argparse.ArgumentParser()
ap.add_argument("--mine", type=float, required=True)
ap.add_argument("--other", type=float, required=True)
ap.add_argument("--price", type=float, required=True)
ap.add_argument("--stake", type=float, default=picks.STAKE)
ap.add_argument("--push", type=float, default=0.0, help="push chance as a fraction, e.g. 0.08 on a whole-number NFL spread")
a = ap.parse_args()
p, be, ev = picks.market_ev(a.mine, a.other, a.price, a.stake, a.push)
print(f"true win chance {p:.1%}  |  break-even at {a.price:+.0f}: {be:.1%}  |  EV on ${a.stake:g}: {'+' if ev >= 0 else '-'}${abs(ev):.2f} ({ev / a.stake:+.1%})")
