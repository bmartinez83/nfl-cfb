"""One-off: inspect Novig NCAAF spread/total market shapes. Run via the novig-cfb-probe workflow."""
import json, sys, time
sys.path.insert(0, "src")
from novig_snapshot import get
now = int(time.time() * 1000)
items = get("/v3/public/catalog/events", f"league=NCAAF&status=OPEN_PREGAME&startsAfter={now}&startsBefore={now + 30 * 86400000}&limit=200").get("items", [])
print("events", len(items))
shown = 0
for e in sorted(items, key=lambda x: x["startsTs"]):
    m = get("/v3/public/catalog/markets", f"event={e['eventId']}&limit=2000").get("items", [])
    types = {}
    for x in m:
        types[x.get("marketType")] = types.get(x.get("marketType"), 0) + 1
    print(e["description"], "|", time.strftime("%m-%d %H:%M", time.gmtime(e["startsTs"] / 1000)), "|", types)
    if shown < 2 and types.get("SPREAD") and types.get("TOTAL"):
        shown += 1
        for t in ("MONEY", "SPREAD", "TOTAL"):
            for x in [y for y in m if y.get("marketType") == t][:2]:
                print("   ", t, json.dumps({k: x[k] for k in ("description", "strike", "status") if k in x}),
                      json.dumps([{k: o.get(k) for k in ("name", "side")} | {"bid": (o.get("bid") or {}).get("price")} for o in x["outcomes"]]))
