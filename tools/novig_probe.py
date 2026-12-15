"""One-off: find how Novig lists college football (league name, event/market shapes). Run via the novig-cfb-probe workflow."""
import json, sys, time
sys.path.insert(0, "src")
from novig_snapshot import get
now = int(time.time() * 1000)
for path in ("/v3/public/catalog/leagues", "/v3/public/catalog/sports"):
    try:
        print(path, json.dumps(get(path))[:1500])
    except Exception as e:
        print(path, "ERR", e)
for lg in ("NCAAF", "CFB", "NCAAFB", "COLLEGE_FOOTBALL", "NCAA_FOOTBALL", "CFP"):
    try:
        ev = get("/v3/public/catalog/events", f"league={lg}&status=OPEN_PREGAME&startsAfter={now}&startsBefore={now + 20 * 86400000}&limit=100")
        items = ev.get("items", [])
        print(f"league={lg}: {len(items)} events")
        for e in items[:6]:
            print("  ", e.get("eventId"), "|", e.get("description"), "|", e.get("startsTs"))
        if items:
            e = items[0]
            m = get("/v3/public/catalog/markets", f"event={e['eventId']}&limit=2000").get("items", [])
            print("  markets:", len(m), "types", sorted({x.get("marketType") for x in m}))
            for x in m[:3]:
                print("   ", json.dumps(x)[:700])
            print("  raw event keys:", json.dumps(e)[:600])
    except Exception as e:
        print(f"league={lg}: ERR {e}")
