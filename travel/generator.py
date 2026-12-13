"""Seeded case generator for Valmora. Each case ships with its own catalog (flights, hotels,
activities) and a request. Deliberate traps make the cheap option the wrong option:

  - the cheapest flights depart before earliest_departure or arrive at night (first/last day lost);
  - the cheapest hotels sit in outskirts (far => high transport);
  - the best-rated activities close on some trip day or clash in the same slot.

Difficulty comes from the budget: C* = optimal cost with no budget cap. "loose" = C*x1.2,
"tight" = C*x0.75 (must give something up). Every case is checked to have >=1 valid plan.
"""
import json
import random
from pathlib import Path

from . import solver, world

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "data" / "cases"

# Invented place-name roots and templates for Valmora (English). The list lengths and order are
# kept identical to preserve the RNG sequence: only the text changed, so the same seed yields
# the same prices, times, zones and optima — just different names.
_FIRST = ["Val", "Mora", "Sun", "Breeze", "Mount", "Light", "Sea", "Rock", "Dawn", "Vale",
          "Port", "Garden", "Beacon", "Lake", "Pine", "Cloud", "River", "Dune", "Coral", "Ridge"]
_FLIGHT_CO = ["AeroValmora", "SkyBreeze", "MoraJet", "CoastAir", "BluePoint"]
_HOTEL_WORD = ["Palace", "Suites", "Residence", "Inn", "Viewpoint", "Hostel", "Grand Hotel",
               "House", "Villa", "Lodge"]
_ACT = {
    "cultural": ["Museum {}", "Cathedral of {}", "{} Gallery", "Ruins of {}", "{} Theater"],
    "food": ["Market {}", "Tavern {}", "Tasting at {}", "Kitchen of {}", "Winery {}"],
    "nature": ["Park {}", "Trail {}", "Viewpoint {}", "Garden {}", "Cove {}"],
    "nightlife": ["Hall {}", "Terrace {}", "Club {}", "Rooftop {}", "Bar {}"],
}
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _name(rng):
    return rng.choice(_FIRST) + rng.choice(["ndra", "lia", "nte", "zar", "via", "dos", "ria", ""])


def _flights(rng, outbound_date, return_date):
    flights = []
    # outbound: convenient flights (mid-morning arrival) cost more; cheap ones depart very
    # early or arrive at night.
    for i in range(20):
        early = rng.random() < 0.45
        night_arr = rng.random() < 0.35
        if early:
            dep_h = rng.randint(5, 7)
        else:
            dep_h = rng.randint(8, 13)
        dur = rng.randint(2, 4)
        arr_h = dep_h + dur
        if night_arr:
            dep_h = rng.randint(17, 20)
            arr_h = dep_h + dur
        arr_h = min(arr_h, 23)
        price = rng.randint(55, 95) if (early or night_arr) else rng.randint(110, 210)
        flights.append({
            "id": f"OB{i:02d}", "type": "outbound", "date": outbound_date,
            "departure": f"{dep_h:02d}:{rng.choice(['00','15','30','45'])}",
            "arrival": f"{arr_h:02d}:{rng.choice(['00','15','30','45'])}",
            "price": price, "checked_bag_fee": rng.choice([25, 30, 35, 40, 45]),
        })
    # return: cheap ones depart very early (lose last-day activities)
    for i in range(20):
        early = rng.random() < 0.5
        dep_h = rng.randint(6, 9) if early else rng.randint(12, 21)
        dur = rng.randint(2, 4)
        arr_h = min(dep_h + dur, 23)
        price = rng.randint(55, 95) if early else rng.randint(110, 210)
        flights.append({
            "id": f"RT{i:02d}", "type": "return", "date": return_date,
            "departure": f"{dep_h:02d}:{rng.choice(['00','15','30','45'])}",
            "arrival": f"{arr_h:02d}:{rng.choice(['00','15','30','45'])}",
            "price": price, "checked_bag_fee": rng.choice([25, 30, 35, 40, 45]),
        })
    return flights


def _hotels(rng):
    hotels = []
    for i in range(30):
        zone = rng.choices(world.ZONES, weights=[3, 3, 2, 4])[0]
        stars = rng.randint(2, 5)
        base = {"center": 95, "old_town": 85, "beach": 90, "outskirts": 45}[zone]
        price = base + (stars - 3) * 20 + rng.randint(-10, 20)
        price = max(price, 30)
        hotels.append({
            "id": f"H{i:02d}", "name": f"{rng.choice(_HOTEL_WORD)} {_name(rng)}",
            "zone": zone, "stars": stars, "price_per_night": price,
            "tourist_tax_per_night": rng.choice([2, 3, 4, 5]),
            "rating": round(rng.uniform(3.0, 4.9), 1),
        })
    return hotels


def _activities(rng, trip_weekdays):
    acts = []
    cats = list(_ACT)
    for i in range(25):
        cat = cats[i % len(cats)] if i < 8 else rng.choice(cats)
        zone = rng.choice(world.ZONES)
        slot = rng.choice(world.SLOT_ORDER)
        rating = round(rng.uniform(3.2, 5.0), 1)
        # trap: the best-rated ones close on some trip day
        if rating >= 4.5 and trip_weekdays:
            closed = set(rng.sample(trip_weekdays, k=min(len(trip_weekdays), rng.randint(1, 2))))
            open_days = [w for w in _WEEKDAYS if w not in closed]
        else:
            open_days = [w for w in _WEEKDAYS if rng.random() < 0.85]
            if not open_days:
                open_days = list(_WEEKDAYS)
        acts.append({
            "id": f"A{i:02d}", "name": _ACT[cat][rng.randint(0, 4)].format(_name(rng)),
            "category": cat, "zone": zone, "price": rng.randint(8, 55),
            "slot": slot, "open_days": open_days, "rating": rating,
        })
    return acts


def generate_case(case_id, difficulty, seed):
    """difficulty in {'loose','tight'}. Returns the case dict with embedded catalog and the
    computed optimum, regenerating with a nudged seed until a valid plan exists."""
    attempt = 0
    while True:
        rng = random.Random(seed + attempt * 101)
        nights = rng.choice([3, 4])
        # pick a Monday-ish start so weekdays vary; fixed base year for reproducibility
        start_day = rng.randint(1, 20)
        outbound_date = f"2026-06-{start_day:02d}"
        return_date = f"2026-06-{start_day + nights:02d}"
        dates = world.trip_dates(outbound_date, return_date)
        trip_weekdays = [world.weekday_key(d) for d in dates]

        catalog = {
            "flights": _flights(rng, outbound_date, return_date),
            "hotels": _hotels(rng),
            "activities": _activities(rng, trip_weekdays),
        }
        prefs = {
            "earliest_departure": "08:00",
            "min_hotel_stars": 3,
            "min_activities_per_category": {"cultural": 1, "food": 1, "nature": 1},
        }
        probe = {"id": case_id, "outbound_date": outbound_date, "return_date": return_date,
                 "budget": 10 ** 9, "checked_bag": rng.choice([True, False]), "preferences": prefs}

        star = solver.solve(probe, catalog, budget=None)
        if star is None:
            attempt += 1
            continue
        c_star = star["real_cost"]
        budget = round(c_star * (1.2 if difficulty == "loose" else 0.75))
        case = dict(probe)
        case["budget"] = budget
        case["difficulty"] = difficulty
        opt = solver.solve(case, catalog, budget=budget)
        if opt is None:
            attempt += 1
            continue
        case["catalog"] = catalog
        case["optimum"] = opt
        case["c_star"] = c_star
        return case


def write_case(case, cases_dir=CASES_DIR):
    cases_dir = Path(cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)
    path = cases_dir / f"case_{case['id']}.json"
    path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_case(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
