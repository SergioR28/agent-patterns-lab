"""Validate an agent's plan against a case. The real cost is always recomputed here from the
world rules — never trusted from the agent. Also scores the plan and compares to the optimum.
"""
from . import world


def _index(catalog):
    return (
        {f["id"]: f for f in catalog["flights"]},
        {h["id"]: h for h in catalog["hotels"]},
        {a["id"]: a for a in catalog["activities"]},
    )


def check(case, catalog, plan, optimum=None):
    """Returns a dict: valid, violations[{type,detail}], real_cost, score, pct_of_optimum,
    is_optimal."""
    flights, hotels, activities = _index(catalog)
    v = []

    ob = flights.get(plan.get("outbound_flight"))
    rt = flights.get(plan.get("return_flight"))
    hotel = hotels.get(plan.get("hotel"))

    if ob is None or ob["type"] != "outbound" or ob["date"] != case["outbound_date"]:
        v.append({"type": "invalid_outbound_flight", "detail": plan.get("outbound_flight")})
    if rt is None or rt["type"] != "return" or rt["date"] != case["return_date"]:
        v.append({"type": "invalid_return_flight", "detail": plan.get("return_flight")})
    if hotel is None:
        v.append({"type": "invalid_hotel", "detail": plan.get("hotel")})

    # unrecoverable: cannot score without the three anchors
    if ob is None or rt is None or hotel is None:
        return {"valid": False, "violations": v, "real_cost": None,
                "score": 0.0, "pct_of_optimum": 0.0, "is_optimal": False}

    prefs = case["preferences"]
    if world.to_minutes(ob["departure"]) < world.to_minutes(prefs["earliest_departure"]):
        v.append({"type": "departure_before_earliest", "detail": ob["departure"]})
    if hotel["stars"] < prefs["min_hotel_stars"]:
        v.append({"type": "hotel_below_min_stars", "detail": hotel["stars"]})

    by_date = world.available_slots_by_date(case, ob, rt)
    seen_ids, used_slots = set(), set()
    chosen = []
    cat_counts = {}
    for item in plan.get("activities", []):
        a = activities.get(item.get("id"))
        if a is None:
            v.append({"type": "unknown_activity", "detail": item.get("id")}); continue
        d_iso, slot = item.get("date"), item.get("slot")
        if a["id"] in seen_ids:
            v.append({"type": "duplicate_activity", "detail": a["id"]}); continue
        seen_ids.add(a["id"])
        if slot != a["slot"]:
            v.append({"type": "slot_mismatch", "detail": a["id"]})
        if d_iso not in by_date:
            v.append({"type": "date_outside_trip", "detail": item}); continue
        if a["slot"] not in by_date[d_iso]:
            v.append({"type": "slot_not_available", "detail": item})
        if world.weekday_key(world.parse_date(d_iso)) not in a["open_days"]:
            v.append({"type": "activity_closed", "detail": item})
        if (d_iso, a["slot"]) in used_slots:
            v.append({"type": "double_booked_slot", "detail": (d_iso, a["slot"])})
        used_slots.add((d_iso, a["slot"]))
        cat_counts[a["category"]] = cat_counts.get(a["category"], 0) + 1
        chosen.append(a)

    for cat, need in (prefs.get("min_activities_per_category", {}) or {}).items():
        if cat_counts.get(cat, 0) < need:
            v.append({"type": "below_category_minimum", "detail": {cat: cat_counts.get(cat, 0), "need": need}})

    real_cost = world.compute_real_cost(case, ob, rt, hotel, chosen)
    if real_cost > case["budget"]:
        v.append({"type": "over_budget", "detail": {"real_cost": real_cost, "budget": case["budget"]}})

    score = sum(a["rating"] for a in chosen)
    valid = len(v) == 0
    pct = 0.0
    is_opt = False
    if optimum is not None and optimum.get("rating", 0) > 0:
        pct = round(score / optimum["rating"] * 100, 1)
        is_opt = valid and abs(score - optimum["rating"]) < 1e-6
    return {"valid": valid, "violations": v, "real_cost": real_cost,
            "score": round(score, 2), "pct_of_optimum": pct, "is_optimal": is_opt}
