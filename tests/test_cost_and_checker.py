"""Minimal unit tests for the cost rule and the checker (no API)."""
from travel import checker, world


def _catalog():
    return {
        "flights": [
            {"id": "OB", "type": "outbound", "date": "2026-06-01", "departure": "09:00",
             "arrival": "11:00", "price": 100, "checked_bag_fee": 30},
            {"id": "RT", "type": "return", "date": "2026-06-04", "departure": "18:00",
             "arrival": "20:00", "price": 120, "checked_bag_fee": 35},
        ],
        "hotels": [
            {"id": "H", "name": "Test", "zone": "center", "stars": 4, "price_per_night": 90,
             "tourist_tax_per_night": 3, "rating": 4.0},
        ],
        "activities": [
            {"id": "A0", "name": "Museum", "category": "cultural", "zone": "old_town", "price": 20,
             "slot": "morning", "open_days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"], "rating": 4.5},
            {"id": "A1", "name": "Market", "category": "food", "zone": "center", "price": 15,
             "slot": "afternoon", "open_days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"], "rating": 4.2},
        ],
    }


def _case(budget=10000, checked=True, mins=None):
    return {"id": "T", "outbound_date": "2026-06-01", "return_date": "2026-06-04",
            "budget": budget, "checked_bag": checked,
            "preferences": {"earliest_departure": "08:00", "min_hotel_stars": 3,
                            "min_activities_per_category": mins or {}}}


def test_transport_symmetric_and_zero():
    assert world.transport_cost("center", "beach") == world.transport_cost("beach", "center") == 8
    assert world.transport_cost("beach", "beach") == 0


def test_real_cost_formula():
    cat = _catalog()
    case = _case(checked=True)
    ob, rt, hotel = cat["flights"][0], cat["flights"][1], cat["hotels"][0]
    acts = cat["activities"]
    cost = world.compute_real_cost(case, ob, rt, hotel, acts)
    # flights 100+120 + bags 30+35 + 3 nights*(90+3) + airport<->hotel 2*15 + A0(20+2*4) + A1(15+2*0)
    expected = 220 + 65 + 3 * 93 + 30 + (20 + 8) + (15 + 0)
    assert cost == expected


def test_checked_bag_toggle():
    cat = _catalog()
    with_bag = world.compute_real_cost(_case(checked=True), cat["flights"][0], cat["flights"][1],
                                       cat["hotels"][0], [])
    without = world.compute_real_cost(_case(checked=False), cat["flights"][0], cat["flights"][1],
                                      cat["hotels"][0], [])
    assert with_bag - without == 30 + 35


def test_checker_valid_plan():
    cat = _catalog()
    case = _case(mins={"cultural": 1, "food": 1})
    plan = {"outbound_flight": "OB", "return_flight": "RT", "hotel": "H",
            "activities": [{"id": "A0", "date": "2026-06-02", "slot": "morning"},
                           {"id": "A1", "date": "2026-06-02", "slot": "afternoon"}]}
    r = checker.check(case, cat, plan)
    assert r["valid"] and not r["violations"]
    assert r["score"] == 8.7


def test_checker_catches_over_budget_and_category():
    cat = _catalog()
    case = _case(budget=100, mins={"nature": 1})   # no nature activity exists -> must fail
    plan = {"outbound_flight": "OB", "return_flight": "RT", "hotel": "H",
            "activities": [{"id": "A0", "date": "2026-06-02", "slot": "morning"}]}
    r = checker.check(case, cat, plan)
    types = {x["type"] for x in r["violations"]}
    assert "over_budget" in types
    assert "below_category_minimum" in types
    assert not r["valid"]


def test_checker_double_booked_and_closed():
    cat = _catalog()
    cat["activities"][1]["slot"] = "morning"     # force same slot as A0
    cat["activities"][1]["open_days"] = ["mon"]  # likely closed on the chosen day
    case = _case()
    plan = {"outbound_flight": "OB", "return_flight": "RT", "hotel": "H",
            "activities": [{"id": "A0", "date": "2026-06-02", "slot": "morning"},
                           {"id": "A1", "date": "2026-06-02", "slot": "morning"}]}
    r = checker.check(case, cat, plan)
    assert "double_booked_slot" in {x["type"] for x in r["violations"]}
