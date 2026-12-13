"""The invented city of Valmora: zones, transport, time slots, and the canonical cost rule.

Every component (generator, solver, checker, agents) imports the world rules from here so the
cost of a plan is computed in exactly one place. All public text is English; the agent-facing
rules are summarized in agents/task_prompt.py from these same constants.
"""
from datetime import date, timedelta

# ---- zones & transport -------------------------------------------------------
ZONES = ("center", "old_town", "beach", "outskirts")
AIRPORT_ZONE = "outskirts"

# symmetric per-trip transport cost in euros; same zone = 0
_TRANSPORT = {
    ("center", "old_town"): 4,
    ("center", "beach"): 8,
    ("center", "outskirts"): 15,
    ("old_town", "beach"): 10,
    ("old_town", "outskirts"): 18,
    ("beach", "outskirts"): 12,
}


def transport_cost(z1, z2):
    if z1 == z2:
        return 0
    return _TRANSPORT.get((z1, z2)) or _TRANSPORT[(z2, z1)]


# ---- time slots --------------------------------------------------------------
# one activity per slot; times are local HH:MM
SLOTS = {
    "morning": ("09:00", "13:00"),
    "afternoon": ("15:00", "19:00"),
    "evening": ("20:00", "23:00"),
}
SLOT_ORDER = ("morning", "afternoon", "evening")

ARRIVAL_BUFFER_MIN = 120   # a slot on the arrival day must start >= arrival + 2h
DEPARTURE_BUFFER_MIN = 180  # a slot on the departure day must end <= flight departure - 3h

_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def to_minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def weekday_key(d):
    return _WEEKDAYS[d.weekday()]


def parse_date(s):
    y, m, d = s.split("-")
    return date(int(y), int(m), int(d))


def slots_on_arrival_day(arrival_hhmm):
    """Slots usable on the arrival day given the inbound flight's arrival time."""
    cutoff = to_minutes(arrival_hhmm) + ARRIVAL_BUFFER_MIN
    return tuple(s for s in SLOT_ORDER if to_minutes(SLOTS[s][0]) >= cutoff)


def slots_on_departure_day(departure_hhmm):
    """Slots usable on the departure day given the return flight's departure time."""
    cutoff = to_minutes(departure_hhmm) - DEPARTURE_BUFFER_MIN
    return tuple(s for s in SLOT_ORDER if to_minutes(SLOTS[s][1]) <= cutoff)


def trip_dates(outbound_date, return_date):
    """List of dates from arrival to departure inclusive."""
    d0, d1 = parse_date(outbound_date), parse_date(return_date)
    return [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]


def nights(outbound_date, return_date):
    return (parse_date(return_date) - parse_date(outbound_date)).days


def available_slots_by_date(case, outbound_flight, return_flight):
    """{date_iso: (slots...)} across the trip, honoring arrival/departure buffers."""
    dates = trip_dates(case["outbound_date"], case["return_date"])
    out = {}
    for i, d in enumerate(dates):
        if i == 0:
            slots = slots_on_arrival_day(outbound_flight["arrival"])
        elif i == len(dates) - 1:
            slots = slots_on_departure_day(return_flight["departure"])
        else:
            slots = SLOT_ORDER
        out[d.isoformat()] = slots
    return out


# ---- canonical cost ----------------------------------------------------------
def compute_real_cost(case, outbound_flight, return_flight, hotel, activities):
    """The one true cost of a plan (euros). `activities` is a list of activity dicts actually
    selected. Transport: 2*cost(hotel_zone, activity_zone) per activity, plus airport<->hotel
    on arrival and departure (2*cost(airport, hotel_zone))."""
    cost = outbound_flight["price"] + return_flight["price"]
    if case["checked_bag"]:
        cost += outbound_flight["checked_bag_fee"] + return_flight["checked_bag_fee"]
    n = nights(case["outbound_date"], case["return_date"])
    cost += n * (hotel["price_per_night"] + hotel["tourist_tax_per_night"])
    cost += 2 * transport_cost(AIRPORT_ZONE, hotel["zone"])
    for a in activities:
        cost += a["price"] + 2 * transport_cost(hotel["zone"], a["zone"])
    return cost
