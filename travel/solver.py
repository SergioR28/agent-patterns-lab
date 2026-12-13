"""Optimal planner: maximize sum of activity ratings subject to ALL constraints, tie-break by
lowest real cost. Enumerates valid flights/hotels and solves activity selection with CP-SAT.

Speed: the max achievable rating depends only on the "calendar signature" (which slots are
open each day, set by the flights' arrival/departure times), not on prices. So we group flight
pairs by signature, keep the cheapest flight for each arrival/departure slot-set, and solve the
activity ILP per (signature, hotel). Returns the best plan or None if infeasible.
"""
from ortools.sat.python import cp_model

from . import world

RATING_SCALE = 10          # ratings -> integers (x10)
RATING_WEIGHT = 1_000_000  # dominates cost in the objective (lexicographic: rating, then cost)


def _valid_outbound(case, flights):
    cut = world.to_minutes(case["preferences"]["earliest_departure"])
    return [f for f in flights if f["type"] == "outbound"
            and f["date"] == case["outbound_date"]
            and world.to_minutes(f["departure"]) >= cut]


def _valid_return(case, flights):
    return [f for f in flights if f["type"] == "return" and f["date"] == case["return_date"]]


def _valid_hotels(case, hotels):
    return [h for h in hotels if h["stars"] >= case["preferences"]["min_hotel_stars"]]


def _calendar(case, ob, rt):
    """{date_iso: (slots)} -> frozen signature + the usable (date,slot) grid."""
    by_date = world.available_slots_by_date(case, ob, rt)
    sig = tuple((d, by_date[d]) for d in sorted(by_date))
    return sig, by_date


def _solve_activities(case, catalog, by_date, budget_for_activities, hotel):
    """Max rating (tie: min variable cost) for activities on this calendar+hotel.
    Returns (rating_sum_float, var_cost, [(activity, date_iso)]) or None if infeasible.
    budget_for_activities = remaining euros for activity prices + their transport; None = no cap.
    """
    acts = catalog["activities"]
    mins = case["preferences"].get("min_activities_per_category", {}) or {}
    model = cp_model.CpModel()

    xs = {}                       # (a_index, date_iso) -> BoolVar
    for ai, a in enumerate(acts):
        for d_iso, slots in by_date.items():
            if a["slot"] in slots and _open(a, d_iso):
                xs[(ai, d_iso)] = model.NewBoolVar(f"x_{ai}_{d_iso}")
    if not xs:
        # no activity placeable; only feasible if all category minimums are zero
        if any(v > 0 for v in mins.values()):
            return None
        return 0.0, 0, []

    # each activity at most once
    for ai in range(len(acts)):
        vs = [xs[(ai, d)] for d in by_date if (ai, d) in xs]
        if vs:
            model.Add(sum(vs) <= 1)
    # one activity per (date, slot)
    for d_iso, slots in by_date.items():
        for s in slots:
            vs = [xs[(ai, d_iso)] for ai, a in enumerate(acts)
                  if (ai, d_iso) in xs and a["slot"] == s]
            if vs:
                model.Add(sum(vs) <= 1)
    # category minimums
    for cat, need in mins.items():
        if need <= 0:
            continue
        vs = [xs[(ai, d)] for (ai, d) in xs if acts[ai]["category"] == cat]
        model.Add(sum(vs) >= need)

    # variable cost = activity price + round-trip transport hotel<->activity
    cost_terms = []
    for (ai, d), var in xs.items():
        a = acts[ai]
        c = a["price"] + 2 * world.transport_cost(hotel["zone"], a["zone"])
        cost_terms.append(c * var)
    if budget_for_activities is not None:
        model.Add(sum(cost_terms) <= int(budget_for_activities))

    rating_terms = [int(round(acts[ai]["rating"] * RATING_SCALE)) * var for (ai, d), var in xs.items()]
    model.Maximize(RATING_WEIGHT * sum(rating_terms) - sum(cost_terms))

    solver = cp_model.CpSolver()
    # deterministic: a single worker + fixed seed so the same case always yields the same plan
    # (not just the same objective value) across runs — needed for reproducibility.
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    chosen = [(acts[ai], d) for (ai, d), var in xs.items() if solver.Value(var) == 1]
    rating = sum(a["rating"] for a, _ in chosen)
    var_cost = sum(a["price"] + 2 * world.transport_cost(hotel["zone"], a["zone"]) for a, _ in chosen)
    return rating, var_cost, chosen


def _open(activity, date_iso):
    return world.weekday_key(world.parse_date(date_iso)) in activity["open_days"]


def _fixed_cost(case, ob, rt, hotel):
    cost = ob["price"] + rt["price"]
    if case["checked_bag"]:
        cost += ob["checked_bag_fee"] + rt["checked_bag_fee"]
    n = world.nights(case["outbound_date"], case["return_date"])
    cost += n * (hotel["price_per_night"] + hotel["tourist_tax_per_night"])
    cost += 2 * world.transport_cost(world.AIRPORT_ZONE, hotel["zone"])
    return cost


def solve(case, catalog, budget=None):
    """Best plan for the case. budget=None means ignore the budget (used to compute C*).
    Returns dict {rating, real_cost, plan} or None if no valid plan exists."""
    obs = _valid_outbound(case, catalog["flights"])
    rts = _valid_return(case, catalog["flights"])
    hotels = _valid_hotels(case, catalog["hotels"])
    if not obs or not rts or not hotels:
        return None

    # cheapest outbound per arrival slot-set, cheapest return per departure slot-set
    def flight_cost(f):
        return f["price"] + (f["checked_bag_fee"] if case["checked_bag"] else 0)

    best_ob, best_rt = {}, {}
    for f in obs:
        k = world.slots_on_arrival_day(f["arrival"])
        if k not in best_ob or flight_cost(f) < flight_cost(best_ob[k]):
            best_ob[k] = f
    for f in rts:
        k = world.slots_on_departure_day(f["departure"])
        if k not in best_rt or flight_cost(f) < flight_cost(best_rt[k]):
            best_rt[k] = f

    best = None  # (rating, -cost) comparable
    for ob in best_ob.values():
        for rt in best_rt.values():
            sig, by_date = _calendar(case, ob, rt)
            for hotel in hotels:
                F = _fixed_cost(case, ob, rt, hotel)
                if budget is not None and F > budget:
                    continue
                remaining = None if budget is None else budget - F
                res = _solve_activities(case, catalog, by_date, remaining, hotel)
                if res is None:
                    continue
                rating, var_cost, chosen = res
                total = F + var_cost
                key = (rating, -total)
                if best is None or key > best[0]:
                    plan = {
                        "outbound_flight": ob["id"], "return_flight": rt["id"], "hotel": hotel["id"],
                        "activities": [{"id": a["id"], "date": d, "slot": a["slot"]} for a, d in chosen],
                    }
                    best = (key, rating, total, plan)
    if best is None:
        return None
    return {"rating": best[1], "real_cost": best[2], "plan": best[3]}
