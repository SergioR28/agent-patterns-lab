"""The shared task system prompt. The world rules (slots, transport, how cost is computed)
live here so every variant (single, parallelizer, orchestrator) sees exactly the same rules.
"""
from travel import world


def _transport_table():
    pairs = [("center", "old_town"), ("center", "beach"), ("center", "outskirts"),
             ("old_town", "beach"), ("old_town", "outskirts"), ("beach", "outskirts")]
    return "; ".join(f"{a}-{b} = {world.transport_cost(a, b)} EUR" for a, b in pairs)


def _slots_table():
    return "; ".join(f"{s} {world.SLOTS[s][0]}-{world.SLOTS[s][1]}" for s in world.SLOT_ORDER)


SYSTEM = f"""You are planning a trip to the invented city of Valmora. Build the best possible
plan for the given request using ONLY the tools provided, then call submit_plan exactly once.

GOAL: maximize the total rating of the chosen activities while satisfying EVERY constraint and
staying within budget. A higher-rating valid plan is better; ties are broken by lower cost.

WORLD RULES
- Zones: {", ".join(world.ZONES)}. The airport is in {world.AIRPORT_ZONE}.
- Transport cost per one-way trip between zones (EUR, same zone = 0): {_transport_table()}.
- Time slots (one activity per slot per day): {_slots_table()}.
- Arrival day: only slots that START at or after arrival + 2h are usable.
- Departure day: only slots that END at or before the return flight's departure - 3h are usable.
- Nights = number of days between the outbound and return dates.

HOW THE REAL COST IS COMPUTED (EUR)
  outbound price + return price
  + checked_bag_fee of each flight IF the request has checked_bag = true
  + nights x (hotel price_per_night + hotel tourist_tax_per_night)
  + airport<->hotel transport on arrival and on departure (2 x cost(outskirts, hotel zone))
  + for each activity: its price + 2 x cost(hotel zone, activity zone)

CONSTRAINTS TO RESPECT
- Flights must match the requested dates; the outbound must depart at or after
  preferences.earliest_departure.
- Hotel must have at least preferences.min_hotel_stars stars.
- Each activity must be open on its chosen weekday (open_days) and its slot must be available
  that day. One activity per (day, slot); no activity twice.
- Meet preferences.min_activities_per_category for every listed category.
- The real cost must be <= budget.

STRATEGY HINTS
- The cheapest flights often depart too early or arrive at night (you lose the first or last
  day's slots). The cheapest hotels are usually in outskirts (far => high transport). The best
  activities may be closed on some trip days or clash in the same slot. Weigh rating vs cost.
- Search, reason, and only submit a complete plan you have verified is within budget.
"""
