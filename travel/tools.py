"""Agent tools over a single case's catalog. Every search returns at most 5 results. Tool
descriptions are written for the model (clear inputs, what they return, how to sort), per the
"Writing tools for agents" guidance. submit_plan is the terminal tool.
"""
from . import world

MAX_RESULTS = 5

TOOL_SCHEMAS = [
    {
        "name": "search_flights",
        "description": (
            "Search available flights for this trip. Returns up to 5 flights, each with id, "
            "type, date, departure, arrival, price (EUR) and checked_bag_fee. Use type to pick "
            "the leg: 'outbound' (arrival to Valmora) or 'return'. departure_after filters out "
            "flights that leave earlier than 'HH:MM' (useful to respect the earliest-departure "
            "preference). max_price caps the ticket price. sort_by orders the results: 'price' "
            "(cheapest first), 'departure' (earliest first) or 'arrival' (earliest first)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["outbound", "return"]},
                "departure_after": {"type": "string", "description": "HH:MM, keep flights departing at or after this time"},
                "max_price": {"type": "number"},
                "sort_by": {"type": "string", "enum": ["price", "departure", "arrival"]},
            },
            "required": ["type"],
        },
    },
    {
        "name": "search_hotels",
        "description": (
            "Search hotels in Valmora. Returns up to 5 hotels with id, name, zone, stars, "
            "price_per_night (EUR), tourist_tax_per_night (EUR) and rating. zone filters by "
            "area (center, old_town, beach, outskirts; the airport is in outskirts). min_stars "
            "keeps hotels with at least that many stars. max_price_per_night caps the nightly "
            "price. sort_by: 'price' (cheapest night first), 'stars' or 'rating' (highest first)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "zone": {"type": "string", "enum": list(world.ZONES)},
                "min_stars": {"type": "integer"},
                "max_price_per_night": {"type": "number"},
                "sort_by": {"type": "string", "enum": ["price", "stars", "rating"]},
            },
        },
    },
    {
        "name": "search_activities",
        "description": (
            "Search activities. Returns up to 5 with id, name, category (cultural, food, "
            "nature, nightlife), zone, price (EUR), slot (morning, afternoon or evening), "
            "open_days (weekday keys mon..sun) and rating. category and zone filter; day keeps "
            "only activities open on that weekday (e.g. 'sat'); max_price caps the price. "
            "sort_by: 'rating' (best first) or 'price' (cheapest first)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": ["cultural", "food", "nature", "nightlife"]},
                "zone": {"type": "string", "enum": list(world.ZONES)},
                "day": {"type": "string", "description": "weekday key: mon,tue,wed,thu,fri,sat,sun"},
                "max_price": {"type": "number"},
                "sort_by": {"type": "string", "enum": ["rating", "price"]},
            },
        },
    },
    {
        "name": "submit_plan",
        "description": (
            "Submit the final travel plan and end the task. Provide the chosen outbound_flight "
            "id, return_flight id, hotel id, and the list of activities, each as "
            "{id, date (YYYY-MM-DD), slot}. Submit only once, when the plan is complete and "
            "within budget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "outbound_flight": {"type": "string"},
                "return_flight": {"type": "string"},
                "hotel": {"type": "string"},
                "activities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "date": {"type": "string"},
                            "slot": {"type": "string", "enum": list(world.SLOT_ORDER)},
                        },
                        "required": ["id", "date", "slot"],
                    },
                },
            },
            "required": ["outbound_flight", "return_flight", "hotel", "activities"],
        },
    },
]


class ToolBox:
    """Executes tool calls against one case's catalog. The submitted plan is stored in
    `self.submitted` for the caller to score with the checker."""

    def __init__(self, case):
        self.case = case
        self.catalog = case["catalog"]
        self.submitted = None

    def run(self, name, args):
        if name == "search_flights":
            return self._flights(args)
        if name == "search_hotels":
            return self._hotels(args)
        if name == "search_activities":
            return self._activities(args)
        if name == "submit_plan":
            self.submitted = {k: args.get(k) for k in ("outbound_flight", "return_flight", "hotel", "activities")}
            return {"status": "received"}
        return {"error": f"unknown tool {name}"}

    def _flights(self, a):
        res = [f for f in self.catalog["flights"] if f["type"] == a["type"]]
        if a.get("departure_after"):
            cut = world.to_minutes(a["departure_after"])
            res = [f for f in res if world.to_minutes(f["departure"]) >= cut]
        if a.get("max_price") is not None:
            res = [f for f in res if f["price"] <= a["max_price"]]
        key = {"price": lambda f: f["price"],
               "departure": lambda f: world.to_minutes(f["departure"]),
               "arrival": lambda f: world.to_minutes(f["arrival"])}.get(a.get("sort_by", "price"))
        res.sort(key=key)
        return {"results": res[:MAX_RESULTS], "total_matches": len(res)}

    def _hotels(self, a):
        res = list(self.catalog["hotels"])
        if a.get("zone"):
            res = [h for h in res if h["zone"] == a["zone"]]
        if a.get("min_stars") is not None:
            res = [h for h in res if h["stars"] >= a["min_stars"]]
        if a.get("max_price_per_night") is not None:
            res = [h for h in res if h["price_per_night"] <= a["max_price_per_night"]]
        key = {"price": lambda h: h["price_per_night"],
               "stars": lambda h: -h["stars"],
               "rating": lambda h: -h["rating"]}.get(a.get("sort_by", "price"))
        res.sort(key=key)
        return {"results": res[:MAX_RESULTS], "total_matches": len(res)}

    def _activities(self, a):
        res = list(self.catalog["activities"])
        if a.get("category"):
            res = [x for x in res if x["category"] == a["category"]]
        if a.get("zone"):
            res = [x for x in res if x["zone"] == a["zone"]]
        if a.get("day"):
            res = [x for x in res if a["day"] in x["open_days"]]
        if a.get("max_price") is not None:
            res = [x for x in res if x["price"] <= a["max_price"]]
        key = {"rating": lambda x: -x["rating"], "price": lambda x: x["price"]}.get(a.get("sort_by", "rating"))
        res.sort(key=key)
        return {"results": res[:MAX_RESULTS], "total_matches": len(res)}
