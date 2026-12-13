"""Generate and persist cases (offline, no API).

  python gen_cases.py                      # pilot: 5 cases (2 loose + 3 tight) in data/cases/
  python gen_cases.py --full 30            # 30 NEW cases (15 loose + 15 tight) in data/cases_full/

The full set uses a different seed base so it does NOT reuse the pilot cases.
"""
import argparse
from pathlib import Path

from travel import generator

ROOT = Path(__file__).resolve().parent


def pilot_spec():
    return [("01", "loose"), ("02", "loose"), ("03", "tight"), ("04", "tight"), ("05", "tight")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=int, default=0, help="generate N new cases (half loose/half tight)")
    args = ap.parse_args()

    if args.full:
        n = args.full
        out_dir = ROOT / "data" / "cases_full"
        seed_base = 7000                       # distinct from the pilot's 1000-base
        half = n // 2
        spec = [(f"{i:02d}", "loose" if i <= half else "tight") for i in range(1, n + 1)]
    else:
        out_dir = ROOT / "data" / "cases"
        seed_base = 1000
        spec = pilot_spec()

    for cid, diff in spec:
        case = generator.generate_case(cid, diff, seed=seed_base + int(cid))
        path = generator.write_case(case, out_dir)
        print(f"case_{cid} [{diff}] budget={case['budget']} C*={case['c_star']} "
              f"opt_rating={round(case['optimum']['rating'], 1)} opt_cost={case['optimum']['real_cost']} "
              f"acts={len(case['optimum']['plan']['activities'])} -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
