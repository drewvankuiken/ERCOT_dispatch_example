"""How does estimating gas commitment affect simulated dispatch costs?"""
import numpy as np

from commitment import predict_online
from dispatch import CostSegment, dispatch_lp
from market import load_market

TRAIN = 28 * 24
PTDF = np.array([[0., -1.]])  # Positive exports from Other to Coast.
LIMIT = 3000.


def clear(load, renewable, coal, gas, limit=LIMIT):
    """Hypothetical one-hour offers in $/MWh, with local backup in each area."""
    offers = []
    for i, gas_price in enumerate((35., 45.)):
        stack = []
        start = 0.
        for width, price in [(renewable[i], 0.), (coal[i], 20.),
                             (gas[i], gas_price), (load[i], 150.)]:
            stack.append(CostSegment(start, start + width, price))
            start += width
        offers.append(stack)
    result = dispatch_lp(load, offers, PTDF, np.array([limit]))
    if result.status != "optimal" or result.shed.sum() > 1e-7:
        raise RuntimeError(f"Failed dispatch or unmet load: {result.status}")
    return result


def replay(market, gas):
    return [clear(market.load[t], market.renewable[t], market.coal[t], gas[t])
            for t in range(TRAIN, len(gas))]


def main():
    market = load_market()
    baseline, ridge = predict_online(market, TRAIN)
    reference = replay(market, market.online)
    print("July 29 to August 4, 2018 | 168 held-out hours")
    print("Mean absolute error: gas online per area, simulated hourly system cost")
    for label, gas in [("Mean share", baseline), ("Ridge", ridge)]:
        error = gas[TRAIN:] - market.online[TRAIN:]
        runs = replay(market, gas)
        costs = [abs(r.total_cost - ref.total_cost) for r, ref in zip(runs, reference)]
        print(f"{label:12} {np.abs(error).mean():,.1f} MW   ${np.mean(costs):,.0f}/h")

    peak = TRAIN + np.argmax(market.load[TRAIN:].sum(axis=1))
    for t in (TRAIN + 12, peak):
        compare_limits(market, ridge, t)


def compare_limits(market, ridge, t):
    from datetime import datetime, timedelta
    stamp = datetime(2018, 7, 1) + timedelta(hours=int(t))
    print(f"\n{stamp} | columns: Other, Coast")
    for name, values in [("Load", market.load), ("Renewables", market.renewable),
                         ("Coal online", market.coal), ("Gas online", market.online),
                         ("Ridge gas", ridge)]:
        print(f"{name:14} {values[t].round(1)} MW")
    for limit in (LIMIT, LIMIT * 2):
        r = clear(market.load[t], market.renewable[t], market.coal[t], ridge[t], limit)
        print(f"Limit {limit:.0f} MW | flow {r.flows[0]:.1f} MW | "
              f"prices {r.lmp.round(2)} $/MWh | cost ${r.total_cost:,.0f}")


if __name__ == "__main__":
    main()
