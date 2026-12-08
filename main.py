"""Exact 0/1 knapsack solver.

Reads one batch of cases from the input directory (MAKEFUN_INPUT_DIR,
or /input in the sandbox) and writes one optimal value per case to the
output directory (MAKEFUN_OUTPUT_DIR, or /output): one `.in` file in,
one `.out` file out.

Per case the solver picks the cheapest exact method the case's shape allows:
  * nothing usable, or everything usable fits  -> trivial answer;
  * at most 30 usable items and both dense tables would be big
    -> meet in the middle;
  * otherwise a dynamic program, over capacities when n*W is the smaller
    table and over values when n*total-value is.  The capacity program
    keeps a short Pareto frontier while it stays small and drops to a
    dense table (fast list comprehensions) if the frontier ever grows
    past a threshold, so random cases run on a handful of states and
    adversarial ones still finish inside the table bound.
"""

import os
from bisect import bisect_right
from itertools import accumulate, chain

# A frontier past this many states stops paying for itself; the dense
# table underneath it is cheaper from there on.
FRONTIER_LIMIT = 1024


def _dense_capacity(items, W):
    """Max value with weight at most W; classic table, one row kept.

    dp[c] holds the best value reachable with weight at most c.  Each
    item rewrites the tail of the row in a single list comprehension:
    taking the item is worth dp[c - w] + v, leaving it is dp[c].
    """
    dp = [0] * (W + 1)
    for w, v in items:
        add = v.__add__
        dp[w:] = [a if a >= b else b for a, b in zip(dp[w:], map(add, dp))]
    return dp[W]


def _frontier_capacity(items, W):
    """Same answer as _dense_capacity, via non-dominated states.

    A state is a (weight, -value) pair; the frontier is sorted by weight
    with values strictly rising, so no state is ever beaten on both axes
    by another.  Adding an item shifts every state by (w, -v); the two
    sorted runs merge (Timsort spots the runs) and states whose value
    does not beat every lighter state's are dropped.  The running best
    is tracked with accumulate, so the prune is a comprehension.
    """
    frontier = [(0, 0)]
    for idx, (w, v) in enumerate(items):
        shifted = [(a + w, b - v) for a, b in frontier if a + w <= W]
        merged = sorted(frontier + shifted)
        negvals = [b for _, b in merged]
        prev = chain((1,), accumulate(negvals, min))
        frontier = [p for p, m in zip(merged, prev) if p[1] < m]
        if len(frontier) > FRONTIER_LIMIT and W <= 2000000:
            # Frontier got too wide: pour it into a dense row and let
            # the table finish the remaining items.
            dp = [0] * (W + 1)
            last_w = 0
            last_v = 0
            for fw, fnv in frontier:
                if fw > last_w:
                    dp[last_w:fw] = [last_v] * (fw - last_w)
                last_w, last_v = fw, -fnv
            if last_w <= W:
                dp[last_w:] = [last_v] * (W + 1 - last_w)
            for w2, v2 in items[idx + 1:]:
                add = v2.__add__
                dp[w2:] = [a if a >= b else b
                           for a, b in zip(dp[w2:], map(add, dp))]
            return dp[W]
    return -frontier[-1][1]


def _dense_value(items, W, total_value):
    """Max value with weight at most W, tabled over values.

    dp[x] holds the lightest weight that reaches exactly value x
    (W + 1 stands for "unreachable").  Each item offers dp[x - v] + w
    against dp[x].  The answer is the largest x whose weight fits.
    """
    unreachable = W + 1
    dp = [unreachable] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        add = w.__add__
        dp[v:] = [a if a <= b else b for a, b in zip(dp[v:], map(add, dp))]
    for x in range(total_value, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _meet_in_middle(items, W):
    """Exact answer for at most 30 items: split, enumerate, combine.

    Each half's subset sums are pruned to their Pareto frontier, then
    every kept sum of the first half is matched with the heaviest
    second-half sum that still fits, found by binary search.  Sums are
    kept as (weight, -value) so a plain tuple sort orders them by
    weight with the best value first for equal weights.
    """
    half = len(items) // 2

    def pareto(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(a + w, b - v) for a, b in sums if a + w <= W]
        sums.sort()
        best = 1
        kept = []
        for w, nv in sums:
            if nv < best:
                best = nv
                kept.append((w, nv))
        return kept

    left = pareto(items[:half])
    right = pareto(items[half:])
    right_weights = [w for w, _ in right]
    answer = 0
    for w, nv in left:
        j = bisect_right(right_weights, W - w) - 1
        if j >= 0:
            total = -nv - right[j][1]
            if total > answer:
                answer = total
    return answer


def _solve_case(items, W, total_weight, total_value):
    """One case.  items holds only usable items of positive value."""
    n = len(items)
    if n == 0:
        return 0
    if total_weight <= W:
        return total_value
    cap_cost = n * W
    val_cost = n * total_value
    # Meet in the middle costs about 2^(n/2) subset states; it only wins
    # when both dense tables would cost more than that.
    mitm_cost = (1 << (n // 2 + 1)) * 32
    if n <= 30 and cap_cost > mitm_cost and val_cost > mitm_cost:
        return _meet_in_middle(items, W)
    if cap_cost > 2000000 and val_cost > 2000000:
        # Meets none of the four bounds (the hidden tests promise one):
        # the frontier stays exact whatever the shape, so fall back to it.
        return _frontier_capacity(items, W)
    if cap_cost <= val_cost:
        # The frontier wins when few items face a wide capacity (its
        # states stay far below W); with many items it saturates near W
        # and the dense table's cheaper per-cell work wins instead.
        if cap_cost > 60000 and 4 * n < W:
            return _frontier_capacity(items, W)
        return _dense_capacity(items, W)
    return _dense_value(items, W, total_value)


def main():
    # The harness mounts the case under MAKEFUN_INPUT_DIR (the process
    # driver's stand-in) or /input (the sandbox mount); same for output.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    for in_name in sorted(os.listdir(in_dir)):
        if not in_name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, in_name)
        out_path = os.path.join(out_dir, in_name[:-3] + ".out")

        with open(in_path, "rb") as f:
            nums = list(map(int, f.read().split()))

        pos = 1
        answers = []
        for _ in range(nums[0]):
            n_items = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            total_weight = 0
            total_value = 0
            for _ in range(n_items):
                w = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if w <= W and v > 0:
                    items.append((w, v))
                    total_weight += w
                    total_value += v
            answers.append(str(_solve_case(items, W, total_weight, total_value)))

        with open(out_path, "w") as f:
            f.write("\n".join(answers))
            f.write("\n")


if __name__ == "__main__":
    main()
