"""Exact minimum set cover, least CPU.

Reads a batch: T, then per case U M and M subsets (k followed by k
elements of {0..U-1}). Writes the minimum number of subsets covering
all elements, or -1 when impossible, one integer per line.

Method: int-bitmask branch-and-bound. A greedy cover (upper bound) and
a counting bound (sum of the largest subset sizes) settle easy cases
with no search. Otherwise dominated subsets are dropped, elements are
renamed rarest-first (so the first uncovered element is always a
minimum-degree branch), a packing bound (elements no single subset
covers two of) raises the lower bound, and an iterative-deepening
decision search proves each k from the lower bound up: counting and
packing bounds per node, a top-gains bound at small remaining k, and
a memo of masks already proven uncoverable within a budget.
"""
import os
import sys


def solve_one(U, masks_in):
    full = (1 << U) - 1
    masks = list({m for m in masks_in if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full in masks:
        return 1
    masks.sort(key=int.bit_count, reverse=True)
    sizes = [m.bit_count() for m in masks]
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)

    def greedy(rem, first=-1):
        cnt = 0
        if first >= 0:
            rem &= ~masks[first]
            cnt = 1
        while rem:
            best = 0
            best_gain = -1
            for m in masks:
                g = (m & rem).bit_count()
                if g > best_gain:
                    best_gain = g
                    best = m
            rem &= ~best
            cnt += 1
        return cnt

    ub = greedy(full)
    lb = 0
    while pref[lb] < U:
        lb += 1
    if lb >= ub:
        return ub

    # Drop dominated subsets (a subset of another subset never helps).
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept

    # Rename elements by ascending degree: low bits are rare elements,
    # so the first uncovered element has the fewest covering subsets.
    deg = [0] * U
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            deg[b.bit_length() - 1] += 1
            mm ^= b
    order = sorted(range(U), key=lambda e: deg[e])
    remap = [0] * U
    for new, old in enumerate(order):
        remap[old] = new
    renamed = []
    for m in masks:
        x = 0
        mm = m
        while mm:
            b = mm & -mm
            x |= 1 << remap[b.bit_length() - 1]
            mm ^= b
        renamed.append(x)
    masks = renamed

    elem_sets = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            elem_sets[b.bit_length() - 1].append(i)
            mm ^= b
    # neigh[e]: every element sharing a subset with e (for packing).
    neigh = [0] * U
    for e in range(U):
        u = 0
        for i in elem_sets[e]:
            u |= masks[i]
        neigh[e] = u

    def packing_lb(rem):
        cnt = 0
        while rem:
            b = rem & -rem
            cnt += 1
            rem &= ~neigh[b.bit_length() - 1]
        return cnt

    p = packing_lb(full)
    if p > lb:
        lb = p
    if lb >= ub:
        return ub
    if ub - lb > 1:
        for i in range(min(len(masks), 16)):
            g = greedy(full, i)
            if g < ub:
                ub = g
                if ub <= lb:
                    return ub

    failed = {}  # rem mask -> largest budget proven insufficient
    for budget in range(lb, ub):
        # Explicit stack; (rem, -k-1) marks "record failure for k"
        # after all children of that node have been explored.
        stack = [(full, budget)]
        found = False
        while stack:
            rem, k = stack.pop()
            if k < 0:
                if failed.get(rem, -1) < -k - 1:
                    failed[rem] = -k - 1
                continue
            if rem == 0:
                found = True
                break
            if k == 0:
                continue
            f = failed.get(rem)
            if f is not None and f >= k:
                continue
            pc = rem.bit_count()
            if pref[k] < pc:
                failed[rem] = k
                continue
            if k <= 4:
                gains = sorted(((m & rem).bit_count() for m in masks),
                               reverse=True)
                if sum(gains[:k]) < pc:
                    failed[rem] = k
                    continue
            if packing_lb(rem) > k:
                failed[rem] = k
                continue
            stack.append((rem, -k - 1))
            e = (rem & -rem).bit_length() - 1
            for i in reversed(elem_sets[e]):
                stack.append((rem & ~masks[i], k - 1))
        if found:
            return budget
    return ub


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    n = len(nums)
    out = []
    for _ in range(t):
        if idx + 1 >= n:
            break
        U = nums[idx]
        M = nums[idx + 1]
        idx += 2
        masks = []
        for _ in range(M):
            k = nums[idx]
            idx += 1
            m = 0
            for _ in range(k):
                m |= 1 << nums[idx]
                idx += 1
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    # Grader harness: case files in /input, answers to /output.
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join("/input", name), "rb") as fh:
                data = fh.read()
            with open(os.path.join("/output", name[:-3] + ".out"),
                      "w") as fh:
                fh.write(run(data))
        return
    sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
