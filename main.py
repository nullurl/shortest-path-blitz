#!/usr/bin/env python3
"""Fast single-source shortest path solver (Dijkstra, binary heap).

Reads one case from /input/<id>.in and writes the answers to
/output/<id>.out, as the make.fun program/v1 harness requires. When run
outside the harness (no /input directory), it reads stdin and writes
stdout instead, so `python3 main.py < case.in` works for local testing.

Input:  N M Q, then M lines "u v w" (directed edge u -> v, weight w >= 0),
then Q lines "s t" (query). Nodes are 0..N-1. Weights are integers up to
10**12, so path totals can pass 2**53: exact integers throughout, no
floats anywhere.

Output: Q lines, one per query in input order: the least total weight
from s to t, or -1 when t is unreachable from s (s == t answers 0).

Speed: queries are grouped by source and Dijkstra runs once per distinct
source, stopping as soon as every target of that source is settled, so
repeated pairs cost nothing extra. The distance array is allocated once
and reset only for the nodes a run actually touched. Parsing is one
split + map(int, ...) over the whole file.
"""

import os
import sys
from heapq import heappop, heappush

INF = 10 ** 18


def solve(data):
    nums = list(map(int, data.split()))
    p = 0
    n = nums[p]
    m = nums[p + 1]
    q = nums[p + 2]
    p += 3

    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[p]
        v = nums[p + 1]
        w = nums[p + 2]
        p += 3
        adj[u].append((v, w))

    # Group queries by source: one Dijkstra run per distinct source.
    by_src = {}
    for qi in range(q):
        s = nums[p]
        t = nums[p + 1]
        p += 2
        lst = by_src.get(s)
        if lst is None:
            by_src[s] = [(qi, t)]
        else:
            lst.append((qi, t))

    ans = [0] * q
    if m == 0:
        # No edges: only s == t is reachable, at distance 0.
        for s, qlist in by_src.items():
            for qi, t in qlist:
                ans[qi] = 0 if t == s else -1
        return "\n".join(map(str, ans)) + "\n"

    dist = [INF] * n
    touched = []
    for s, qlist in by_src.items():
        targets = set()
        for _, t in qlist:
            targets.add(t)
        remaining = len(targets)

        dist[s] = 0
        touched.append(s)
        heap = [(0, s)]
        push = heappush
        pop = heappop
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if u in targets:
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    touched.append(v)
                    push(heap, (nd, v))

        for qi, t in qlist:
            dt = dist[t]
            ans[qi] = dt if dt != INF else -1

        # Reset only the nodes this run touched, for the next source.
        for u in touched:
            dist[u] = INF
        touched.clear()

    return "\n".join(map(str, ans)) + "\n"


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as f:
            data = f.read()
        out = solve(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as f:
            f.write(out)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
