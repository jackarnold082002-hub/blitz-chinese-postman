#!/usr/bin/env python3
"""Exact Chinese Postman: total weight + min perfect matching on odd-degree vertices.
All-pairs Dijkstra from odd vertices (adjacency keeps the minimum parallel edge,
while the total sums ALL edges, parallel edges included) + bitmask DP matching."""
import sys, os, glob, heapq
sys.setrecursionlimit(1000000)

def _read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            return f.read(), None
    ins = sorted(glob.glob('/input/*.in'))
    if len(ins) == 1:
        path = ins[0]
        with open(path, 'r') as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(path))[0]
        return data, '/output/' + stem + '.out'
    return sys.stdin.read(), None

def _emit(text, out_path):
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)

def dijkstra(src, adj, n):
    INF = 10**30
    dist = [INF]*n; dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd; heapq.heappush(pq, (nd, v))
    return dist

def solve_one(n, edges):
    total = 0
    deg = [0]*n
    best_edge = {}
    for u, v, w in edges:
        total += w
        deg[u] += 1; deg[v] += 1
        key = (u, v) if u < v else (v, u)
        if key not in best_edge or w < best_edge[key]:
            best_edge[key] = w
    adj = [[] for _ in range(n)]
    for (u, v), w in best_edge.items():
        adj[u].append((v, w)); adj[v].append((u, w))
    odd = [i for i in range(n) if deg[i] % 2 == 1]
    k = len(odd)
    if k == 0:
        return total
    # distances between odd vertices
    dists = {}
    for i, s in enumerate(odd):
        d = dijkstra(s, adj, n)
        for j, t in enumerate(odd):
            dists[(i, j)] = d[t]
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def dp(mask):
        if mask == 0:
            return 0
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rest = mask ^ lsb
        best = 10**30
        m = rest
        while m:
            l2 = m & -m
            j = l2.bit_length() - 1
            val = dists[(i, j)] + dp(rest ^ l2)
            if val < best:
                best = val
            m ^= l2
        return best
    return total + dp((1 << k) - 1)

def solve(data):
    it = iter(data.split())
    try:
        t = int(next(it))
    except StopIteration:
        return ''
    out = []
    for _ in range(t):
        n = int(next(it)); m = int(next(it))
        edges = []
        for _ in range(m):
            u = int(next(it)); v = int(next(it)); w = int(next(it))
            edges.append((u, v, w))
        out.append(str(solve_one(n, edges)))
    return '\n'.join(out) + ('\n' if out else '')

def main():
    data, out_path = _read_input()
    _emit(solve(data), out_path)

if __name__ == '__main__':
    main()
