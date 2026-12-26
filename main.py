#!/usr/bin/env python3
"""Exact Chinese Postman: least total weight of a closed walk covering every edge.

Answer = (sum of ALL edge weights) + (min-weight perfect matching on the
odd-degree vertices, with shortest-path distances between them).

Speed design (N <= 32, M <= 1000, odd vertices k <= 18):
- one pass over the int stream: total, degree parity, and the minimum
  parallel edge per vertex pair in a flat n*n list (self-loops only add
  weight and +2 degree, so they never affect parity or shortest paths);
- Dijkstra from each odd vertex over that min-edge adjacency, with heapq
  functions bound locally, stopping once every odd vertex is settled;
- matching by an iterative DP over only the masks reachable by repeatedly
  pairing the lowest unpaired vertex (4,181 of 262,144 masks at k = 18),
  held in one flat list indexed by mask.
"""
import sys, os, glob
from heapq import heappush, heappop

INF = 1 << 62


def _read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'rb') as f:
            return f.read(), None
    ins = sorted(glob.glob('/input/*.in'))
    if len(ins) == 1:
        path = ins[0]
        with open(path, 'rb') as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(path))[0]
        return data, '/output/' + stem + '.out'
    return sys.stdin.buffer.read(), None


def _emit(text, out_path):
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def solve(data):
    vals = list(map(int, data.split()))
    if not vals:
        return ''
    it = iter(vals)
    t = next(it)
    out = []
    out_append = out.append
    for _ in range(t):
        n = next(it); m = next(it)
        total = 0
        parity = bytearray(n)
        nn = n * n
        minw = [INF] * nn
        for _ in range(m):
            u = next(it); v = next(it); w = next(it)
            total += w
            if u == v:
                continue
            parity[u] ^= 1; parity[v] ^= 1
            a = u * n + v
            if w < minw[a]:
                minw[a] = w; minw[v * n + u] = w
        odd = [i for i in range(n) if parity[i]]
        k = len(odd)
        if k == 0:
            out_append(str(total))
            continue
        # adjacency from the min-edge matrix
        adj = [[] for _ in range(n)]
        for u in range(n):
            base = u * n
            au = adj[u]
            for v in range(u + 1, n):
                w = minw[base + v]
                if w != INF:
                    au.append((v, w))
                    adj[v].append((u, w))
        # flat k x k shortest-path distances between odd vertices
        dist = [0] * (k * k)
        odd_index = [-1] * n
        for i, v in enumerate(odd):
            odd_index[v] = i
        for i, s in enumerate(odd):
            d = [INF] * n
            d[s] = 0
            pq = [(0, s)]
            remaining = k
            base = i * k
            while pq:
                du, u = heappop(pq)
                if du != d[u]:
                    continue
                oi = odd_index[u]
                if oi >= 0:
                    dist[base + oi] = du
                    remaining -= 1
                    if remaining == 0:
                        break
                for v, w in adj[u]:
                    nd = du + w
                    if nd < d[v]:
                        d[v] = nd
                        heappush(pq, (nd, v))
        if k == 2:
            out_append(str(total + dist[1]))
            continue
        # iterative DP over reachable masks only: always pair the lowest
        # unpaired vertex next, layer by layer (2 more bits per layer)
        full = (1 << k) - 1
        dp = [INF] * (full + 1)
        dp[0] = 0
        layer = [0]
        for _step in range(k // 2):
            nxt = []
            nxt_append = nxt.append
            seen = set()
            for mask in layer:
                dm = dp[mask]
                rem = full ^ mask
                lsb = rem & -rem
                i = lsb.bit_length() - 1
                rest = rem ^ lsb
                base = i * k
                mm = rest
                while mm:
                    l2 = mm & -mm
                    j = l2.bit_length() - 1
                    nmask = mask | lsb | l2
                    val = dm + dist[base + j]
                    if val < dp[nmask]:
                        dp[nmask] = val
                        if nmask not in seen:
                            seen.add(nmask)
                            nxt_append(nmask)
                    mm ^= l2
            layer = nxt
        out_append(str(total + dp[full]))
    return '\n'.join(out) + ('\n' if out else '')


def main():
    data, out_path = _read_input()
    _emit(solve(data), out_path)


if __name__ == '__main__':
    main()
