#!/usr/bin/env python3
"""Reference Gaussian-HMM implementation, mirroring the browser's JS exactly
(same 3 deterministic inits, log-space Baum-Welch, Viterbi). Used to confirm the
in-browser numbers. Reads the bundled series straight out of index.html.

    python3 validate.py        # requires only the stdlib
"""
import json
import math
import re


def logsumexp(a):
    m = max(a)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in a))


def glp(x, mu, v):
    return -0.5 * math.log(2 * math.pi * v) - (x - mu) ** 2 / (2 * v)


def em_step(X, K, mu, varr, A, pi):
    n = len(X)
    logB = [[glp(X[t], mu[k], varr[k]) for k in range(K)] for t in range(n)]
    logA = [[math.log(A[i][j]) for j in range(K)] for i in range(K)]
    logpi = [math.log(p) for p in pi]
    la = [[0.0] * K for _ in range(n)]
    lb = [[0.0] * K for _ in range(n)]
    for k in range(K):
        la[0][k] = logpi[k] + logB[0][k]
    for t in range(1, n):
        for j in range(K):
            la[t][j] = logsumexp([la[t - 1][i] + logA[i][j] for i in range(K)]) + logB[t][j]
    L = logsumexp(la[n - 1])
    for k in range(K):
        lb[n - 1][k] = 0.0
    for t in range(n - 2, -1, -1):
        for i in range(K):
            lb[t][i] = logsumexp([logA[i][j] + logB[t + 1][j] + lb[t + 1][j] for j in range(K)])
    g = [[math.exp(la[t][k] + lb[t][k] - L) for k in range(K)] for t in range(n)]
    xi = [[0.0] * K for _ in range(K)]
    for t in range(n - 1):
        for i in range(K):
            for j in range(K):
                xi[i][j] += math.exp(la[t][i] + logA[i][j] + logB[t + 1][j] + lb[t + 1][j] - L)
    ps = sum(g[0])
    npi = [g[0][k] / ps for k in range(K)]
    nA = []
    for i in range(K):
        rs = sum(xi[i])
        nA.append([xi[i][j] / rs if rs > 0 else 1.0 / K for j in range(K)])
    nmu, nvar = [0.0] * K, [0.0] * K
    for k in range(K):
        sw = sum(g[t][k] for t in range(n))
        nmu[k] = sum(g[t][k] * X[t] for t in range(n)) / sw
        nvar[k] = max(sum(g[t][k] * (X[t] - nmu[k]) ** 2 for t in range(n)) / sw, 1e-8)
    return nmu, nvar, nA, npi, g, L


def fit_once(X, K, mu0, var0):
    mu, varr = list(mu0), list(var0)
    A = [[0.9 if i == j else 0.1 / (K - 1) for j in range(K)] for i in range(K)]
    pi = [1.0 / K] * K
    prev, g, L = -math.inf, None, None
    for _ in range(300):
        mu, varr, A, pi, g, L = em_step(X, K, mu, varr, A, pi)
        if abs(L - prev) < 1e-6:
            break
        prev = L
    return dict(mu=mu, varr=varr, A=A, pi=pi, g=g, L=L)


def quantiles(sorted_x, K):
    out = []
    n = len(sorted_x)
    for k in range(K):
        lo, hi = n * k // K, n * (k + 1) // K
        out.append(sum(sorted_x[lo:hi]) / max(1, hi - lo))
    return out


def fit_hmm(X, K):
    n = len(X)
    mean = sum(X) / n
    vv = sum((x - mean) ** 2 for x in X) / n
    sd = math.sqrt(vv)
    s = sorted(X)
    inits = [
        (quantiles(s, K), [vv] * K),
        ([s[min(n - 1, int((i + 0.5) / K * n))] for i in range(K)], [vv] * K),
        ([mean + (i - (K - 1) / 2) * sd for i in range(K)], [vv] * K),
    ]
    best = None
    for mu0, var0 in inits:
        m = fit_once(X, K, mu0, var0)
        if best is None or m["L"] > best["L"]:
            best = m
    return best


def main():
    html = open("index.html", encoding="utf-8").read()
    B = json.loads(re.search(r"var BUNDLE = (\{.*?\});\n\(function", html, re.S).group(1))
    by = {s["id"]: s for s in B["series"]}
    for sid in ("SP500_RET", "VIX", "INDPRO_YOY"):
        if sid not in by:
            continue
        X = by[sid]["values"]
        for K in (2, 3):
            m = fit_hmm(X, K)
            mus = " ".join("%.4f" % x for x in m["mu"])
            vs = " ".join("%.4f" % math.sqrt(x) for x in m["varr"])
            print("%-11s K=%d  logL=%.4f  mu=[%s]  sd=[%s]" % (sid, K, m["L"], mus, vs))
    # toy exact check (matches the JS toy)
    Xt = [0.0, 1.0, 0.0, 2.0]
    mu, varr, A, pi = [0.0, 1.5], [0.25, 0.25], [[0.7, 0.3], [0.4, 0.6]], [0.6, 0.4]
    n, K = 4, 2
    logB = [[glp(Xt[t], mu[k], varr[k]) for k in range(K)] for t in range(n)]
    logA = [[math.log(A[i][j]) for j in range(K)] for i in range(K)]
    la = [[0.0] * K for _ in range(n)]
    la[0] = [math.log(pi[k]) + logB[0][k] for k in range(K)]
    for t in range(1, n):
        for j in range(K):
            la[t][j] = logsumexp([la[t - 1][i] + logA[i][j] for i in range(K)]) + logB[t][j]
    print("toy logL=%.6f" % logsumexp(la[n - 1]))


if __name__ == "__main__":
    main()
