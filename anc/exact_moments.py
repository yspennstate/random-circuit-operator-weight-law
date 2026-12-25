"""Exact fourth moments of a two-qubit Haar gate and the coefficients used in the paper.

Weingarten calculus on U(4) with rational arithmetic. The Weingarten function is taken
from the character formula for S_4.

    python exact_moments.py            writes out/exact.json and prints the checks
"""
import itertools
import json
import os
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

PERMS = list(itertools.permutations(range(4)))


def inverse(p):
    q = [0] * 4
    for i, j in enumerate(p):
        q[j] = i
    return tuple(q)


def compose(p, q):
    return tuple(p[q[i]] for i in range(4))


def cycles(p):
    seen, out = set(), []
    for i in range(4):
        if i not in seen:
            c, j = [], i
            while j not in seen:
                seen.add(j)
                c.append(j)
                j = p[j]
            out.append(c)
    return out


def cycle_type(p):
    return tuple(sorted((len(c) for c in cycles(p)), reverse=True))


# characters of S_4 on the classes 1111, 211, 22, 31, 4 and dimensions s_lambda(1^4)
CLASSES = [(1, 1, 1, 1), (2, 1, 1), (2, 2), (3, 1), (4,)]
CHARS = {
    "4": ([1, 1, 1, 1, 1], 35),
    "31": ([3, 1, -1, 0, -1], 45),
    "22": ([2, 0, 2, -1, 0], 20),
    "211": ([3, -1, -1, 0, 1], 15),
    "1111": ([1, -1, 1, 1, -1], 1),
}


def weingarten(p):
    k = CLASSES.index(cycle_type(p))
    return sum(Fr(ch[0] ** 2 * ch[k], dim) for ch, dim in CHARS.values()) / Fr(24 ** 2)


# one-qubit Paulis, index 0 = identity; a two-qubit string (x, y) has index 4x + y
S = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
P = [np.kron(S[x], S[y]) for x in range(4) for y in range(4)]
P = np.array(P, dtype=complex)

# tr(P_a1 ... P_ak) for k = 1..4
M1 = P
M2 = np.einsum("aij,bjk->abik", P, P)
TR = {1: np.einsum("aii->a", M1), 2: np.einsum("abii->ab", M2)}
TR[3] = np.einsum("abij,cji->abc", M2, P)
TR[4] = np.einsum("abij,cdji->abcd", M2, M2)


def trace_tensor(perm):
    """tr((P_b1 x ... x P_b4) W_perm) as an array over (b1, b2, b3, b4)."""
    letters = "abcd"
    cyc = cycles(perm)
    spec = ",".join("".join(letters[i] for i in c) for c in cyc) + "->abcd"
    return np.einsum(spec, *[TR[len(c)] for c in cyc])


T = np.array([trace_tensor(p) for p in PERMS])           # 24 x 16^4


def check_trace_convention():
    """Compare one trace tensor entry with an explicit permutation operator on (C^4)^4."""
    rng = np.random.default_rng(1)
    dim = 4 ** 4
    for _ in range(40):
        k = rng.integers(24)
        perm = PERMS[k]
        b = rng.integers(16, size=4)
        B = P[b[0]]
        for i in b[1:]:
            B = np.kron(B, P[i])
        W = np.zeros((dim, dim))
        for idx in itertools.product(range(4), repeat=4):
            # W |v_0 v_1 v_2 v_3> has v_i in slot perm(i)
            jdx = [0] * 4
            for i in range(4):
                jdx[perm[i]] = idx[i]
            W[np.ravel_multi_index(jdx, (4,) * 4), np.ravel_multi_index(idx, (4,) * 4)] = 1
        direct = np.trace(B @ W)
        a = T[k][tuple(b)]
        a2 = T[PERMS.index(inverse(perm))][tuple(b)]
        assert abs(direct - a) < 1e-9 or abs(direct - a2) < 1e-9, (perm, b, direct, a, a2)


def moment_tensor(i, j):
    """256 * 24^2 * L times E[D_{i b1} D_{i b2} D_{j b3} D_{j b4}] as an integer array, with L returned."""
    b0 = (4 * i, 4 * i, 4 * j, 4 * j)
    X = [T[k][b0] for k in range(24)]                      # tr(X W_sigma)
    X = [complex(x) for x in X]
    for x in X:
        assert abs(x.imag) < 1e-9
    v = []
    for tau in PERMS:
        v.append(sum((weingarten(compose(tau, inverse(s))) * int(round(X[PERMS.index(s)].real))
                      for s in PERMS), Fr(0)))
    den = 1
    for x in v:
        den = den * x.denominator // np.gcd(den, x.denominator)
    num = [int(x * den) for x in v]
    acc = np.zeros((16,) * 4, dtype=complex)
    for k in range(24):
        acc += num[k] * T[k]
    assert np.abs(acc.imag).max() < 1e-6
    assert np.abs(acc.real - np.round(acc.real)).max() < 1e-6
    return np.round(acc.real).astype(np.int64), den * 256


def rational(x, den):
    return Fr(int(x), int(den))


def main():
    check_trace_convention()
    C = {k: moment_tensor(*k) for k in [(1, 1), (1, 2)]}

    left = [4 * x + y for x in (1, 2, 3) for y in range(4)]
    right = [4 * x + y for x in range(4) for y in (1, 2, 3)]
    both = [4 * x + y for x in (1, 2, 3) for y in (1, 2, 3)]
    six = {}
    for key, (c, den) in C.items():
        M = sum(c[a, a, b, b] for side in (left, right) for a in side for b in side)
        N = 0
        for x in (1, 2, 3):
            for z in (1, 2, 3):
                for y in range(4):
                    for w in range(4):
                        N += c[4 * x + y, 4 * z + y, 4 * z + w, 4 * x + w]          # left child
                        N += c[4 * y + x, 4 * y + z, 4 * w + z, 4 * w + x]          # right child
        K = sum(c[a, a, b, b] for a in both for b in both)
        six[key] = tuple(rational(t, den) for t in (M, N, K))

    (Me, Ne, Ke), (Mn, Nn, Kn) = six[(1, 1)], six[(1, 2)]
    A = [[Mn, Me - Mn], [Nn, Ne - Nn]]
    cstar = [Kn, Ke - Kn]
    print("A =", [[str(x) for x in r] for r in A])
    print("c* =", [str(x) for x in cstar])
    assert A == [[Fr(361, 280), Fr(15, 280)], [Fr(117, 280), Fr(115, 280)]]
    assert cstar == [Fr(99, 280), Fr(9, 280)]

    # the quadratic recursion for q = E F11 F11 and p = E F11 F22
    basis = ["1", "f", "g", "p", "q"]
    E = {b: np.zeros((4,) * 4, dtype=object) for b in basis}
    half = Fr(1, 2)
    for x1, x2, x3, x4 in itertools.product(range(4), repeat=4):
        key = (x1, x2, x3, x4)
        z1, z2 = (x1 == 0 and x2 == 0), (x3 == 0 and x4 == 0)
        if (x1 == 0) != (x2 == 0) or (x3 == 0) != (x4 == 0):
            continue
        if z1 and z2:
            E["1"][key] += 1
        elif z1:
            E["g"][key] += int(x3 == x4)
        elif z2:
            E["f"][key] += int(x1 == x2)
        else:
            dd = int(x1 == x2) * int(x3 == x4)
            ex = int(x1 == x3) * int(x2 == x4) + int(x1 == x4) * int(x2 == x3)
            E["p"][key] += dd - half * ex
            E["q"][key] += half * ex
    E2 = {b: (np.array(E[b] * 2, dtype=float)).round().astype(np.int64) for b in basis}

    polys = {}
    for name, key in (("P1", (1, 1)), ("P2", (1, 2))):
        c, den = C[key]
        t = c.reshape((4, 4) * 4)                        # x1 y1 x2 y2 x3 y3 x4 y4
        t = t.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(256, 256)
        poly = {}
        for a in basis:
            for b in basis:
                val = int(E2[a].reshape(256) @ t @ E2[b].reshape(256))
                if val:
                    mono = "*".join(sorted(m for m in (a, b) if m != "1")) or "1"
                    poly[mono] = poly.get(mono, Fr(0)) + Fr(val, 4 * den)
        polys[name] = {k: v for k, v in poly.items() if v}
        print(name, {k: str(v) for k, v in sorted(polys[name].items())})

    def paper(d, div):
        return {k: Fr(v, div) for k, v in d.items() if v}

    want1 = paper({"q": 20, "f*g": 6, "f*p": 30, "g*p": 30, "q*q": 51, "p*q": -6, "p*p": 9}, 140)
    want2 = paper({"q": 15, "p": 35, "f*g": 36, "f*q": 21, "g*q": 21, "f*p": 117, "g*p": 117,
                   "q*q": 12, "p*q": 153, "p*p": 33}, 560)
    assert polys["P1"] == want1, (polys["P1"], want1)
    assert polys["P2"] == want2, (polys["P2"], want2)
    assert sum(want1.values()) == 1 and sum(want2.values()) == 1

    # variance budget, a = 3/5
    a = Fr(3, 5)
    R = [[1 + 2 * a - A[0][0], -A[0][1]], [-A[1][0], 1 + 2 * a - A[1][1]]]
    det = R[0][0] * R[1][1] - R[0][1] * R[1][0]
    v = [(R[1][1] - R[0][1]) / det, (R[0][0] - R[1][0]) / det]          # R^{-1} (1,1)
    varM = cstar[0] * v[0] + cstar[1] * v[1]
    print("R^-1 iota =", [str(x) for x in v], " Var M =", varM)
    assert v == [Fr(86, 75), Fr(62, 75)] and varM == Fr(54, 125)

    # second derivative of (P1, P2) at z = w = 0
    lam = 1 / (1 + 2 * a)

    def mixed(poly):
        """coefficients (m_q, m_p, const) of d_z d_w P at 0, using f = g = q = p = 1 and first derivatives -1."""
        val = {"f": 1, "g": 1, "p": 1, "q": 1}
        dz = {"f": -1, "g": 0, "p": -1, "q": -1}
        dw = {"f": 0, "g": -1, "p": -1, "q": -1}
        cq = cp = const = Fr(0)
        for mono, k in poly.items():
            f = mono.split("*")
            if len(f) == 1:
                cq += k if f[0] == "q" else 0
                cp += k if f[0] == "p" else 0
                continue
            u, w = f
            const += k * (dz[u] * dw[w] + dw[u] * dz[w])
            cq += k * ((u == "q") * val[w] + (w == "q") * val[u])
            cp += k * ((u == "p") * val[w] + (w == "p") * val[u])
        return cq, cp, const

    rows = [mixed(want1), mixed(want2)]
    M = [[1 - lam * rows[0][0], -lam * rows[0][1]], [-lam * rows[1][0], 1 - lam * rows[1][1]]]
    rhs = [lam * rows[0][2], lam * rows[1][2]]
    d = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    m = [(M[1][1] * rhs[0] - M[0][1] * rhs[1]) / d, (M[0][0] * rhs[1] - M[1][0] * rhs[0]) / d]
    print("(E F11'F11', E F11'F22') =", [str(x) for x in m])
    # E M^2 = Var M + 1
    assert m[0] == 1 + varM

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "exact.json"), "w", encoding="utf-8") as fh:
        json.dump({"A": [[str(x) for x in r] for r in A], "cstar": [str(x) for x in cstar],
                   "P1": {k: str(v) for k, v in sorted(polys["P1"].items())},
                   "P2": {k: str(v) for k, v in sorted(polys["P2"].items())},
                   "var_M": str(varM), "mixed": [str(x) for x in m]}, fh, indent=1)
    print("all checks passed")


if __name__ == "__main__":
    main()
