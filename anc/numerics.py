"""Numerics for the figures and the table.

The matrix transform F_r(z) of one marked tree is computed exactly: with
s = 1/(1 + exp(-a r) z) a leaf is s times the identity, and an internal node is
D^T (F~_left x F~_right) D, where F~ = 1 + F and D comes from its Haar gate.

    python numerics.py density       out/density.json   (a few circuits)
    python numerics.py mc 0          out/mc_0.json      (40 circuits, seed 0)
    python numerics.py mc 1          out/mc_1.json, and so on up to seed 9
    python numerics.py clocks 0      out/clocks_0.json  (cone amplitude and first moment of the same
                                                         trees as mc 0; seeds 0 to 9)
    python numerics.py ages          out/ages.json      (two trees read at several ages)
    python numerics.py ode           out/ode.json       (deterministic equations)

Seeds are fixed below. Each command takes under two minutes on a laptop.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

A = 0.6                                  # growth rate a = 3/5
SIG = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
PAULI = np.array([np.kron(SIG[x], SIG[y]) for x in range(4) for y in range(4)])
INPUT = PAULI[[4, 8, 12]]                # sigma_i x identity, i = 1, 2, 3

VGRID = np.arange(-22.0, 9.01, 0.2)      # log z grid for Laplace integrals
SGRID = np.linspace(-3.0, 3.0, 61)       # window offsets
UMC = np.logspace(-0.5, 2.0, 21)         # Fourier frequencies for the sampled circuits


def haar_matrix(rng):
    """D[x, y, i] = tr((sigma_x x sigma_y) U (sigma_i x 1) U^dag) / 4 for one Haar U in U(4)."""
    z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / math.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    u = q * (d / np.abs(d))
    img = u @ INPUT @ u.conj().T
    return (np.einsum("bkl,ilk->bi", PAULI, img).real / 4).reshape(4, 4, 3)


def grow(rng, rmax):
    """A marked tree up to age rmax: None for no split, else (waiting time, D, left, right)."""
    w = rng.exponential()
    if w >= rmax:
        return None
    return (w, haar_matrix(rng), grow(rng, rmax - w), grow(rng, rmax - w))


def transform(node, r, leaf):
    """F_r as an array (n, 3, 3); leaf is the (n, 4, 4) array diag(1, s, s, s)."""
    if node is None or node[0] >= r:
        return None
    w, d, left, right = node
    fl = transform(left, r - w, leaf)
    fr = transform(right, r - w, leaf)
    n = leaf.shape[0]
    bl, br = leaf, leaf
    if fl is not None:
        bl = leaf.copy()
        bl[:, 1:, 1:] = fl
    if fr is not None:
        br = leaf.copy()
        br[:, 1:, 1:] = fr
    # sum_{x' y'} bl[x x'] br[y y'] d[x' y' j]
    t = (bl @ d.reshape(4, 12)).reshape(n, 4, 4, 3)          # (n, x, y', j)
    t = br[:, None] @ t                                      # (n, x, y, j)
    f = d.reshape(16, 3).T @ t.reshape(n, 16, 3)
    f[np.abs(f) < 1e-60] = 0                                 # keep underflow out of the products
    return f


def circuit_values(node, r, z):
    """F_r(z)[0, 0] for an array of complex arguments z."""
    s = 1.0 / (1.0 + math.exp(-A * r) * z)
    leaf = np.zeros((len(z), 4, 4), dtype=s.dtype)
    leaf[:, 0, 0] = 1
    for k in (1, 2, 3):
        leaf[:, k, k] = s
    f = transform(node, r, leaf)
    return s if f is None else f[:, 0, 0]


def mean_fraction(vals):
    """m_s = 3/4 (1 - int exp(-x) L(d_s x) dx) from L on the grid z = exp(VGRID)."""
    z = np.exp(VGRID)
    out = []
    for s in SGRID:
        d = 4 * math.exp(s) / 3
        g = np.exp(-z / d) * vals * z / d
        integral = np.sum((g[1:] + g[:-1]) * np.diff(VGRID)) / 2 + math.exp(-22.0) / d
        out.append(0.75 * (1 - integral))
    return out


def density():
    r, h, du, umax = 9.0, 0.035, 0.18, 150.0
    u = np.arange(0.0, umax, du)
    x = np.linspace(0.0, 4.0, 401)
    window = np.exp(-(h * u) ** 2 / 2)
    window[0] *= 0.5
    kernel = np.cos(np.outer(x, u)), np.sin(np.outer(x, u))

    def invert(vals):
        v = vals * window
        return (du / math.pi * (kernel[0] @ v.real + kernel[1] @ v.imag)).tolist()

    out = {"r": r, "h": h, "x": x.tolist(), "seeds": [], "density": [], "leaves": [],
           "earlier": [], "average": invert(1 / (1 - 1j * u))}
    # four circuits, seeds 11..14
    for seed in (11, 12, 13, 14):
        rng = np.random.default_rng(seed)
        tree = grow(rng, r)
        out["seeds"].append(seed)
        out["density"].append(invert(circuit_values(tree, r, -1j * u)))
        out["earlier"].append(invert(circuit_values(tree, r - 2, -1j * u)))
        out["leaves"].append(count(tree, r))
        print("seed", seed, "sites", out["leaves"][-1], flush=True)
    with open(os.path.join(OUT, "density.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def count(node, r):
    if node is None or node[0] >= r:
        return 1
    return count(node[2], r - node[0]) + count(node[3], r - node[0])


def mc(seed, circuits=40, r=7.0):
    rng = np.random.default_rng(1000 + seed)
    z = np.concatenate([np.exp(VGRID).astype(complex), -1j * UMC])
    n = len(VGRID)
    fractions, power = [], []
    for k in range(circuits):
        vals = circuit_values(grow(rng, r), r, z)
        fractions.append(mean_fraction(vals[:n].real))
        power.append((np.abs(vals[n:]) ** 2).tolist())
        if k % 20 == 19:
            print("circuits", k + 1, flush=True)
    with open(os.path.join(OUT, "mc_%d.json" % seed), "w", encoding="utf-8") as fh:
        json.dump({"r": r, "seed": 1000 + seed, "s": SGRID.tolist(), "u": UMC.tolist(),
                   "fractions": fractions, "power": power}, fh)


def clocks(seed, r=7.0):
    """For the trees of the sampled circuits (same seeds): N(r)/e^r and M_r = int x nu_r(dx)."""
    z0 = 1e-6
    amp, first = [], []
    rng = np.random.default_rng(1000 + seed)
    for _ in range(40):
        tree = grow(rng, r)
        amp.append(count(tree, r) * math.exp(-r))
        val = circuit_values(tree, r, np.array([z0 + 0j]))[0].real
        first.append((1 - val) / z0)
    with open(os.path.join(OUT, "clocks_%d.json" % seed), "w", encoding="utf-8") as fh:
        json.dump({"r": r, "amplitude": amp, "first_moment": first}, fh)


def ages():
    """The curve m_s of two marked trees (seeds 11, 12) read at ages 3, 5, 7, 9."""
    z = np.exp(VGRID).astype(complex)
    out = {"s": SGRID.tolist(), "ages": [3, 5, 7, 9], "curves": []}
    for seed in (11, 12):
        tree = grow(np.random.default_rng(seed), 9.0)
        out["curves"].append([mean_fraction(circuit_values(tree, r, z).real) for r in out["ages"]])
    with open(os.path.join(OUT, "ages.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def p1p2(f, g, q, p):
    fg, s = f * g, f + g
    p1 = (20 * q + 6 * fg + 30 * s * p + 51 * q * q - 6 * q * p + 9 * p * p) / 140
    p2 = (15 * q + 35 * p + 36 * fg + s * (21 * q + 117 * p) + 12 * q * q + 153 * q * p + 33 * p * p) / 560
    return p1, p2


def solve(z, w, age, dt=0.04):
    """(q, p, h) at (z, w): dY/dt = P(Y) - Y along (e^{at} z, e^{at} w), started at t = -age."""
    steps = int(math.ceil(age / dt))
    dt = age / steps

    def fg(t):
        e = math.exp(A * t)
        return 1 / (1 + e * z), 1 / (1 + e * w)

    def rhs(t, y):
        f, g = fg(t)
        q, p, h = y
        p1, p2 = p1p2(f, g, q, p)
        p0 = 2 * (h + f * g) / 25 + 6 * (f + g) * h / 25 + 9 * h * h / 25
        return np.array([p1 - q, p2 - p, p0 - h])

    f, g = fg(-age)
    y = np.array([f * g, f * g, f * g])
    t = -age
    for _ in range(steps):
        k1 = rhs(t, y)
        k2 = rhs(t + dt / 2, y + dt / 2 * k1)
        k3 = rhs(t + dt / 2, y + dt / 2 * k2)
        k4 = rhs(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return y


def profile(y_grid, z):
    """E[m_s m_t] data: the double integral of y(d x, d y) against exp(-x-y), s = t."""
    wts = np.full(len(VGRID), 0.2)
    wts[0] = wts[-1] = 0.1
    out = []
    for s in SGRID:
        d = 4 * math.exp(s) / 3
        k = np.exp(-z / d) * z / d * wts
        k[0] += math.exp(-22.0) / d
        out.append(k @ y_grid @ k)
    return np.array(out)


def single(vals, z):
    wts = np.full(len(VGRID), 0.2)
    wts[0] = wts[-1] = 0.1
    out = []
    for s in SGRID:
        d = 4 * math.exp(s) / 3
        k = np.exp(-z / d) * z / d * wts
        k[0] += math.exp(-22.0) / d
        out.append(k @ vals)
    return np.array(out)


def ode():
    z = np.exp(VGRID)
    zz, ww = np.meshgrid(z, z, indexing="ij")
    res = {"s": SGRID.tolist()}
    mean_l = single(1 / (1 + z), z)                      # int e^-x f(d x) dx
    res["mean"] = (0.75 * (1 - mean_l)).tolist()
    ff = np.outer(1 / (1 + z), 1 / (1 + z))
    for name, age in (("limit", 36.0), ("r7", 7.0)):
        q, p, h = solve(zz, ww, age)
        res[name + "_between"] = (9 / 16 * profile(q - ff, z)).tolist()
        res[name + "_schedule"] = (9 / 16 * profile(h - ff, z)).tolist()
        print(name, flush=True)
    total = 1 / (1 + zz + ww)                            # one sample used twice
    res["total"] = (9 / 16 * profile(total - ff, z)).tolist()

    # Fourier power: z = -iu, w = iu
    u = np.logspace(-1, 6, 141)
    q, p, h = solve(-1j * u, 1j * u, 48.0, dt=0.02)
    res["u"] = u.tolist()
    res["power"] = q.real.tolist()
    res["power_imag_max"] = float(np.abs(q.imag).max())
    q7 = solve(-1j * UMC, 1j * UMC, 7.0, dt=0.02)[0]
    res["u_mc"] = UMC.tolist()
    res["power_r7"] = q7.real.tolist()
    i0 = int(np.argmin(np.abs(SGRID)))
    res["at_zero"] = {"mean": res["mean"][i0], "between": res["limit_between"][i0],
                      "schedule": res["limit_schedule"][i0],
                      "within": res["total"][i0] - res["limit_between"][i0],
                      "total": res["total"][i0]}
    print(res["at_zero"])
    print("u^(10/7) q at u = 1e4, 1e5, 1e6:",
          [float(res["power"][i] * u[i] ** (10 / 7)) for i in (100, 120, 140)])
    with open(os.path.join(OUT, "ode.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "density":
        density()
    elif what == "mc":
        mc(int(sys.argv[2]))
    elif what == "clocks":
        clocks(int(sys.argv[2]))
    elif what == "ages":
        ages()
    else:
        ode()
