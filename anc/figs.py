"""Draws the figures of the paper from out/*.json into ../figures/ and prints the table."""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

BLUE, RED, GREEN, GREY, GOLD = "#0072B2", "#D55E00", "#009E73", "#777777", "#E69F00"
META = {"CreationDate": None}


def load(name):
    with open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), metadata=META)
    plt.close(fig)


def fig_density():
    d = load("density")
    x = np.array(d["x"])
    keep = x >= 0.1
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    ax = axes[0]
    for k, col in enumerate((BLUE, RED, GREEN, GOLD)):
        ax.plot(x[keep], np.array(d["density"][k])[keep], color=col, label="circuit %d" % (k + 1))
    ax.plot(x[keep], np.exp(-x[keep]), color="black", ls="--", lw=0.9, label=r"average $e^{-x}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel("density")
    ax.set_xlim(0, 4)
    ax.set_ylim(0)
    ax.legend()
    ax = axes[1]
    for k, col in ((0, BLUE), (1, RED)):
        ax.plot(x[keep], np.array(d["density"][k])[keep], color=col, label=r"circuit %d, $r=9$" % (k + 1))
        ax.plot(x[keep], np.array(d["earlier"][k])[keep], color=col, ls=":", label=r"circuit %d, $r=7$" % (k + 1))
    ax.set_xlabel(r"$x$")
    ax.set_xlim(0, 4)
    ax.set_ylim(0)
    ax.legend()
    fig.tight_layout()
    save(fig, "density")


def samples():
    fr, pw = [], []
    for path in sorted(glob.glob(os.path.join(RES, "mc_*.json"))):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        fr += m["fractions"]
        pw += m["power"]
    return np.array(fr), np.array(pw)


def fig_profile():
    o = load("ode")
    s = np.array(o["s"])
    fr, _ = samples()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    ax = axes[0]
    mean = np.array(o["mean"])
    sd = np.sqrt(np.array(o["limit_between"]))
    ax.fill_between(s, mean - sd, mean + sd, color=BLUE, alpha=0.18, lw=0, label="mean $\\pm$ s.d.")
    for row in fr[:25]:
        ax.plot(s, row, color=GREY, lw=0.45, alpha=0.8)
    ax.plot([], [], color=GREY, lw=0.45, label="single circuits")
    ax.plot(s, mean, color=BLUE, lw=1.5, label="mean")
    ax.axhline(0.75, color="black", lw=0.6, ls=":")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"weight fraction $m_s$")
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper left", fontsize=7)
    ax = axes[1]
    within = np.array(o["total"]) - np.array(o["limit_between"])
    ax.plot(s, within, color=GOLD, label="within a circuit")
    ax.plot(s, o["limit_between"], color=BLUE, label="between circuits")
    ax.plot(s, o["limit_schedule"], color=GREEN, ls="--", label="between schedules")
    ax.plot(s, o["r7_between"], color=RED, lw=0.8, label=r"between, age $7$")
    ax.plot(s[::5], fr.var(axis=0, ddof=1)[::5], "o", ms=3, mfc="none", color=RED,
            label="%d sampled circuits" % len(fr))
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("variance")
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 0.034)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "profile")


def fig_power():
    o = load("ode")
    u = np.array(o["u"])
    q = np.array(o["power"])
    _, pw = samples()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    ax = axes[0]
    sel = u <= 100
    ax.loglog(u[sel], q[sel], color=BLUE, label=r"$\mathbb{E}|\widehat{\nu}(u)|^2$")
    ax.loglog(o["u_mc"], o["power_r7"], color=RED, lw=0.8, label="age $7$")
    mean = pw.mean(axis=0)
    err = 2 * pw.std(axis=0, ddof=1) / math.sqrt(len(pw))
    ax.errorbar(o["u_mc"][::2], mean[::2], yerr=err[::2], fmt="o", ms=3, mfc="none", color=RED,
                elinewidth=0.6, label="sampled circuits")
    ax.loglog(u[sel], 1 / (1 + u[sel] ** 2), color="black", ls="--", lw=0.9,
              label=r"$|\mathbb{E}\,\widehat{\nu}(u)|^2$")
    ax.set_xlabel(r"$u$")
    ax.set_ylim(5e-5, 1.5)
    ax.set_xlim(0.1, 100)
    ax.legend()
    ax = axes[1]
    ax.semilogx(u[u >= 1], q[u >= 1] * u[u >= 1] ** (10 / 7), color=BLUE)
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$u^{10/7}\,\mathbb{E}|\widehat{\nu}(u)|^2$")
    ax.set_xlim(1, 1e6)
    ax.set_ylim(0, 1.6)
    fig.tight_layout()
    save(fig, "power")


def fig_cone():
    """Sampled circuits: first moment M_r against the light cone amplitude W_r = N(r) e^-r."""
    amp, first = [], []
    for path in sorted(glob.glob(os.path.join(RES, "clocks_*.json"))):
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        amp += c["amplitude"]
        first += c["first_moment"]
    amp, first = np.array(amp), np.array(first)
    a = 0.6
    law = lambda w: w ** a / math.gamma(1 + a)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    ax = axes[0]
    ax.loglog(amp, first, "o", ms=2.6, mfc="none", mew=0.6, color=GREY, label="single circuits")
    w = np.logspace(math.log10(amp.min()), math.log10(amp.max()), 200)
    ax.loglog(w, law(w), color=BLUE, label=r"$W^{a}/\Gamma(1+a)$")
    ax.set_xlabel(r"$N(r)e^{-r}$")
    ax.set_ylabel(r"$M_r$")
    ax.legend(loc="upper left")
    ax = axes[1]
    ratio = first / law(amp)
    for data, col, lab in ((first, GREY, r"$M_r$"), (ratio, BLUE, r"$M_r\,\Gamma(1+a)/W_r^{a}$")):
        v = np.sort(data)
        ax.step(v, (np.arange(len(v)) + 1) / len(v), where="post", color=col, label=lab)
    ax.set_xlabel("value")
    ax.set_ylabel("fraction of circuits")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "cone")
    print("circuits %d; var M %.4f, var M/W^a ratio %.4f, corr(M, law(W)) %.3f, mean ratio %.4f" % (
        len(amp), first.var(ddof=1), ratio.var(ddof=1), np.corrcoef(first, law(amp))[0, 1], ratio.mean()))


def fig_ages():
    d = load("ages")
    s = np.array(d["s"])
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
    for k, ax in enumerate(axes):
        for r, col, ls in zip(d["ages"], (GREY, GOLD, RED, BLUE), ("-.", ":", "--", "-")):
            i = d["ages"].index(r)
            ax.plot(s, d["curves"][k][i], color=col, ls=ls, label=r"$r=%d$" % r)
        ax.set_xlabel(r"$s$")
        ax.set_title("circuit %d" % (k + 1), fontsize=9)
        ax.set_xlim(-3, 3)
        ax.set_ylim(0, 0.75)
    axes[0].set_ylabel(r"weight fraction $m_s$")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "ages")
    for k in range(2):
        c = np.array(d["curves"][k])
        print("circuit %d: sup distance to age 9 at ages 3, 5, 7: %s" % (
            k + 1, np.abs(c[:3] - c[3]).max(axis=1).round(4).tolist()))


def table():
    o = load("ode")
    s = np.array(o["s"])
    for v in (-2.0, -1.0, 0.0, 1.0, 2.0):
        i = int(np.argmin(np.abs(s - v)))
        between = o["limit_between"][i]
        print("s=%+.0f mean %.6f between %.6f schedule %.6f within %.6f" % (
            v, o["mean"][i], between, o["limit_schedule"][i], o["total"][i] - between))
    fr, pw = samples()
    i = int(np.argmin(np.abs(s)))
    var = fr[:, i].var(ddof=1)
    se = math.sqrt((((fr[:, i] - fr[:, i].mean()) ** 2 - var) ** 2).mean() / len(fr))
    print("sampled: %d circuits, s=0 mean %.4f (se %.4f), variance %.5f (se %.5f); age-7 equation %.5f" % (
        len(fr), fr[:, i].mean(), math.sqrt(var / len(fr)), var, se, o["r7_between"][i]))
    mean = pw.mean(axis=0)
    err = pw.std(axis=0, ddof=1) / math.sqrt(len(pw))
    z = (mean - np.array(o["power_r7"])) / err
    print("Fourier power against age-7 equation, standard errors: min %.2f max %.2f" % (z.min(), z.max()))


if __name__ == "__main__":
    fig_density()
    fig_profile()
    fig_power()
    fig_cone()
    fig_ages()
    table()
