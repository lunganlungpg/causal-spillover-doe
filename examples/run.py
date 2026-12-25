"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import spillover as S

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])
STEPS = 500 if QUICK else 60_000
R = C = 12
BLOCKS = np.kron(np.array([[0, 1], [2, 3]]), np.ones((6, 6), int)).ravel()
SETTINGS = {
    "independent errors": {},
    "smooth field, 4 blocks": dict(rho=0.7, nugget=0.3, blocks=BLOCKS),
}


def compare(v=4):
    """Example 1: the same 144 plots used in different ways."""
    rows, layouts = [], {}
    for setting, kw in SETTINGS.items():
        rng = np.random.default_rng(1)
        f = S.Field(R, C, **kw)
        rnd = [S.precision(S.random_layout(f, v, rng), f, v) for _ in range(200)]
        entry = {"random layout": {k: float(np.mean([p[k] for p in rnd])) for k in rnd[0]}}
        share = {"random layout": 0.25}
        for name, w in (
            ("optimised for direct effects", (1, 0, 0)),
            ("optimised for direct and spillover", (1, 1, 0)),
            ("optimised for total effects", (0, 0, 1)),
        ):
            d = S.anneal(f, v, w, STEPS, rng)
            entry[name], share[name] = S.precision(d, f, v), S.self_neighbours(d, f)
            layouts[setting, name] = d
        for name, e in entry.items():
            rows.append(
                dict(errors=setting, layout=name, harvested=144, **e, same_neighbours=share[name])
            )
        for gross, border in ((3, 1), (4, 1), (6, 1)):
            values = []
            for _ in range(200):
                d, keep = S.guarded_layout(R, C, gross, v, rng, border)
                values.append(S.guarded_precision(d, S.Field(R, C, harvested=keep, **kw), v))
            ok = [x for x in values if np.isfinite(x)]
            rows.append(dict(errors=setting, layout=f"guarded, {gross} x {gross} plots", harvested=int(keep.sum()),
                             direct="", spillover="", total=float(np.mean(ok)) if ok else "not estimable", same_neighbours=""))  # fmt: skip
    fs.table("same_land", rows, 3)
    return layouts


def ignoring():
    """Example 2: the error made by ignoring spillover, for spillover SD 0.25."""
    v, f, rng = 4, S.Field(R, C), np.random.default_rng(2)
    rows = []
    both = S.anneal(f, v, (1, 1, 0), STEPS, rng)
    for name, ds in (
        ("random layouts", [S.random_layout(f, v, rng) for _ in range(300)]),
        ("optimised for direct and spillover", [both]),
        ("each treatment in one corner", [BLOCKS]),
    ):
        e = []
        for d in ds:
            for _ in range(10 if QUICK else 60):
                delta = 0.25 * rng.normal(size=v)
                b = S.bias_if_ignored(d, f, v, delta)
                e.append(np.mean([(b[i] - b[j]) ** 2 for i in range(v) for j in range(i)]))
        rows.append(dict(layout=name, rms_error_of_a_comparison=float(np.sqrt(np.mean(e))),
                         standard_error_from_noise=float(np.sqrt(np.mean([S.precision(d, f, v)["direct"] for d in ds])))))  # fmt: skip
    fs.table("ignoring", rows, 3)


def tradeoff():
    """Example 3: from direct to total effects."""
    v, rows = 4, []
    for setting, kw in SETTINGS.items():
        f, rng = S.Field(R, C, **kw), np.random.default_rng(3)
        for share in [0, 1] if QUICK else [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1]:
            best = min((S.anneal(f, v, (1 - share, 0, share), STEPS, rng) for _ in range(1 if QUICK else 2)),
                       key=lambda d, share=share: S.objective(d, f, v, (1 - share, 0, share)))  # fmt: skip
            p = S.precision(best, f, v)
            rows.append(dict(errors=setting, weight_total=share, direct=p["direct"], total=p["total"],
                             same_neighbours=S.self_neighbours(best, f)))  # fmt: skip
    fs.table("tradeoff", rows, 3)
    return rows


if __name__ == "__main__":
    layouts = compare()
    ignoring()
    rows = tradeoff()
    fig, ax = fs.plt.subplots(1, 3, figsize=(11.5, 3.7), width_ratios=[1, 1, 1.15])
    letters = np.array(list("ABCD"))
    for a, name, title in (
        (ax[0], "optimised for direct and spillover", "For direct and spillover effects"),
        (ax[1], "optimised for total effects", "For total effects"),
    ):
        d = layouts["smooth field, 4 blocks", name].reshape(R, C)
        fs.layout(a, letters[d], title, np.array([0.0, 0.2, 0.45, 0.75])[d], size=8)
    for setting, color in zip(SETTINGS, (fs.BLUE, fs.ORANGE)):
        q = [r for r in rows if r["errors"] == setting]
        ax[2].plot(
            [r["direct"] for r in q],
            [r["total"] for r in q],
            "o-",
            color=color,
            ms=5,
            label=setting,
        )
    ax[2].set(
        xlabel="variance of a direct comparison",
        ylabel="variance of a total comparison",
        xlim=(0, None),
        ylim=(0, None),
    )
    ax[2].legend()
    fs.save(fig, "layouts")
