"""One-step diagnostic outside the manuscript. Uses the archived PF replay only."""

import numpy as np
from course_plot_styles import GRID, NAVY, POSITION


def render(trace, guard_errors, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    steps = np.arange(38, 44)
    rows = [trace[i - 1] for i in steps]
    assert [r["step"] for r in rows] == list(steps)
    p, q = rows[2:4]
    assert p["true_x_m"] == q["true_x_m"] and np.isclose(
        p["true_y_m"] - q["true_y_m"], 0.25
    )
    assert q["resample_after"] and p["resample_after"]
    old, guard, gray = (POSITION[s].color for s in ("old", "guard", "matched"))
    fig = plt.figure(figsize=(10.9, 3.65), facecolor="white")

    def label(x, y, s, color=NAVY, sz=10, **kw):
        fig.text(x, y, s, color=color, fontsize=sz, ha="left", va="center", **kw)

    label(0.025, 0.932, "错位隔墙    /    第 41 步的功率更新", sz=14, weight="bold")
    label(
        0.707, 0.932, "2.4 GHz    ·    三个 AP    ·    1 600 个粒子", sz=9.2, color=gray
    )
    for x, letter, title in [
        (0.025, "a", "右侧粒子权重占比"),
        (0.34, "b", "功率 PF 的横向位置估计"),
        (0.676, "c", "第 41 步单次更新的位置误差"),
    ]:
        label(x, 0.814, letter, sz=12, weight="bold")
        label(x + 0.025, 0.814, title, sz=10, weight="bold")
    a = fig.add_axes([0.074, 0.268, 0.206, 0.405])
    b = fig.add_axes([0.39, 0.268, 0.216, 0.405])
    c = fig.add_axes([0.753, 0.268, 0.181, 0.405])
    for ax in [a, b, c]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#ACC0CE")
        ax.tick_params(labelsize=8.5, colors=gray, length=2)
        ax.grid(axis="x" if ax is c else "y", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
    for ax in [a, b]:
        ax.axvspan(40.84, 41.16, color=old, alpha=0.095, lw=0)
        ax.set(xlim=(37.8, 43.2), xticks=steps)
        ax.set_xlabel("更新步数", labelpad=3, fontsize=9)
    prior, post = [
        np.array([r[k] for r in rows])
        for k in ("prior_mass_x_gt11", "post_mass_x_gt11")
    ]
    a.set(ylim=(-0.04, 1.03), yticks=np.arange(0, 1.1, 0.25))
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.vlines(steps, prior, post, color=old, lw=1.3)
    a.scatter(steps, prior, facecolor="white", edgecolor=old, s=21, lw=1.0, zorder=3)
    a.scatter(steps, post, color=old, s=19, zorder=4)
    for val, dx, dy in [(prior[3], 6, -3), (post[3], -7, 0)]:
        a.annotate(
            f"{val:.1%}",
            (41, val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="center",
            color=old,
            weight="bold",
            fontsize=8.4,
        )
    label(
        0.027,
        0.071,
        "右侧取 x > 11 m。空心为更新前，实心为更新后。",
        sz=8.15,
        color=gray,
    )
    b.set(ylim=(9.78, 11.64), yticks=[10, 10.5, 11, 11.5])
    b.set_ylabel("横坐标 (m)", fontsize=8.7, labelpad=2)
    b.axhline(q["true_x_m"], color=NAVY, lw=1.05)
    b.text(
        37.98, 11.42, f"真值 {q['true_x_m']:.3f}", color=NAVY, fontsize=8.1, va="bottom"
    )
    b.plot(
        steps,
        [r["posterior_x_m"] for r in rows],
        color=old,
        marker="o",
        ms=4.2,
        lw=1.5,
        mec="white",
        mew=0.55,
    )
    b.scatter(
        41, q["prior_x_m"], facecolor="white", edgecolor=old, s=21, lw=1, zorder=4
    )
    for key, dx, dy, ha in [
        ("prior_x_m", 6, 0, "left"),
        ("posterior_x_m", -5, -1, "right"),
    ]:
        b.annotate(
            f"{q[key]:.3f}",
            (41, q[key]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.4,
            weight="bold",
            color=old,
        )
    label(
        0.34,
        0.071,
        f"第 41 步横向修正 {q['posterior_x_m'] - q['prior_x_m']:.3f} m，真值横坐标不变。",
        sz=8.15,
        color=gray,
    )
    labels = ["三个 AP", "去掉 AP 1", "去掉 AP 2", "去掉 AP 3", "联合修正"]
    values = [
        q["error_m"],
        *(q[f"omit_ap{i}_error_m"] for i in (1, 2, 3)),
        guard_errors[1],
    ]
    y = np.array([4.5, 3.5, 2.5, 1.5, 0])
    c.set(
        xlim=(0, 1.24),
        xticks=[0, 0.5, 1],
        yticks=y,
        yticklabels=labels,
        ylim=(-0.52, 5.04),
    )
    c.set_xlabel("位置误差 (m)", labelpad=3, fontsize=9)
    c.axhline(0.75, color=GRID, lw=0.8)
    c.tick_params(axis="y", length=0, labelsize=8.5)
    for j, (v, t, col) in enumerate(
        zip(values, y, [old, gray, gray, gray, guard], strict=True)
    ):
        c.hlines(t, 0, v, color=col, lw=1.55)
        c.scatter(v, t, color=col, s=21, zorder=3)
        c.text(
            v + 0.055,
            t,
            f"{v:.3f}",
            ha="left",
            va="center",
            fontsize=8.6,
            color=col,
            weight="bold",
        )
        c.get_yticklabels()[j].set_color(col)
    label(
        0.676, 0.071, "前四行共用同一批粒子。联合修正单列作参照。", sz=8.15, color=gray
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
