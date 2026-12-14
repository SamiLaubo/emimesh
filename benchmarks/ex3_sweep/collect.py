"""
Collect the ex3 timing sweep: Snakemake benchmark tsvs of every rule and point,
the jobs Slurm killed (from a sacct dump), a log-log plot of time and memory
against voxels per side n, and a fit log t = a + b log n per rule that predicts
the points not yet run.

usage (from the emimesh root, on ex3, after a stage has finished):
    sacct -u $USER -S <sweep start> --parsable2 \
        --format=JobID,JobName,Partition,State,Elapsed,Timelimit,MaxRSS \
        > results/bench_summary/sacct.txt
    python benchmarks/ex3_sweep/collect.py

Snakemake samples memory every 0.5 s for the first ~15 s of a job, then every 30 s
(BENCHMARK_INTERVAL in snakemake/benchmark.py), so max_rss is a lower bound. A job
Slurm kills (TIMEOUT, OUT_OF_MEMORY) writes no tsv at all: sacct is the record.
"""

import argparse
import importlib.util
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from emimesh.timing import parse_timings  # noqa: E402

# make_configs sits beside this file and is not part of the emimesh package
_spec = importlib.util.spec_from_file_location(
    "make_configs", Path(__file__).with_name("make_configs.py")
)
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

# n is the nominal size / dx, the Snakefile's `voxels`; nx, ny, nz the processed
# image's measured shape and n_eff = (nx ny nz)^(1/3). The two differ: a pair's box
# is the union of the two skeleton boxes capped by a size cube, and the union is
# only ~701 x 347 x 387 um, so from 600 um on the box stops being a cube. Fits and
# predictions use n_eff. ntasks is the Snakefile's size_to_ntasks(n).
COLUMNS = [
    "name",
    "size_um",
    "dx",
    "n",
    "partition",
    "ntasks",
    "nx",
    "ny",
    "nz",
    "n_eff",
    "rule",
    "s",
    "max_rss",
    "max_uss",
    "cpu_time",
    "mean_load",
]
# the tsv columns kept, by name: Snakemake 9 may add more after the classic ten.
# s and cpu_time in seconds, max_rss and max_uss in MB.
TSV_COLUMNS = ["s", "max_rss", "max_uss", "cpu_time", "mean_load"]
NAME_RE = re.compile(r"^(?:bench/)?s(\d+)_dx(\d+)_(\w+)$")
# a Slurm log: <point>-<jobid>.out, as the profile's --output={wildcards}-%j.out
LOG_RE = re.compile(r"^(s\d+_dx\d+_\w+)-(\d+)\.out$")

# the stages that carry the cost, plotted in this fixed order (categorical slots
# 1-4, validated light-mode palette); the small rules are in the CSV only
PLOT_RULES = ["downloadImageData", "processImageData", "extractSurfaces", "generateMesh"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK2, GRID = "#666666", "#d9d9d9"

# the rules whose threads follow size_to_ntasks (Snakefile: processImageData
# --nworkers, extractSurfaces ntasks, generateMesh --max_threads). Only their rows
# at the full MAX_NTASKS are fitted, so the exponent is not partly a core count.
THREADED_RULES = {"processImageData", "extractSurfaces", "generateMesh"}
MAX_NTASKS = 24
SHAPE_RE = re.compile(r"image size: \((\d+), (\d+), (\d+)\)")


def snakefile_ntasks(n):
    """The Snakefile's size_to_ntasks(voxels), voxels = max side / dx: 4 tasks at
    n = 187.5, 15 at 375, 24 from n ~ 490 on."""
    return min(MAX_NTASKS, int(1 + (n / 100) ** 2))


def parse_name(name):
    """size_um, dx, partition and n = size / dx of a sweep point's name
    (bench/s300_dx400_genoaxq, with or without bench/)."""
    m = NAME_RE.match(name)
    if m is None:
        raise ValueError(f"not a sweep point name (bench/s<size>_dx<dx>_<partition>): {name}")
    size_um, dx = int(m.group(1)), int(m.group(2))
    return {"size_um": size_um, "dx": dx, "partition": m.group(3), "n": size_um * 1000 / dx}


def _row(name, rule, tsv):
    t = pd.read_csv(tsv, sep="\t")
    if t.empty:
        return None
    r = t.iloc[0]
    p = parse_name(name)
    shape = {"nx": np.nan, "ny": np.nan, "nz": np.nan, "n_eff": np.nan}  # see attach_shapes
    return {
        "name": name,
        **p,
        "ntasks": snakefile_ntasks(p["n"]),
        **shape,
        "rule": rule,
        **{c: r[c] for c in TSV_COLUMNS},
    }


def read_downloads(cache_root):
    """downloadImageData rows from the raw cache. The rule has no {name}, so its tsv
    is attributed to the first bench/ config in the entry's origin.txt (the one that
    downloaded it); entries no sweep point used are skipped."""
    rows = []
    for tsv in sorted(Path(cache_root).glob("*/benchmark_download.tsv")):
        origin = tsv.with_name("origin.txt")
        names = origin.read_text().split() if origin.exists() else []
        bench = [n for n in names if n.startswith("bench/")]
        if bench:
            r = _row(bench[0], "downloadImageData", tsv)
            if r is not None:
                rows.append(r)
    return pd.DataFrame(rows, columns=COLUMNS)


def collect(results_root):
    """One row per (point, rule) that finished: results_root/bench/*/benchmarks/*.tsv
    plus the downloads. A point whose run failed contributes the rules that did
    finish, or nothing."""
    results_root = Path(results_root)
    rows = []
    for tsv in sorted(results_root.glob("bench/*/benchmarks/*.tsv")):
        r = _row("bench/" + tsv.parents[1].name, tsv.stem, tsv)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows, columns=COLUMNS)
    dl = read_downloads(results_root / "_raw_cache")
    if not dl.empty:
        df = dl if df.empty else pd.concat([df, dl], ignore_index=True)
    return df


def fit_rows(df, rule, column, partition="genoaxq"):
    """The rows a fit of rule's column uses: on partition, positive, with a measured
    n_eff, and for THREADED_RULES only those at MAX_NTASKS."""
    d = df[(df["rule"] == rule) & (df["partition"] == partition) & (df[column] > 0)]
    d = d[d["n_eff"].notna()]
    if rule in THREADED_RULES:
        d = d[d["ntasks"] == MAX_NTASKS]
    return d


def fit_scaling(df, rule, column, partition="genoaxq"):
    """(a, b) of log(column) = a + b log n_eff, least squares over fit_rows. b is the
    scaling exponent: 3 is cost proportional to the voxels."""
    d = fit_rows(df, rule, column, partition)
    if d["n_eff"].nunique() < 2:
        raise ValueError(
            f"fit of {rule} {column}: needs at least 2 distinct n_eff on {partition}"
            f"{f' at {MAX_NTASKS} tasks' if rule in THREADED_RULES else ''}, "
            f"has {d['n_eff'].nunique()}"
        )
    b, a = np.polyfit(np.log(d["n_eff"].astype(float)), np.log(d[column].astype(float)), 1)
    return a, b


def predicted_shape(df, point):
    """(nx, ny, nz) of a point not yet run, and where it came from. The box in nm
    does not depend on dx, so a finished point of the same size gives it: shape x
    its dx / this dx per axis. With none, the nominal size^3 cube, an upper bound."""
    same = df[(df["size_um"] == point["size_um"]) & df["nx"].notna()]
    if not same.empty:
        r = same.iloc[0]
        box_nm = np.array([r["nx"], r["ny"], r["nz"]], float) * r["dx"]
        return tuple(int(v) for v in np.maximum(1, np.round(box_nm / point["dx"]))), "measured"
    n = int(round(point["n"]))
    return (n, n, n), "nominal cube (upper bound)"


def predict(df, points):
    """Predicted s and max_rss of every point in points not yet in df, for each rule
    with a fit on both, at the point's predicted n_eff. These numbers decide whether
    stage 2 and 3 are submitted."""
    done = set(df["name"])
    fits = {}
    for rule in df["rule"].unique():
        try:
            fits[rule] = (fit_scaling(df, rule, "s"), fit_scaling(df, rule, "max_rss"))
        except ValueError:
            continue
    rows = []
    for p in points:
        if p["name"] in done:
            continue
        shape, box = predicted_shape(df, p)
        n_eff = float(np.prod(shape)) ** (1 / 3)
        for rule, ((a_s, b_s), (a_m, b_m)) in fits.items():
            rows.append(
                {
                    "name": p["name"],
                    "n": p["n"],
                    "n_eff": n_eff,
                    "box": box,
                    "rule": rule,
                    "s_pred": np.exp(a_s) * n_eff**b_s,
                    "max_rss_pred": np.exp(a_m) * n_eff**b_m,
                }
            )
    return pd.DataFrame(
        rows, columns=["name", "n", "n_eff", "box", "rule", "s_pred", "max_rss_pred"]
    )


def parse_duration(t):
    """Seconds of a Slurm time: [D-]HH:MM:SS, MM:SS or MM:SS.mmm."""
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [float(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, s = parts
    return days * 86400 + h * 3600 + m * 60 + s


def parse_mem_mb(v):
    """MB of a sacct memory value: 512000K, 183.5G, 12M, or a bare number of bytes."""
    if not isinstance(v, str) or not v:
        return np.nan
    scale = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0**2}
    if v[-1] in scale:
        return float(v[:-1]) * scale[v[-1]]
    return float(v) / 1024**2


def read_sacct(path):
    """The sweep's Slurm jobs from `sacct --parsable2 --format=JobID,JobName,
    Partition,State,Elapsed,Timelimit,MaxRSS`. The job name is the profile's
    {rule}-{wildcards}, i.e. <rule>-name=bench/<point>; state, partition and times
    come from the job's own line, MaxRSS from its <id>.batch line.

    downloadImageData has no wildcards, so its job name is "downloadImageData-" and
    names no point: it is kept with name "?" (the sweep log's FAILED line says which
    point), since a download killed at its time limit ends a point unmeasured. It
    may also be a download of another config run in the same window."""
    t = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
    jobid = t["JobID"].str.split(".", n=1).str[0]
    batch = t[t["JobID"].str.endswith(".batch")]
    rss = dict(zip(jobid[batch.index], batch["MaxRSS"]))
    rows = []
    for i, r in t[~t["JobID"].str.contains(r"\.")].iterrows():
        if r["JobName"] == "downloadImageData-":
            rule, wc = "downloadImageData", "?"
        else:
            rule, sep, wc = r["JobName"].partition("-name=")
            if not sep or not wc.startswith("bench/"):
                continue
        rows.append(
            {
                "name": wc,
                "rule": rule,
                "partition": r["Partition"],
                "state": r["State"].split()[0],  # "CANCELLED by 123" -> CANCELLED
                "elapsed_s": parse_duration(r["Elapsed"]),
                "timelimit_s": parse_duration(r["Timelimit"]) if r["Timelimit"] else np.nan,
                "max_rss_mb": parse_mem_mb(rss.get(jobid[i], "")),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["name", "rule", "partition", "state", "elapsed_s", "timelimit_s", "max_rss_mb"],
    )


def latest_logs(logs_root):
    """{point: log path} of processImageData's Slurm logs, which the ex3 profile
    writes at logs/processImageData/name=bench/<point>-<jobid>.out. A point run more
    than once keeps its highest job id, the latest run."""
    latest = {}
    for f in Path(logs_root).glob("processImageData/name=bench/*.out"):
        m = LOG_RE.match(f.name)
        if m is None:
            continue
        point, jobid = m.group(1), int(m.group(2))
        if point not in latest or jobid > latest[point][0]:
            latest[point] = (jobid, f)
    return {point: f for point, (_, f) in sorted(latest.items())}


def read_op_timings(logs_root):
    """The [timing] lines of processImageData, one per step: count_labels, resample,
    op<i>_<name>, final_relabel, write, total."""
    rows = []
    for point, f in latest_logs(logs_root).items():
        name = "bench/" + point
        for label, s in parse_timings(f.read_text(errors="replace")).items():
            rows.append({"name": name, **parse_name(name), "label": label, "s": s})
    return pd.DataFrame(rows, columns=["name", "size_um", "dx", "n", "partition", "label", "s"])


def read_shapes(logs_root):
    """The processed image's measured shape per point, from the `image size: (nx,
    ny, nz)` line processImageData prints after resampling (both paths)."""
    rows = []
    for point, f in latest_logs(logs_root).items():
        m = SHAPE_RE.findall(f.read_text(errors="replace"))
        if m:
            nx, ny, nz = (int(v) for v in m[-1])
            rows.append({"name": "bench/" + point, "nx": nx, "ny": ny, "nz": nz})
    return pd.DataFrame(rows, columns=["name", "nx", "ny", "nz"])


def attach_shapes(df, shapes):
    """df with nx, ny, nz and n_eff = (nx ny nz)^(1/3) filled in from shapes, by
    point; every rule of a point, its download included, gets the processed shape."""
    df = df.copy()
    s = shapes.set_index("name")
    for c in ("nx", "ny", "nz"):
        df[c] = df["name"].map(s[c]).astype(float)
    df["n_eff"] = (df["nx"] * df["ny"] * df["nz"]) ** (1 / 3)
    return df[COLUMNS]


def plot(df, out_png, partition="genoaxq"):
    """Wall time and max_rss against the measured n_eff (nominal n where no log gave
    the shape), log-log, one line per costly rule, every point drawn, on one
    partition. Two panels, not two y-axes."""
    d = df[df["partition"] == partition].copy()
    measured = d["n_eff"].notna().all()
    d["x"] = d["n_eff"].fillna(d["n"])
    xlabel = (
        "voxels per side n_eff = (nx ny nz)^(1/3)"
        if measured
        else "n_eff, or size / dx where unmeasured"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column, label in [
        (axes[0], "s", "wall time (s)"),
        (axes[1], "max_rss", "peak memory, max_rss (MB)"),
    ]:
        for rule, color, marker in zip(PLOT_RULES, COLORS, MARKERS):
            r = d[d["rule"] == rule].sort_values("x").set_index("x")[column]
            if r.empty:
                continue
            # distinct markers as well as hues: three of the four colours are below 3:1
            # contrast on white, and the rules can share points
            ax.plot(
                r.index, r.values, color=color, marker=marker, markersize=6, linewidth=2, label=rule
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        ax.grid(True, which="major", color=GRID, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # one legend for both panels, below them: end-of-line labels collide where rules coincide
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.text(
        0.99,
        -0.08,
        "max_rss is sampled every 30 s: a lower bound",
        ha="right",
        fontsize=7,
        color=INK2,
    )
    fig.suptitle(f"ex3 sweep on {partition}", fontsize=10)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/bench_summary")
    parser.add_argument("--sacct", default=None, help="sacct dump (default: <out>/sacct.txt)")
    parser.add_argument("--logs", default="logs", help="Slurm logs, for processImageData's steps")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = attach_shapes(collect(args.results), read_shapes(args.logs))
    df.to_csv(out / "benchmark.csv", index=False)
    print(f"{len(df)} rule runs from {df['name'].nunique()} points -> {out / 'benchmark.csv'}")
    print(
        "note: max_rss is sampled every 30 s after the first seconds, a lower bound; "
        "sacct MaxRSS is the cross-check"
    )
    unmeasured = sorted(df.loc[df["n_eff"].isna(), "name"].unique())
    if unmeasured:
        print(
            f"no `image size:` line in {args.logs}/processImageData/name=bench/ for "
            f"{', '.join(unmeasured)}: left out of the fits"
        )

    if not df.empty:
        plot(df, out / "scaling.png")
        print(f"plot -> {out / 'scaling.png'}")
        print(
            f"\nfitted exponent b (t ~ n_eff^b) on genoaxq; processImageData, extractSurfaces "
            f"and generateMesh at {MAX_NTASKS} tasks only:"
        )
        for rule in sorted(df["rule"].unique()):
            try:
                _, b_s = fit_scaling(df, rule, "s")
                _, b_m = fit_scaling(df, rule, "max_rss")
                x = fit_rows(df, rule, "s")["n_eff"]
                # a fit over less than a factor 2 in n_eff extrapolates far on little
                spread = "  (narrow: n_eff spans < 2x)" if x.max() < 2 * x.min() else ""
                print(
                    f"  {rule:22s} time b = {b_s:5.2f}   memory b = {b_m:5.2f}   "
                    f"{len(x)} points, n_eff {x.min():.0f}-{x.max():.0f}{spread}"
                )
            except ValueError as e:
                print(f"  {rule:22s} {e}")
        p = df[(df["size_um"] == mc.PARTITION_POINT[0]) & (df["dx"] == mc.PARTITION_POINT[1])]
        if not p.empty:
            print(
                f"\npartitions at s{mc.PARTITION_POINT[0]}_dx{mc.PARTITION_POINT[1]} (wall time s):"
            )
            print(p.pivot_table(index="rule", columns="partition", values="s").round(1).to_string())
        pred = predict(df, mc.grid_points())
        if not pred.empty:
            pred.to_csv(out / "predicted.csv", index=False)
            print("\npredicted, points not yet run (hours, GB):")
            show = pred.assign(h=pred["s_pred"] / 3600, GB=pred["max_rss_pred"] / 1024)
            cols = ["name", "n_eff", "box", "rule", "h", "GB"]
            print(show[cols].round(2).to_string(index=False))

    ops = read_op_timings(args.logs)
    if ops.empty:
        print(
            f"\nno processImageData [timing] lines under {args.logs}/processImageData/name=bench/"
        )
    else:
        ops.to_csv(out / "op_timing.csv", index=False)
        # steps in the order they run, the first point's order
        order = list(dict.fromkeys(ops["label"]))
        table = ops.pivot_table(index="label", columns="name", values="s").reindex(order)
        table.columns = [c.removeprefix("bench/") for c in table.columns]
        print(f"\nprocessImageData steps (s) -> {out / 'op_timing.csv'}:")
        print(table.round(1).to_string())

    sacct = Path(args.sacct) if args.sacct else out / "sacct.txt"
    if sacct.exists():
        jobs = read_sacct(sacct)
        jobs.to_csv(out / "sacct.csv", index=False)
        failed = jobs[jobs["state"] != "COMPLETED"]
        print(f"\nsacct: {len(jobs)} sweep jobs, {len(failed)} not COMPLETED")
        if not failed.empty:
            print(failed.round(1).to_string(index=False))
    else:
        print(f"\nno sacct dump at {sacct}: jobs Slurm killed are not listed (see the usage above)")


if __name__ == "__main__":
    main()
