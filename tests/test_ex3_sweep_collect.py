"""The ex3 timing sweep's collector (benchmarks/ex3_sweep/collect.py): Snakemake
benchmark tsvs, sacct dumps and the scaling fit that gates the large points."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).parents[1] / "benchmarks" / "ex3_sweep" / "collect.py"
_spec = importlib.util.spec_from_file_location("collect", _path)
co = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(co)

# Snakemake's benchmark header, the classic ten columns
HEADER = "s\th:m:s\tmax_rss\tmax_vms\tmax_uss\tmax_pss\tio_in\tio_out\tmean_load\tcpu_time\n"


def write_tsv(path, s, rss, extra_header="", extra_value=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        HEADER.rstrip("\n")
        + extra_header
        + "\n"
        + f"{s}\t0:00:01\t{rss}\t1\t{rss}\t1\t0\t0\t50\t{s}{extra_value}\n"
    )


def bench_tsv(root, point, rule):
    return root / "bench" / point / "benchmarks" / f"{rule}.tsv"


def test_parse_name():
    assert co.parse_name("bench/s1150_dx400_genoaxq") == {
        "size_um": 1150,
        "dx": 400,
        "partition": "genoaxq",
        "n": 2875.0,
    }
    with pytest.raises(ValueError, match="neuron_pair/23P_pair0"):
        co.parse_name("neuron_pair/23P_pair0")


def test_collect_reads_tsv(tmp_path):
    write_tsv(bench_tsv(tmp_path, "s150_dx800_genoaxq", "processImageData"), 12.5, 300)
    df = co.collect(tmp_path)
    assert list(df.columns) == co.COLUMNS
    assert len(df) == 1
    row = df.iloc[0]
    assert row["name"] == "bench/s150_dx800_genoaxq"
    assert row["n"] == 187.5 and row["rule"] == "processImageData"
    assert row["ntasks"] == 4  # the Snakefile's size_to_ntasks(187.5)
    assert row["s"] == 12.5 and row["max_rss"] == 300


def test_collect_tolerates_extra_columns(tmp_path):
    write_tsv(
        bench_tsv(tmp_path, "s150_dx800_genoaxq", "processImageData"),
        12.5,
        300,
        extra_header="\tcpu_usage",
        extra_value="\t0.9",
    )
    row = co.collect(tmp_path).iloc[0]
    assert row["s"] == 12.5 and row["max_rss"] == 300 and row["cpu_time"] == 12.5


def test_collect_skips_missing_and_partial(tmp_path):
    write_tsv(bench_tsv(tmp_path, "s150_dx800_genoaxq", "processImageData"), 1, 10)
    write_tsv(bench_tsv(tmp_path, "s150_dx800_genoaxq", "extractSurfaces"), 2, 20)
    (tmp_path / "bench" / "s300_dx800_genoaxq" / "benchmarks").mkdir(parents=True)
    (tmp_path / "bench" / "s600_dx800_genoaxq").mkdir(parents=True)
    df = co.collect(tmp_path)
    assert len(df) == 2
    assert set(df["name"]) == {"bench/s150_dx800_genoaxq"}


def test_downloads_only_bench_origins(tmp_path):
    k1 = tmp_path / "_raw_cache" / "k1"
    write_tsv(k1 / "benchmark_download.tsv", 40, 900)
    (k1 / "origin.txt").write_text("neuron_pair/23P_pair0\nbench/s150_dx800_genoaxq\n")
    k2 = tmp_path / "_raw_cache" / "k2"
    write_tsv(k2 / "benchmark_download.tsv", 50, 900)
    (k2 / "origin.txt").write_text("neuron_pair/x\n")
    df = co.collect(tmp_path)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["rule"] == "downloadImageData" and row["name"] == "bench/s150_dx800_genoaxq"
    assert row["s"] == 40


# Measured processed shapes at dx 800: the pair's box is capped by size, but the
# union of the two skeleton boxes is only ~701 x 347 x 387 um, so from 600 um on
# the box is no longer a size^3 cube (config_files/neuron_pair_full_dx400.yml).
SHAPES_DX800 = {150: (187, 188, 186), 300: (357, 356, 371), 600: (750, 434, 484)}


def synthetic(exponent=3.0, a=2.0, rule="processImageData", ntasks=24):
    """s = a n_eff^exponent at the three dx-800 points, n_eff the cube root of the
    measured voxel count (not the nominal size/dx)."""
    rows = []
    for size, shape in SHAPES_DX800.items():
        name = f"bench/s{size}_dx800_genoaxq"
        n_eff = float(np.prod(shape)) ** (1 / 3)
        rows.append(
            {
                "name": name,
                **co.parse_name(name),
                "ntasks": ntasks,
                "nx": shape[0],
                "ny": shape[1],
                "nz": shape[2],
                "n_eff": n_eff,
                "rule": rule,
                "s": a * n_eff**exponent,
                "max_rss": a * n_eff**exponent,
                "max_uss": 1.0,
                "cpu_time": 1.0,
                "mean_load": 1.0,
            }
        )
    return pd.DataFrame(rows)[co.COLUMNS]


def test_fit_recovers_exponent():
    a, b = co.fit_scaling(synthetic(), "processImageData", "s")
    assert b == pytest.approx(3.0)
    assert a == pytest.approx(np.log(2))


def test_fit_uses_measured_voxels_not_nominal_n():
    """On size/dx the s600 point sits at n = 750 although its box holds 1.6e8
    voxels, not 4.2e8: a fit on n would bend the exponent."""
    _, b = co.fit_scaling(synthetic(), "processImageData", "s")
    d = synthetic()
    b_nominal = np.polyfit(np.log(d["n"]), np.log(d["s"]), 1)[0]
    assert b == pytest.approx(3.0) and abs(b_nominal - 3.0) > 0.1


def test_fit_keeps_only_full_thread_rows_of_threaded_rules():
    """processImageData's thread count follows size/dx (4, 15, 24 tasks): only the
    24-task rows are fitted, so the exponent is not partly a core count."""
    off = synthetic(a=50.0, ntasks=4).iloc[:1]  # far off the trend, at 4 tasks
    df = pd.concat([synthetic(), off.assign(name="bench/s150_dx400_genoaxq")], ignore_index=True)
    _, b = co.fit_scaling(df, "processImageData", "s")
    assert b == pytest.approx(3.0)
    # downloadImageData is not threaded by ntasks: its rows are all kept
    dl = synthetic(rule="downloadImageData", ntasks=4)
    _, b_dl = co.fit_scaling(dl, "downloadImageData", "s")
    assert b_dl == pytest.approx(3.0)


def test_fit_needs_two_sizes():
    df = synthetic().iloc[:1]
    with pytest.raises(ValueError, match="processImageData"):
        co.fit_scaling(df, "processImageData", "s")


def test_predict_marks_unrun_points():
    df = synthetic()
    pred = co.predict(df, co.mc.grid_points())
    assert not set(pred["name"]) & set(df["name"])


def test_predict_uses_the_box_of_a_finished_point_of_the_same_size():
    """s600 at dx 400 has s600 at dx 800's box in nm: shape x 2 per axis."""
    pred = co.predict(synthetic(), co.mc.grid_points())
    p = pred[(pred["name"] == "bench/s600_dx400_genoaxq") & (pred["rule"] == "processImageData")]
    voxels = 1500 * 868 * 968
    assert p.iloc[0]["box"] == "measured"
    assert p.iloc[0]["n_eff"] == pytest.approx(voxels ** (1 / 3))
    assert p.iloc[0]["s_pred"] == pytest.approx(2 * voxels)


def test_predict_falls_back_to_the_nominal_cube():
    """No 1150 um point has run: its box is unknown, and size^3 is an upper bound."""
    pred = co.predict(synthetic(), co.mc.grid_points())
    p = pred[(pred["name"] == "bench/s1150_dx400_genoaxq") & (pred["rule"] == "processImageData")]
    assert p.iloc[0]["box"] == "nominal cube (upper bound)"
    assert p.iloc[0]["n_eff"] == pytest.approx(2875.0)


def test_read_shapes_and_attach(tmp_path):
    d = tmp_path / "processImageData" / "name=bench"
    d.mkdir(parents=True)
    (d / "s600_dx800_genoaxq-3.out").write_text("image size: (1, 1, 1)\n")
    (d / "s600_dx800_genoaxq-21.out").write_text(
        "Using 24 workers...\nimage size: (750, 434, 484)\n"
    )
    shapes = co.read_shapes(tmp_path)
    assert shapes.set_index("name").loc["bench/s600_dx800_genoaxq"][
        ["nx", "ny", "nz"]
    ].tolist() == [750, 434, 484]
    write_tsv(bench_tsv(tmp_path / "res", "s600_dx800_genoaxq", "generateMesh"), 100, 10)
    df = co.attach_shapes(co.collect(tmp_path / "res"), shapes)
    assert list(df.columns) == co.COLUMNS
    assert df.iloc[0]["n_eff"] == pytest.approx((750 * 434 * 484) ** (1 / 3))


def test_read_op_timings_latest_job(tmp_path):
    d = tmp_path / "processImageData" / "name=bench"
    d.mkdir(parents=True)
    (d / "s300_dx400_genoaxq-9.out").write_text("[timing] op1_dilate 5.000\n")
    (d / "s300_dx400_genoaxq-12.out").write_text(
        "image size: (750, 750, 750)\n[timing] op1_dilate 7.000\n"
    )
    (d / "s150_dx800_genoaxq-10.out").write_text(
        "[timing] op1_dilate 1.000\n[timing] write 0.500\n"
    )
    df = co.read_op_timings(tmp_path)
    assert list(df.columns) == ["name", "size_um", "dx", "n", "partition", "label", "s"]
    assert df["name"].nunique() == 2
    s300 = df[(df["name"] == "bench/s300_dx400_genoaxq") & (df["label"] == "op1_dilate")]
    assert len(s300) == 1  # job 12 wins over job 9 (numerically, not as text)
    assert s300.iloc[0]["s"] == 7.0 and s300.iloc[0]["n"] == 750.0


SACCT = """JobID|JobName|Partition|State|Elapsed|Timelimit|MaxRSS
101|processImageData-name=bench/s600_dx200_genoaxq|genoaxq|TIMEOUT|02:00:05|02:00:00|
101.batch|batch||CANCELLED|02:00:05||183.5G
102|extractSurfaces-name=bench/s150_dx800_genoaxq|genoaxq|COMPLETED|00:03:10|02:00:00|
102.batch|batch||COMPLETED|00:03:10||512000K
103|processImageData-name=neuron_pair/23P_pair0|genoaxq|COMPLETED|00:10:00|00:30:00|
103.batch|batch||COMPLETED|00:10:00||1G
"""


def test_read_sacct_reports_failures(tmp_path):
    f = tmp_path / "sacct.txt"
    f.write_text(SACCT)
    df = co.read_sacct(f)
    assert len(df) == 2
    t = df[df["state"] == "TIMEOUT"].iloc[0]
    assert t["rule"] == "processImageData" and t["name"] == "bench/s600_dx200_genoaxq"
    assert t["partition"] == "genoaxq"
    assert t["elapsed_s"] == 7205 and t["timelimit_s"] == 7200
    assert t["max_rss_mb"] == pytest.approx(183.5 * 1024)
    c = df[df["state"] == "COMPLETED"].iloc[0]
    assert c["max_rss_mb"] == pytest.approx(500.0)
    assert co.parse_duration("1-02:00:00") == 93600
    assert co.parse_duration("03:10") == 190


def test_read_sacct_keeps_killed_downloads(tmp_path):
    """downloadImageData has no wildcards, so its job name is "downloadImageData-"
    and names no point; a download killed at its time limit must still be listed."""
    f = tmp_path / "sacct.txt"
    f.write_text(
        SACCT
        + "104|downloadImageData-|genoaxq|TIMEOUT|01:00:03|01:00:00|\n"
        + "104.batch|batch||CANCELLED|01:00:03||9.2G\n"
    )
    df = co.read_sacct(f)
    assert len(df) == 3
    d = df[df["rule"] == "downloadImageData"].iloc[0]
    assert d["name"] == "?" and d["state"] == "TIMEOUT"
    assert d["max_rss_mb"] == pytest.approx(9.2 * 1024)
