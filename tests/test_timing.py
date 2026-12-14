"""[timing] lines: one per step of processImageData, printed to the job's log so
the ex3 sweep times the steps inside a rule that Snakemake times as one."""

import re

from emimesh.timing import parse_timings, report, timed


def test_timed_prints_line(capsys):
    with timed("resample"):
        pass
    out = capsys.readouterr().out.strip()
    assert re.fullmatch(r"\[timing\] resample \d+\.\d{3}", out)


def test_report_prints_given_seconds(capsys):
    report("op1_dilate", 1.23456)
    assert capsys.readouterr().out == "[timing] op1_dilate 1.235\n"


def test_parse_timings_sums_and_ignores():
    text = (
        "image size: (3, 3, 3)\n"
        "[timing] op1_dilate 1.500\n"
        "[timing] op1_dilate 0.250\n"
        "[timing] write 2.000\n"
    )
    assert parse_timings(text) == {"op1_dilate": 1.75, "write": 2.0}
