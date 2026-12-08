# SPDX-License-Identifier: MIT
"""Frozen regression tests for the sensor command line."""

import csv
import json
import subprocess
import sys
from pathlib import Path

BASELINE = Path(__file__).with_name("baseline.py")
HEADER = "id,time,station,pm10,no2,co,temp_c,dewp,wind,rev\n"


def run(tmp_path, content):
    source, output = tmp_path / "input.csv", tmp_path / "output.csv"
    source.write_text(content)
    result = subprocess.run(
        [sys.executable, str(BASELINE), "clean", "--input", str(source), "--output", str(output)],
        capture_output=True,
        text=True,
    )
    return result, output


def test_normalizes_and_keeps_highest_revision(tmp_path):
    data = HEADER + (
        "2,2015/01/01 01:00, NORTH ,70,2,320,50F, NA ,2,1\n"
        "2,2014-12-31T17:00:00Z,north,77,2,320,12,0,3,0\n"
        "1,2015-01-01T01:00:00Z,south,130,3,390,9,0,3,0\n"
        "3,broken,north,30,2,330,9,0,1,0\n"
    )
    result, output = run(tmp_path, data)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stderr) == {"rows": 4, "bad_rows": 1, "unique_ids": 2}
    with output.open(newline="") as file:
        first, second = list(csv.DictReader(file))
    assert first["id"] == "1"
    assert second == {
        "id": "2",
        "time": "2014-12-31T17:00:00Z",
        "station": "north",
        "pm10": "70",
        "no2": "2",
        "co": "320",
        "temp_c": "10",
        "dewp": "",
        "wind": "2",
    }


def test_wrong_header_is_an_error_and_creates_no_output(tmp_path):
    result, output = run(tmp_path, "garbage,input\n1,2\n")
    assert result.returncode != 0
    assert not output.exists()


def test_tie_keeps_first_valid_observation(tmp_path):
    data = HEADER + (
        "4,2015-01-01T01:00:00Z,south,130,3,390,9,0,3,2\n"
        "4,2015-01-01T01:00:00Z,south,190,3,390,9,0,3,2\n"
        "4,2015-01-01T01:00:00Z,south,inf,3,390,9,0,3,3\n"
    )
    result, output = run(tmp_path, data)
    assert result.returncode == 0
    assert ",south,130," in output.read_text()
    assert json.loads(result.stderr)["bad_rows"] == 1
