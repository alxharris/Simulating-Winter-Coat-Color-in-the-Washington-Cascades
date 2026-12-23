"""Runs map/make_map_data.py the way a person would and checks the files the map page loads.

The page builds its choices from the manifest, so these tests check that a setting which differs
between setups becomes a choice without any change to the converter or the page."""

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
CONVERTER = PROJECT / "map" / "make_map_data.py"

HEADER = "square,row,column,year,run,seed,settings,mismatch_cost,movement,starting_hares,brown_share,hares"
RECORDS_HEADER = "map,source,source_id,date,color,latitude,longitude,in_simulation_area,square,uncertainty_m,location_flag,source_gives_estimate,detail"


def table(setups):
    """setups: {name: dict of extra setting columns}. Two squares, two years, two runs each."""
    extra = sorted({k for s in setups.values() for k in s})
    lines = [HEADER + "".join("," + k for k in extra)]
    for name, settings in setups.items():
        cost, movement = settings.get("mismatch_cost", 4), settings.get("movement", "off")
        for square, column in (("A1", 1), ("A2", 2)):
            for year in (1950, 1951):
                for run in (1, 2):
                    lines.append(f"{square},1,{column},{year},{run},7,{name},{cost},{movement},100,50,80"
                                 + "".join("," + str(settings.get(k, "")) for k in extra
                                           if k not in ("mismatch_cost", "movement")))
    return "\n".join(lines) + "\n"


def convert(tmp_path, setups, records=None, extra_args=()):
    source = tmp_path / "runs.csv"
    source.write_text(table(setups))
    out = tmp_path / "data"
    command = [sys.executable, str(CONVERTER), str(source), "--out", str(out), "--today", "1951",
               "--records", str(records or tmp_path / "no-such-file.csv"), *extra_args]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return out


def script_data(path):
    """The one JSON argument of a file's single call, such as HareMap.manifest({...});"""
    text = path.read_text().strip()
    return json.loads(text[text.index("(") + 1:text.rindex(")")])


def test_cost_and_movement_become_choices(tmp_path):
    out = convert(tmp_path, {
        "cost-1-movement-off": {"mismatch_cost": 1, "movement": "off"},
        "cost-1-movement-on": {"mismatch_cost": 1, "movement": "on"},
        "cost-4-movement-off": {"mismatch_cost": 4, "movement": "off"},
        "cost-4-movement-on": {"mismatch_cost": 4, "movement": "on"},
    })
    manifest = script_data(out / "manifest.js")
    keys = [c["key"] for c in manifest["choices"]]
    assert keys == ["mismatch_cost", "movement"]
    cost = manifest["choices"][0]
    assert [o["label"] for o in cost["options"]] == ["1%", "4%"]
    assert cost["help"], "familiar choices come with a plain explanation"
    assert {s["id"]: s["settings"] for s in manifest["setups"]}["cost-4-movement-on"] == {
        "mismatch_cost": 4, "movement": "on"}


def test_a_new_setting_appears_without_changing_the_converter(tmp_path):
    out = convert(tmp_path, {
        "same": {"brown_snow_cost_share": 100},
        "half": {"brown_snow_cost_share": 50},
        "none": {"brown_snow_cost_share": 0},
    })
    manifest = script_data(out / "manifest.js")
    choice = next(c for c in manifest["choices"] if c["key"] == "brown_snow_cost_share")
    assert choice["title"] == "Brown snow cost share"
    assert choice["help"], "a new choice still gets some explanation"
    assert [o["value"] for o in choice["options"]] == [0, 50, 100]
    assert {s["id"]: s["settings"]["brown_snow_cost_share"] for s in manifest["setups"]} == {
        "same": 100, "half": 50, "none": 0}


def test_a_setting_left_out_of_some_setups_is_offered_as_not_set(tmp_path):
    out = convert(tmp_path, {"plain": {}, "lower": {"brown_snow_cost_share": "severe"}})
    manifest = script_data(out / "manifest.js")
    choice = next(c for c in manifest["choices"] if c["key"] == "brown_snow_cost_share")
    assert [o["label"] for o in choice["options"]] == ["Not set", "Severe"]
    assert {s["id"]: s["settings"]["brown_snow_cost_share"] for s in manifest["setups"]} == {"plain": None, "lower": "severe"}


def test_one_setup_has_no_choices(tmp_path):
    out = convert(tmp_path, {"only": {"mismatch_cost": 4}})
    manifest = script_data(out / "manifest.js")
    assert manifest["choices"] == []
    assert manifest["setups"][0]["label"] == "the only setup"


def test_records_are_counted_per_square_and_nothing_else_is_kept(tmp_path):
    records = tmp_path / "records.csv"
    records.write_text("\n".join([
        RECORDS_HEADER,
        "then,Mills,1,1-Jan-1930,white,48.0,-121.0,yes,A1,,not given,no,secret locality",
        "then,Mills,2,1-Jan-1931,brown,48.0,-121.0,yes,A1,,not given,no,secret locality",
        "then,GBIF,3,1932-01-01,unlabeled,48.0,-121.0,yes,A2,20000,over 10 km,yes,x",
        "then,Mills,4,1-Jan-1933,brown,45.0,-121.0,no,,,not given,no,x",
        "now,GBIF,5,2020-01-01,no hare,48.0,-121.0,yes,A2,100,10 km or better,yes,x",
    ]) + "\n")
    out = convert(tmp_path, {"only": {}}, records=records)
    data = script_data(out / "records.js")
    by_key = {(r["layer"], r["square"], r["color"]): r for r in data["rows"]}
    assert by_key[("then", "A1", "white")]["n"] == 1
    assert by_key[("then", "A1", "brown")]["n"] == 1
    assert by_key[("then", "A2", "unlabeled")]["uncertain"] == 1
    assert ("then", None, "brown") not in by_key and len(data["rows"]) == 4
    then = next(l for l in data["layers"] if l["id"] == "then")
    assert (then["inArea"], then["knownColor"], then["outside"]) == (3, 2, 1)
    text = (out / "records.js").read_text()
    assert "secret locality" not in text and "48.0" not in text


def test_the_page_still_works_without_records(tmp_path):
    out = convert(tmp_path, {"only": {}})
    assert script_data(out / "records.js") is None


def test_each_snow_future_is_its_own_setup(tmp_path):
    """The real table repeats the same setup name in every snow future, so the snow future must
    split the runs. Otherwise the three futures would be averaged into one."""
    source = tmp_path / "runs.csv"
    lines = ["snow_future," + HEADER]
    for future, brown in (("none", 80), ("severe", 20)):
        for year in (1950, 1951):
            lines.append(f"{future},A1,1,1,{year},1,7,cost-1,1,off,100,{brown},80")
    source.write_text("\n".join(lines) + "\n")
    out = tmp_path / "data"
    done = subprocess.run([sys.executable, str(CONVERTER), str(source), "--out", str(out), "--today", "1951",
                           "--records", str(tmp_path / "none.csv")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    manifest = script_data(out / "manifest.js")
    assert [c["key"] for c in manifest["choices"]] == ["snow_future"]
    assert len(manifest["setups"]) == 2
    by_future = {s["settings"]["snow_future"]: s["id"] for s in manifest["setups"]}
    assert set(by_future) == {"none", "severe"}
    assert by_future["none"] != by_future["severe"]
    from base64 import b64decode
    for future, brown in (("none", 800), ("severe", 200)):
        text = (out / f"setup-{by_future[future]}.js").read_text().strip()
        data = json.loads(text[text.index(",{") + 1:text.rindex(")")])
        raw = b64decode(data["brown"])
        assert int.from_bytes(raw[:2], "little") == brown


def test_a_setting_that_always_changes_with_another_is_not_a_second_choice(tmp_path):
    """brown_mismatch_cost equals mismatch_cost in every real setup. Offering both would show 9
    cost combinations when only 3 were run."""
    out = convert(tmp_path, {
        "cost-1": {"mismatch_cost": 1, "brown_mismatch_cost": 1},
        "cost-4": {"mismatch_cost": 4, "brown_mismatch_cost": 4},
    })
    keys = [c["key"] for c in script_data(out / "manifest.js")["choices"]]
    assert keys == ["mismatch_cost"]
