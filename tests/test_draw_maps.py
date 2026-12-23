"""Runs records/draw_maps.py the way a person would and checks the tables and figures it saves."""

import csv
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
COASTLINE = PROJECT / "data" / "natural-earth" / "ne_10m_land.zip"

pytestmark = pytest.mark.skipif(not COASTLINE.exists(), reason="needs the Natural Earth download for the coastline")

MILLS_HEADER = "record,period,year,date,color,latitude,longitude,in_simulation_area,locality,source"
GBIF_COLUMNS = ["gbifID", "basisOfRecord", "institutionCode", "catalogNumber", "eventDate", "year", "month",
                "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters"]
LABEL_FORMAT = "https://inaturalist-open-data.s3.amazonaws.com/photos/{0}/original.jpg"
EXTRA_HEADER = "source,source_id,date,color,latitude,longitude,square,used,why_not,license,link"
EXTRA_HARES_HEADER = "source,source_id,date,color,latitude,longitude,accuracy_m,license,link,repeat_of,leave_out"
SQUARES = """square,row,column,south,north,west,east
A1,1,1,48.0,48.1,-121.0,-120.9
A2,1,2,48.0,48.1,-120.9,-120.8
"""
COLUMNS = ["white", "brown", "mixed", "unclear", "no hare", "unlabeled"]


def mills(record, period, color, latitude, longitude, date="3 Feb 1939", source="Field observation", year=None):
    year = year or (date[-4:] if len(date) >= 4 and date[-4:].isdigit() else "")
    area = "yes" if 47 <= latitude <= 49 and -123 <= longitude <= -119 else "no"
    return f"{record},{period},{year},{date},{color},{latitude},{longitude},{area},,{source}"


def specimen(gbif_id, catalog, date, latitude=48.05, longitude=-120.85, uncertainty="500", institution="MVZ"):
    return {"gbifID": gbif_id, "basisOfRecord": "PRESERVED_SPECIMEN", "institutionCode": institution,
            "catalogNumber": f"{institution}:Mamm:{catalog}", "eventDate": date, "year": date[:4],
            "month": str(int(date[5:7])), "decimalLatitude": latitude, "decimalLongitude": longitude,
            "coordinateUncertaintyInMeters": uncertainty}


def photo(gbif_id, date, latitude=48.05, longitude=-120.85, uncertainty="500"):
    return {"gbifID": gbif_id, "basisOfRecord": "HUMAN_OBSERVATION", "institutionCode": "iNaturalist",
            "catalogNumber": gbif_id, "eventDate": date, "year": date[:4], "month": str(int(date[5:7])),
            "decimalLatitude": latitude, "decimalLongitude": longitude,
            "coordinateUncertaintyInMeters": uncertainty}


def make_maps(folder, mills_rows=(), gbif_rows=(), labels=(), extra_rows=(), extra_hares=()):
    """Run the command on made-up inputs and return the saved tables, each as a list of rows."""
    (folder / "mills.csv").write_text("\n".join([MILLS_HEADER, *mills_rows]) + "\n")
    (folder / "labels.csv").write_text("\n".join(["gbifID,label,labeled_at", *labels]) + "\n")
    (folder / "extra.csv").write_text("\n".join([EXTRA_HEADER, *extra_rows]) + "\n")
    (folder / "extra-hares.csv").write_text("\n".join([EXTRA_HARES_HEADER, *extra_hares]) + "\n")
    (folder / "squares.csv").write_text(SQUARES)
    occurrence = ["\t".join(GBIF_COLUMNS)] + [
        "\t".join(str(row[column]) for column in GBIF_COLUMNS) for row in gbif_rows]
    # Photos belong to the human observations only.
    multimedia = ["gbifID\tidentifier"] + [
        f"{row['gbifID']}\t{LABEL_FORMAT.format(row['gbifID'])}"
        for row in gbif_rows if row["basisOfRecord"] == "HUMAN_OBSERVATION"]
    with zipfile.ZipFile(folder / "gbif.zip", "w") as archive:
        archive.writestr("occurrence.txt", "\n".join(occurrence) + "\n")
        archive.writestr("multimedia.txt", "\n".join(multimedia) + "\n")
    output = folder / "out"
    subprocess.run(
        [sys.executable, PROJECT / "records" / "draw_maps.py",
         "--records", folder / "mills.csv", "--gbif", folder / "gbif.zip", "--labels", folder / "labels.csv",
         "--extra", folder / "extra.csv", "--extra-hares", folder / "extra-hares.csv",
         "--squares", folder / "squares.csv", "--output", output, "--dpi", "30"],
        check=True, capture_output=True, text=True)

    def table(name):
        with (output / name).open(newline="") as file:
            return list(csv.DictReader(file))

    return {"records": table("map-records.csv"), "counts": table("map-counts.csv"),
            "duplicates": table("map-duplicates.csv"), "folder": output}


def counts_of(tables, map_name, source, where="region"):
    """Return the saved counts for one source on one map, as a dictionary of numbers."""
    [row] = [row for row in tables["counts"]
             if (row["where"], row["map"], row["source"]) == (where, map_name, source)]
    return {name: int(row[name]) for name in COLUMNS}


def test_mills_records_go_on_the_then_or_now_map_by_period_and_are_counted_by_color(tmp_path):
    tables = make_maps(tmp_path, mills_rows=[
        mills(1, "before 1960", "white", 48.05, -120.85),
        mills(2, "before 1960", "brown", 48.05, -120.85),
        mills(3, "since 2000", "white", 48.05, -120.95, date="3 Dec 2014"),
        mills(4, "1960-1999", "white", 48.05, -120.95, date="3 Dec 1980"),  # on neither map
        mills(5, "undated", "brown", 48.05, -120.95, date=""),               # on neither map
    ])
    assert {(row["map"], row["source_id"]) for row in tables["records"]} == {
        ("then", "1"), ("then", "2"), ("now", "3")}
    assert counts_of(tables, "then", "Mills et al. 2018") == dict.fromkeys(COLUMNS, 0) | {"white": 1, "brown": 1}
    assert counts_of(tables, "now", "Mills et al. 2018") == dict.fromkeys(COLUMNS, 0) | {"white": 1}
    assert (tables["folder"] / "then-and-now-maps.png").stat().st_size > 0
    assert (tables["folder"] / "then-and-now-maps-area.png").stat().st_size > 0


def test_a_specimen_in_both_mills_and_gbif_is_counted_once_and_listed_as_a_repeat(tmp_path):
    tables = make_maps(
        tmp_path,
        mills_rows=[mills(1, "before 1960", "brown", 48.05, -120.85, date="15 Jan 1939",
                          source="Museum record MVZ 91079")],
        gbif_rows=[specimen("101", "91079", "1939-01-15"), specimen("102", "91080", "1939-01-15")])
    assert {(row["source"], row["source_id"]) for row in tables["records"]} == {
        ("Mills et al. 2018", "1"), ("GBIF museum specimens", "102")}
    [repeat] = tables["duplicates"]
    assert (repeat["source"], repeat["source_id"], repeat["same_as"]) == ("GBIF museum specimens", "101", "Mills et al. 2018 1")
    assert counts_of(tables, "then", "Mills et al. 2018")["brown"] == 1
    assert counts_of(tables, "then", "GBIF museum specimens") == dict.fromkeys(COLUMNS, 0) | {"unlabeled": 1}


@pytest.mark.parametrize("date, latitude, map_name", [
    ("1939-12-01", 48.05, "then"),
    ("1939-03-31", 48.05, "then"),
    ("2003-02-10", 48.05, "now"),
    ("1939-12-01", 60.0, None),  # outside the map's region
    ("1939-04-01", 48.05, None),  # after the Mills winter, which ends on 31 March
    ("1939-11-30", 48.05, None),  # before it
    ("1975-01-10", 48.05, None),  # from 1960 to 1999, on neither map
])
def test_a_specimen_goes_on_the_map_of_its_period_with_no_color_if_it_is_from_a_winter_in_the_region(
        tmp_path, date, latitude, map_name):
    tables = make_maps(tmp_path, gbif_rows=[specimen("101", "5", date, latitude=latitude)])
    assert [row["map"] for row in tables["records"]] == ([map_name] if map_name else [])
    if map_name:
        assert counts_of(tables, map_name, "GBIF museum specimens")["unlabeled"] == 1


def test_a_winter_photo_record_is_counted_under_the_label_it_was_given(tmp_path):
    tables = make_maps(
        tmp_path,
        gbif_rows=[photo(str(number), "2021-12-05") for number in range(1, 7)],
        labels=[f"{number},{label},2026-12-19T22:00:00-05:00"
                for number, label in enumerate(["white", "brown", "mixed", "unclear", "no hare"], start=1)])
    assert counts_of(tables, "now", "GBIF photos") == {
        "white": 1, "brown": 1, "mixed": 1, "unclear": 1, "no hare": 1, "unlabeled": 1}  # record 6 has no label


def test_the_maps_still_work_with_no_labels_at_all_and_say_so(tmp_path):
    tables = make_maps(tmp_path, gbif_rows=[photo("1", "2021-12-05"), photo("2", "2021-01-05")])
    assert counts_of(tables, "now", "GBIF photos")["unlabeled"] == 2
    assert (tables["folder"] / "then-and-now-maps.png").stat().st_size > 0


@pytest.mark.parametrize("date, latitude", [
    ("2021-03-05", 48.05),   # photo records are labeled from December to February only
    ("2021-11-30", 48.05),
    ("2021-12-05", 60.0),    # outside the region
])
def test_a_photo_record_from_outside_the_labeled_months_or_the_region_is_left_off(tmp_path, date, latitude):
    tables = make_maps(tmp_path, gbif_rows=[photo("1", date, latitude=latitude)],
                       labels=["1,white,2026-12-19T22:00:00-05:00"])
    assert tables["records"] == []


def test_a_photo_of_a_hare_that_mills_also_lists_is_counted_once_under_mills(tmp_path):
    tables = make_maps(
        tmp_path,
        mills_rows=[mills(1, "since 2000", "white", 48.05, -120.85, date="3 Dec 2014", source="iNaturalist user")],
        gbif_rows=[photo("1", "2014-12-03", latitude=48.0501, longitude=-120.8501),
                   photo("2", "2014-12-03", latitude=48.5, longitude=-120.85),   # same day, 50 km away
                   photo("3", "2014-12-04", latitude=48.05, longitude=-120.85)],  # same place, next day
        labels=[f"{number},white,2026-12-19T22:00:00-05:00" for number in (1, 2, 3)])
    assert counts_of(tables, "now", "GBIF photos")["white"] == 2
    [repeat] = tables["duplicates"]
    assert (repeat["source_id"], repeat["same_as"]) == ("1", "Mills et al. 2018 1")


@pytest.mark.parametrize("uncertainty, flag", [
    ("500", "10 km or better"), ("10000", "10 km or better"), ("10001", "over 10 km"),
    ("26486", "over 10 km"), ("", "not given")])
def test_a_record_is_flagged_if_its_location_may_be_off_by_more_than_10_km_or_has_no_estimate(
        tmp_path, uncertainty, flag):
    tables = make_maps(tmp_path, gbif_rows=[photo("1", "2021-12-05", uncertainty=uncertainty)],
                       labels=["1,white,2026-12-19T22:00:00-05:00"])
    [row] = tables["records"]
    assert row["location_flag"] == flag


def test_mills_gives_no_location_estimate_so_all_its_records_are_flagged_and_counted_as_such(tmp_path):
    tables = make_maps(tmp_path, mills_rows=[mills(1, "before 1960", "white", 48.05, -120.85),
                                             mills(2, "before 1960", "brown", 48.05, -120.85)],
                       gbif_rows=[photo("1", "2021-12-05", uncertainty="30000"),
                                  photo("2", "2021-12-05", uncertainty="")],
                       labels=["1,white,2026-12-19T22:00:00-05:00", "2,white,2026-12-19T22:00:00-05:00"])
    assert {row["location_flag"] for row in tables["records"] if row["source"] == "Mills et al. 2018"} == {"not given"}
    [mills_count] = [row for row in tables["counts"] if (row["where"], row["map"], row["source"]) == (
        "region", "then", "Mills et al. 2018")]
    assert (mills_count["over_10_km"], mills_count["not_given"]) == ("0", "2")
    [photo_count] = [row for row in tables["counts"] if (row["where"], row["map"], row["source"]) == (
        "region", "now", "GBIF photos")]
    assert (photo_count["over_10_km"], photo_count["not_given"]) == ("1", "1")


def test_a_record_in_the_simulation_area_gets_its_square_unless_its_location_is_too_vague(tmp_path):
    tables = make_maps(tmp_path, mills_rows=[mills(1, "before 1960", "white", 48.05, -120.95)],
                       gbif_rows=[photo("1", "2021-12-05", longitude=-120.85, uncertainty="500"),
                                  photo("2", "2021-12-05", longitude=-120.85, uncertainty="20000"),
                                  photo("3", "2021-12-05", latitude=45.0, uncertainty="500")],
                       labels=[f"{number},white,2026-12-19T22:00:00-05:00" for number in (1, 2, 3)])
    squares = {(row["source"], row["source_id"]): row["square"] for row in tables["records"]}
    assert squares == {("Mills et al. 2018", "1"): "A1", ("GBIF photos", "1"): "A2",
                       ("GBIF photos", "2"): "", ("GBIF photos", "3"): ""}


def extra(source, source_id, date, color, latitude, longitude, used="yes", why_not=""):
    return f"{source},{source_id},{date},{color},{latitude},{longitude},,{used},{why_not},not stated,https://example.org/{source_id}"


def test_only_the_extra_hares_marked_as_used_go_on_the_now_map_and_jones_hares_stay_a_separate_source(tmp_path):
    tables = make_maps(
        tmp_path,
        extra_rows=[extra("Jones 2018", "S1", "2010-01-20", "white", 48.05, -120.85),
                    extra("Jones 2018", "S2", "2010-01-21", "brown", 48.05, -120.85),
                    extra("Jones 2018", "S3", "2014-12-16", "brown", 48.05, -120.85, "no", "may repeat a Mills record"),
                    extra("iNaturalist", "77", "2022-12-06", "white", 48.05, -120.95),
                    extra("iNaturalist", "78", "2022-12-07", "no hare", 48.05, -120.95, "no", "labeled no hare")],
        extra_hares=["iNaturalist,77,2022-12-06,,48.05,-120.95,15,all rights reserved,,,"])
    assert {(row["source"], row["source_id"]) for row in tables["records"]} == {
        ("Jones et al. 2018", "S1"), ("Jones et al. 2018", "S2"), ("iNaturalist (extra)", "77")}
    assert counts_of(tables, "now", "Jones et al. 2018") == dict.fromkeys(COLUMNS, 0) | {"white": 1, "brown": 1}
    assert counts_of(tables, "now", "iNaturalist (extra)") == dict.fromkeys(COLUMNS, 0) | {"white": 1}
    assert counts_of(tables, "now", "Mills et al. 2018") == dict.fromkeys(COLUMNS, 0)
    flags = {row["source_id"]: row["location_flag"] for row in tables["records"]}
    assert (flags["S1"], flags["77"]) == ("not given", "10 km or better")  # Jones gives no estimate; iNaturalist 15 m


def test_an_extra_hare_that_repeats_a_record_already_on_the_map_is_counted_once(tmp_path):
    tables = make_maps(
        tmp_path,
        gbif_rows=[photo("1", "2022-12-06", latitude=48.05, longitude=-120.95)],
        labels=["1,white,2026-12-19T22:00:00-05:00"],
        extra_rows=[extra("iNaturalist", "77", "2022-12-06", "white", 48.0501, -120.9501)],
        extra_hares=["iNaturalist,77,2022-12-06,,48.0501,-120.9501,15,all rights reserved,,,"])
    assert counts_of(tables, "now", "iNaturalist (extra)")["white"] == 0
    assert counts_of(tables, "now", "GBIF photos")["white"] == 1
    [repeat] = tables["duplicates"]
    assert (repeat["source"], repeat["source_id"], repeat["same_as"]) == ("iNaturalist (extra)", "77", "GBIF photos 1")


def test_a_catalog_number_padded_with_zeros_in_gbif_still_matches_the_mills_record(tmp_path):
    tables = make_maps(
        tmp_path,
        mills_rows=[mills(1, "before 1960", "brown", 48.05, -120.85, date="3 Feb 1952", source="Museum record PSM 3210")],
        gbif_rows=[specimen("101", "03210", "1951-02-03", institution="PSM"),
                   specimen("102", "03211", "1951-02-03", institution="PSM")])  # not in Mills
    assert [row["source_id"] for row in tables["duplicates"]] == ["101"]
    assert counts_of(tables, "then", "GBIF museum specimens")["unlabeled"] == 1


def test_a_specimen_whose_mills_twin_is_on_neither_map_stays_on_its_own_map(tmp_path):
    # GBIF dates this specimen to 1956, Mills to 1960, which is on neither map. Dropping it would lose the hare.
    tables = make_maps(
        tmp_path,
        mills_rows=[mills(1, "1960-1999", "white", 48.05, -120.85, date="18 Dec 1960", source="PreservedSpecimen LACM 9878")],
        gbif_rows=[specimen("101", "9878", "1956-12-17", institution="LACM")])
    assert tables["duplicates"] == []
    assert counts_of(tables, "then", "GBIF museum specimens")["unlabeled"] == 1


def test_a_record_with_no_year_or_from_before_2000_is_not_put_on_the_now_map(tmp_path):
    undated = specimen("1", "5", "1939-12-01") | {"year": "", "eventDate": ""}
    tables = make_maps(
        tmp_path,
        gbif_rows=[undated, photo("2", "1995-12-05")],
        labels=["2,white,2026-12-19T22:00:00-05:00"],
        extra_rows=[extra("iNaturalist", "77", "1995-12-06", "white", 48.05, -120.95)],
        extra_hares=["iNaturalist,77,1995-12-06,,48.05,-120.95,15,all rights reserved,,,"])
    assert tables["records"] == []
