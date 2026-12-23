"""Find the hare records to label: 165 in the GBIF download, and a few extra from iNaturalist."""

import csv
import hashlib
import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
GBIF_ZIP = PROJECT / "data" / "0007380-261214114630708.zip"
PHOTO_FOLDER = PROJECT / "data" / "winter-photos"
EXTRA_PHOTOS = PROJECT / "labeling" / "extra-photos.csv"

WINTER_MONTHS = {"12", "1", "2"}
PHOTO_LINK = re.compile(r"https://inaturalist-open-data\.s3\.amazonaws\.com/photos/\d+/original\.\w+")

# Trail cameras print a strip along the bottom of these photos. Some strips show
# air pressure, which hints at elevation, so the strip is covered.
STRIP_STARTS_AT = 0.933  # of the photo's height
PHOTOS_WITH_STRIP = {
    "2006076892-1", "2006076892-2", "3079763340-1", "3456278315-1",
    "3456278315-2", "4507926726-1", "5006762981-1", "5006958048-1",
    "5007952882-1", "5008013831-1", "5133818703-1", "5133818703-2",
    "5133818703-3", "6147489193-1", "6147689755-1", "6185928600-1",
    "6185928600-2", "6185928600-3", "6320794553-1", "6320794553-2",
    "6320794553-3", "6321133776-1", "6422441076-1",
}


@dataclass
class Record:
    gbif_id: str
    in_simulation_area: bool
    photo_links: list[str]

    @property
    def record_id(self):
        return self.gbif_id

    @property
    def code(self):
        return code_for(self.gbif_id)

    @property
    def photo_files(self):
        return [
            PHOTO_FOLDER / f"{self.gbif_id}-{number}{Path(link).suffix}"
            for number, link in enumerate(self.photo_links, start=1)
        ]

    @property
    def photo_count(self):
        return len(self.photo_links)

    def photo(self, number):
        """Return one photo's bytes and where its trail camera strip starts, if it has one."""
        file = self.photo_files[number - 1]
        return file.read_bytes(), STRIP_STARTS_AT if file.stem in PHOTOS_WITH_STRIP else None


@dataclass
class ExtraRecord:
    """An iNaturalist record whose photos are shown from the site, never saved.

    Most of these photos have no open license.
    """

    record_id: str
    photo_links: list[str]

    @property
    def code(self):
        return code_for(self.record_id)

    @property
    def photo_count(self):
        return len(self.photo_links)

    def photo(self, number):
        return fetch(self.photo_links[number - 1]), None  # none of these has a camera strip


def code_for(record_id):
    """A stand-in for the record ID that says nothing about the record."""
    return hashlib.sha256(record_id.encode()).hexdigest()[:12]


@cache  # kept in memory only, until the labeling program stops
def fetch(link):
    with urllib.request.urlopen(link, timeout=60) as response:
        return response.read()


def extra_records():
    """Return the extra iNaturalist records, in an order that gives no hint about place or date."""
    records = {}
    with EXTRA_PHOTOS.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            record = records.setdefault(row["inat_id"], ExtraRecord(row["inat_id"], []))
            record.photo_links.append(row["photo_url"])
    return sorted(records.values(), key=lambda record: record.code)


def winter_records():
    """Return every December to February record with a photo, in labeling order."""
    with zipfile.ZipFile(GBIF_ZIP) as download:
        links = photo_links(download.read("multimedia.txt").decode("utf-8"))
        with download.open("occurrence.txt") as file:
            text = io.TextIOWrapper(file, "utf-8", newline="")
            rows = list(csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE))

    records = [
        Record(row["gbifID"], in_simulation_area(row), links[row["gbifID"]])
        for row in rows
        if row["month"] in WINTER_MONTHS and row["gbifID"] in links
    ]
    # The code is effectively random, so the order gives no hint about place or
    # date, and it stays the same every time the page is opened.
    return sorted(records, key=lambda record: (not record.in_simulation_area, record.code))


def photo_links(table):
    """Map each record ID to its photo links.

    82 rows of this table have extra columns, so the link is not always under
    its own heading. Reading by column name would lose 10 winter records.
    """
    links = {}
    for line in table.splitlines():
        gbif_id = line.split("\t", 1)[0]
        for link in PHOTO_LINK.findall(line):
            found = links.setdefault(gbif_id, [])
            if link not in found:
                found.append(link)
    return links


def in_simulation_area(row):
    latitude, longitude = float(row["decimalLatitude"]), float(row["decimalLongitude"])
    return 47 <= latitude <= 49 and -123 <= longitude <= -119
