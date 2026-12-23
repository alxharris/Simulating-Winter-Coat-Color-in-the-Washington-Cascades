"""Download the winter hare photos (about 253 MB) into data/winter-photos/.

Run with: python labeling/download_photos.py
Photos that are already there are skipped, so it is safe to run again.
"""

import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from records import PHOTO_FOLDER, winter_records


def download(link, file):
    if file.exists():
        return
    unfinished = file.with_name(file.name + ".part")
    with urllib.request.urlopen(link, timeout=60) as response:
        unfinished.write_bytes(response.read())
    with Image.open(unfinished) as photo:
        photo.load()  # fails if the photo is damaged or incomplete
    unfinished.rename(file)


def main():
    records = winter_records()
    PHOTO_FOLDER.mkdir(parents=True, exist_ok=True)
    photos = [pair for record in records for pair in zip(record.photo_links, record.photo_files)]
    with ThreadPoolExecutor(4) as pool:
        for done, _ in enumerate(pool.map(lambda pair: download(*pair), photos), start=1):
            print(f"\r{done} of {len(photos)} photos", end="", flush=True)
    print(f"\nAll photos for {len(records)} winter records are in {PHOTO_FOLDER}")


if __name__ == "__main__":
    main()
