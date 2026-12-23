"""Open the photo labeling page in the browser.

Run with: python labeling/label_photos.py
Labels are saved in labeling/winter-labels.csv as they are chosen.

Run with --extra to label the extra iNaturalist records instead. Those labels are
saved in labeling/extra-labels.csv.
"""

import argparse
import csv
import io
import json
import os
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

from records import PROJECT, extra_records, winter_records

PAGE = Path(__file__).with_name("page.html")
LABELS_FILE = PROJECT / "labeling" / "winter-labels.csv"
EXTRA_LABELS_FILE = PROJECT / "labeling" / "extra-labels.csv"
LABELS = {"white", "brown", "mixed", "unclear", "no hare"}


class LabelFile:
    """The saved labels: one row per labeled record."""

    def __init__(self, path, id_column="gbifID"):
        self.path = path
        self.id_column = id_column
        self.lock = threading.Lock()

    def read(self):
        if not self.path.exists():
            return {}
        with self.path.open(newline="", encoding="utf-8") as file:
            return {row[self.id_column]: row for row in csv.DictReader(file)}

    def save(self, record_id, label):
        """Save one label, or remove it if label is None."""
        with self.lock:
            rows = self.read()
            if label is None:
                rows.pop(record_id, None)
            else:
                now = datetime.now().astimezone().isoformat(timespec="seconds")
                rows[record_id] = {self.id_column: record_id, "label": label, "labeled_at": now}
            # Write a full copy, then swap it in, so a crash cannot damage the labels.
            copy = self.path.with_name(self.path.name + ".part")
            with copy.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, [self.id_column, "label", "labeled_at"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows.values())
                file.flush()
                os.fsync(file.fileno())
            copy.replace(self.path)


def photo_without_clues(photo_bytes, strip_starts_at):
    """Return the photo as a JPEG without metadata or a trail camera strip."""
    with Image.open(io.BytesIO(photo_bytes)) as original:
        photo = ImageOps.exif_transpose(original)
        profile = original.info.get("icc_profile")
    if profile and photo.mode == "RGB":
        # Keep the true colors, which would shift if the color profile were just dropped.
        photo = ImageCms.profileToProfile(
            photo, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB")
        )
    photo = photo.convert("RGB")
    photo.info = {}
    if strip_starts_at is not None:
        top = round(photo.height * strip_starts_at)
        photo.paste("black", (0, top, photo.width, photo.height))
    result = io.BytesIO()
    photo.save(result, "JPEG", quality=95)
    return result.getvalue()


def make_handler(records, labels, port, keep_photos=True):
    by_code = {record.code: record for record in records}
    own_addresses = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") not in own_addresses:
                return self.reply(403)
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/records":
                saved = labels.read()
                return self.reply_json([
                    {
                        "code": record.code,
                        "photos": record.photo_count,
                        "label": saved.get(record.record_id, {}).get("label"),
                    }
                    for record in records
                ])
            if self.path.startswith("/photo/"):
                try:
                    _, _, code, number = self.path.split("/")
                    record, number = by_code[code], int(number)
                    if not 1 <= number <= record.photo_count:
                        raise ValueError
                except (KeyError, ValueError):
                    return self.reply(404)
                try:
                    photo = record.photo(number)
                except OSError:  # the photo site could not be reached
                    return self.reply(502)
                # A photo that is not saved in the project is not left in the browser's cache either.
                return self.reply(200, photo_without_clues(*photo), "image/jpeg", cache=keep_photos)
            self.reply(404)

        def do_POST(self):
            # Other websites open in the same browser must not be able to change labels.
            if (
                self.headers.get("Host") not in own_addresses
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.reply(403)
            try:
                sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                record, label = by_code[sent["code"]], sent["label"]
            except (KeyError, TypeError, ValueError):
                return self.reply(400)
            if self.path != "/label" or not (label is None or label in LABELS):
                return self.reply(400)
            labels.save(record.record_id, label)
            self.reply_json({"label": label})

        def reply_json(self, content):
            self.reply(200, json.dumps(content).encode(), "application/json")

        def reply(self, status, body=b"", kind="text/plain", cache=False):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass  # keep the terminal quiet

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Open the photo labeling page.")
    parser.add_argument("--labels", type=Path, help="where to save the labels")
    parser.add_argument("--port", type=int, help="8125, or 8126 with --extra, so the two pages cannot be mixed up")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--extra", action="store_true", help="label the extra iNaturalist records")
    options = parser.parse_args()
    options.port = options.port or (8126 if options.extra else 8125)

    if options.extra:
        records = extra_records()
        labels = LabelFile(options.labels or EXTRA_LABELS_FILE, "inat_id")
    else:
        records = winter_records()
        labels = LabelFile(options.labels or LABELS_FILE)
        if not all(file.exists() for record in records for file in record.photo_files):
            raise SystemExit("Some photos are missing. Run: python labeling/download_photos.py")

    address = f"http://localhost:{options.port}"
    handler = make_handler(records, labels, options.port, keep_photos=not options.extra)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", options.port), handler)
    except OSError:
        raise SystemExit(f"The page may already be running. Try {address}")
    print(f"The labeling page is at {address}")
    print("Keep this window open while you label. Press Control-C to stop.", flush=True)
    if not options.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your labels are saved.")


if __name__ == "__main__":
    main()
