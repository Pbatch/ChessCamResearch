"""roi_labeller for still images: serves a folder's images and saves boxes to a JSON file."""

import argparse
import json
from pathlib import Path

from loguru import logger

from camera_chess.local_server import LocalHandler, save_json, serve

PAGE = Path(__file__).with_name("page.html")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    meta = [json.loads(l) for l in (a.images / "metadata.jsonl").open()]
    labels = json.loads(a.out.read_text()) if a.out.exists() else {}

    def items():
        return [
            {
                "dataset": m["id"],
                "title": f"{m['id']} · {m['collection']} · {m['training_similarity']}",
                "roi": labels.get(m["id"], {}).get("roi"),
                "unusable": bool(labels.get(m["id"], {}).get("unusable")),
                "overlay_roi": None,
            }
            for m in meta
        ]

    files = {m["id"]: a.images / m["file_name"] for m in meta}

    class Handler(LocalHandler):
        def do_GET(self):
            r = self.route
            if r == "/":
                self.send_page(PAGE)
            elif r == "/api/videos":
                self.send_json(items())
            elif r.startswith("/image/") and r[7:] in files:
                self.send_file(files[r[7:]], "image/png")
            else:
                self.send_error(404)

        def do_POST(self):
            body = self.read_json()
            if self.route != "/api/labels" or body.get("dataset") not in files:
                self.send_error(404)
                return
            d = labels.setdefault(body["dataset"], {})
            if body.get("roi") is not None:
                d["roi"] = [round(v) for v in body["roi"]]
            if "unusable" in body:
                d["unusable"] = bool(body["unusable"])
            save_json(a.out, labels)
            logger.info(f"Saved {body['dataset']}: {d}  ({sum('roi' in v for v in labels.values())}/50 boxed)")
            self.send_json({"ok": True})

    serve(Handler, a.port, f"Labelling {len(meta)} images, saving to {a.out}", host="localhost")


if __name__ == "__main__":
    main()
