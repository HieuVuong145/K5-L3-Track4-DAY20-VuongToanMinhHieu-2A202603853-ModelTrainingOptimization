"""Fetch a clean 1,000-image subset of nuImages (CAM_FRONT) from HuggingFace and convert to YOLO format.

Source: mviola/nuImages-cam-front (1600x900 front-camera keyframes from Motional nuImages, CC BY-NC-SA 4.0).
Classes: 10 standard nuScenes/nuImages perception classes.
Splits:
  - train (600 images): sampled uniformly across the official HF `train` split.
  - val   (200 images): sampled from the first half of the official HF `validation` split.
  - test  (200 images): sampled from the second half of the official HF `validation` split (with a buffer gap).
This guarantees zero scene/clip overlap between train and val/test, and separates val and test blocks.
"""
from __future__ import annotations

import concurrent.futures
import json
import socket
import urllib.request
from pathlib import Path
from PIL import Image
import io
import yaml

# Force IPv4 to avoid slow IPv6 stalls on some networks
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "data" / "nuimages"

# Official 23 categories in mviola/nuImages-cam-front -> 10 standard nuScenes perception classes
RAW_NAMES = [
    "animal",
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.construction_worker",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "human.pedestrian.stroller",
    "human.pedestrian.wheelchair",
    "movable_object.barrier",
    "movable_object.debris",
    "movable_object.pushable_pullable",
    "movable_object.trafficcone",
    "static_object.bicycle_rack",
    "vehicle.bicycle",
    "vehicle.bus.bendy",
    "vehicle.bus.rigid",
    "vehicle.car",
    "vehicle.construction",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
    "vehicle.motorcycle",
    "vehicle.trailer",
    "vehicle.truck",
]

CLASSES = [
    "pedestrian",            # 0
    "bicycle",               # 1
    "motorcycle",            # 2
    "car",                   # 3
    "bus",                   # 4
    "truck",                 # 5
    "construction_vehicle",  # 6
    "trailer",               # 7
    "traffic_cone",          # 8
    "barrier",               # 9
]

MAP_TO_ID = {}
for idx, raw in enumerate(RAW_NAMES):
    if raw.startswith("human.pedestrian."):
        MAP_TO_ID[idx] = 0
    elif raw == "vehicle.bicycle":
        MAP_TO_ID[idx] = 1
    elif raw == "vehicle.motorcycle":
        MAP_TO_ID[idx] = 2
    elif raw == "vehicle.car":
        MAP_TO_ID[idx] = 3
    elif raw.startswith("vehicle.bus."):
        MAP_TO_ID[idx] = 4
    elif raw == "vehicle.truck":
        MAP_TO_ID[idx] = 5
    elif raw == "vehicle.construction":
        MAP_TO_ID[idx] = 6
    elif raw == "vehicle.trailer":
        MAP_TO_ID[idx] = 7
    elif raw == "movable_object.trafficcone":
        MAP_TO_ID[idx] = 8
    elif raw == "movable_object.barrier":
        MAP_TO_ID[idx] = 9


def fetch_rows(hf_split: str, offset: int, length: int = 100) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=mviola/nuImages-cam-front&config=default&split={hf_split}"
        f"&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["rows"]


def save_item(args: tuple[str, dict, int]) -> bool:
    split_name, item, max_side = args
    row_idx = item["row_idx"]
    row = item["row"]
    img_info = row["image"]
    w_orig, h_orig = img_info["width"], img_info["height"]
    objs = row["objects"]

    yolo_lines = []
    for bbox, cat in zip(objs["bbox"], objs["categories"]):
        if cat not in MAP_TO_ID:
            continue
        cls_id = MAP_TO_ID[cat]
        x, y, bw, bh = bbox
        # Clamp to image bounds
        x1 = max(0.0, min(float(w_orig), x))
        y1 = max(0.0, min(float(h_orig), y))
        x2 = max(0.0, min(float(w_orig), x + bw))
        y2 = max(0.0, min(float(h_orig), y + bh))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            continue
        cx = ((x1 + x2) / 2.0) / w_orig
        cy = ((y1 + y2) / 2.0) / h_orig
        nw = (x2 - x1) / w_orig
        nh = (y2 - y1) / h_orig
        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    img_url = img_info["src"]
    req = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_bytes = resp.read()

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if max_side > 0 and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    stem = f"nuimg_{split_name}_{row_idx:05d}"
    img_path = OUT / "images" / split_name / f"{stem}.jpg"
    lbl_path = OUT / "labels" / split_name / f"{stem}.txt"
    img.save(img_path, quality=92)
    lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
    return True


def main() -> None:
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Sample 600 train images spread across 13,187 rows (step 20, 6 blocks of 100)
    train_items = []
    for offset in (0, 2200, 4400, 6600, 8800, 11000):
        print(f"Fetching train metadata offset={offset}...")
        train_items.extend(fetch_rows("train", offset, 100))

    # Sample 200 val images from first half of validation (0..1300)
    val_items = []
    for offset in (0, 700):
        print(f"Fetching val metadata offset={offset}...")
        val_items.extend(fetch_rows("validation", offset, 100))

    # Sample 200 test images from second half of validation (1900..3100), leaving a 1100-frame buffer
    test_items = []
    for offset in (1900, 2600):
        print(f"Fetching test metadata offset={offset}...")
        test_items.extend(fetch_rows("validation", offset, 100))

    tasks = (
        [("train", it, 960) for it in train_items]
        + [("val", it, 960) for it in val_items]
        + [("test", it, 960) for it in test_items]
    )
    print(f"Downloading and converting {len(tasks)} images (max_side=960)...")
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(save_item, tasks):
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done")

    yaml_data = {
        "path": str(OUT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    print(f"Wrote {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
