import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

SPLIT = {
    "4728599": "train", "4728604": "train", "4755888": "train",
    "4728592": "val", "4755886": "val",
    "4728595": "test", "4755887": "test",
}
METADATA = set("group job_id image_name image_path box_index label xtl ytl xbr ybr".split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    output = project / "subclass_yolo"
    output.mkdir(exist_ok=True)
    with (project / "prepared_data/annotations.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    tasks = defaultdict(list)
    image_splits = defaultdict(set)
    for row in rows:
        split = SPLIT[row["job_id"]]
        image_splits[row["image_name"]].add(split)
        for attribute, value in row.items():
            if attribute not in METADATA and value and value.strip():
                tasks[row["label"], attribute].append((split, value.strip(), row))

    supported = []
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "attribute", "value", "train", "val", "test", "status"])
        for (label, attribute), examples in sorted(tasks.items()):
            examples = [item for item in examples if len(image_splits[item[2]["image_name"]]) == 1]
            counts = Counter((split, value) for split, value, _ in examples)
            values = sorted({value for _, value, _ in examples})
            eligible = {value for value in values if all(counts[s, value] for s in ("train", "val", "test"))}
            for value in values:
                writer.writerow([label, attribute, value, *(counts[s, value] for s in ("train", "val", "test")),
                                 "included" if len(eligible) >= 2 and value in eligible else "insufficient split coverage"])
            if len(eligible) < 2:
                continue
            dataset = output / "datasets" / f"{label}__{attribute}"
            supported.append(dataset)
            for split, value, row in examples:
                if value not in eligible:
                    continue
                target = dataset / split / value / f"{row['job_id']}_{Path(row['image_name']).stem}_{row['box_index']}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(row["image_path"]) as image:
                    left, top, right, bottom = [float(row[key]) for key in ("xtl", "ytl", "xbr", "ybr")]
                    dx, dy = (right-left)*0.4, (bottom-top)*0.3
                    bounds = (max(0, math.floor(left-dx)), max(0, math.floor(top-dy)),
                              min(image.width, math.ceil(right+dx)), min(image.height, math.ceil(bottom+dy)))
                    crop = image.convert("RGB").crop(bounds)
                    ImageOps.pad(crop, (224, 224), color=(114, 114, 114)).save(target, quality=93)
    print(f"Prepared {len(supported)} classifiers. See {output / 'coverage.csv'}", flush=True)
    if args.prepare_only or not supported:
        return
    from ultralytics import YOLO

    with (output / "test_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["classifier", "test_top1", "checkpoint"])
        for dataset in supported:
            model = YOLO("yolo26n-cls.pt")
            model.train(data=str(dataset), epochs=args.epochs, imgsz=224, batch=16,
                        patience=0, device=0, workers=0, project=str(output / "runs"),
                        name=dataset.name, seed=42)
            checkpoint = Path(model.trainer.best)
            metrics = YOLO(str(checkpoint)).val(data=str(dataset), split="test", device=0,
                                                workers=0, project=str(output / "tests"), name=dataset.name)
            writer.writerow([dataset.name, metrics.top1, checkpoint])
            file.flush()


if __name__ == "__main__":
    main()
