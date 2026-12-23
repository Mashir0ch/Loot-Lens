"""Compare a cropped screenshot against independently verified stack expectations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def evaluate(manifest):
    import numpy as np
    from PIL import Image
    from recognition import scan, signature

    content = json.loads(manifest.read_text(encoding="utf-8-sig"))
    expected = content["expected"]
    if not isinstance(expected, list) or not expected:
        raise ValueError("expected must be a non-empty list of stack objects")
    for item in expected:
        if not isinstance(item, dict) or "qty" not in item:
            raise ValueError("each expected stack needs qty")
        qty = item["qty"]
        if qty is not None and (type(qty) is not int or qty < 1):
            raise ValueError("qty must be a positive integer or null")
        if "name" in item and not isinstance(item["name"], str):
            raise ValueError("name must be a string when specified")
    samples = []
    for sample in content.get("samples", []):
        with Image.open(manifest.parent / sample["image"]) as opened:
            image = opened.convert("RGB")
            if "crop" in sample:
                image = image.crop(tuple(sample["crop"]))
            tile = np.asarray(image).copy()
            samples.append((sample["name"], image.width/image.height, signature(tile), tile))
    with Image.open(manifest.parent / content["image"]) as image:
        stacks = scan(image, content.get("knownNames", []), samples,
                      single=content.get("single", False), grid=content.get("grid"))
    errors = []
    if len(stacks) != len(expected):
        errors.append(f"stack count: expected {len(expected)}, got {len(stacks)}")
    for i, (actual, wanted) in enumerate(zip(stacks, expected), 1):
        if actual.qty != wanted["qty"]:
            errors.append(f"stack {i}: expected qty {wanted['qty']}, got {actual.qty}")
        if "name" in wanted and actual.name != wanted["name"]:
            errors.append(f"stack {i}: expected {wanted['name']!r}, got {actual.name!r}")
    if errors:
        print("\n".join(errors[:20]))
        if len(errors) > 20:
            print(f"... {len(errors)-20} more differences")
        print("Observed:", json.dumps([{"name": s.name, "qty": s.qty, "source": s.source}
                                      for s in stacks[:30]], ensure_ascii=False))
        return 1
    print(f"OK: {manifest.name}, {len(stacks)} stacks")
    return 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        return evaluate(args.manifest.resolve())
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        print(f"Cannot run case: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    sys.exit(main())
