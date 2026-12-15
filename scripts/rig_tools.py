"""Convert a reviewed parts map, fit measured rig offsets, and inspect animated meshes."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(base, filename):
    path = (base / filename).resolve()
    if not path.is_relative_to(base) or path.suffix.lower() != ".png":
        raise ValueError("Expected a PNG inside the plan directory")
    with Image.open(path, formats=["PNG"]) as source:
        return source.convert("RGBA")


def register(path, output):
    """Preserve artist-approved origins and paint order. Count overlaps separately."""
    plan = json.loads(path.read_text(encoding="utf8"))
    base = path.resolve().parent
    ref = load_image(base, plan["reference"])
    composite = Image.new("RGBA", ref.size)
    coverage = np.zeros((ref.height, ref.width), dtype=np.uint16)
    layers, crops = [], {}
    for item in plan["layers"]:
        name = item["id"]
        if not re.fullmatch("[a-z][a-z0-9_-]*", name) or name in crops:
            raise ValueError(f"Invalid or duplicate id {name}")
        src = load_image(base, item["file"])
        if "origin" not in item and src.size != ref.size:
            raise ValueError(f"{name} needs an explicit crop origin")
        x, y = item.get("origin", [0, 0])
        if not all(type(i) is int and 0 <= i <= limit for i, limit in
                   [(x, ref.width-src.width), (y, ref.height-src.height)]):
            raise ValueError(f"{name} would clip or resample the source")
        box = src.getbbox()
        if not box:
            raise ValueError(f"{name} is empty")
        tags = item.get("tags", ["object"])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError("Expected an array of semantic tags")
        left, top, right, bottom = box
        left, top = max(0, left-1), max(0, top-1)
        crop = src.crop((left, top, min(src.width, right+1), min(src.height, bottom+1)))
        crops[name] = crop
        x, y = x+left, y+top
        coverage[y:y+crop.height, x:x+crop.width] += np.asarray(crop.getchannel("A")) >= 128
        composite.alpha_composite(crop, (x,y))
        image = dict(width=crop.width, height=crop.height)
        layers.append(dict(id=name, name=name, tags=tags, visible=True, opacity=1.0,
                           image=dict(path=f"parts/{name}.png", **image),
                           rect=dict(left=x, top=y, **image)))
    a, b = np.asarray(ref), np.asarray(composite)
    source, result = a[:,:,3] >= 128, b[:,:,3] >= 128
    if not source.any() or not result.any():
        raise ValueError("Missing visible reference or parts at alpha >= 128")
    union = source | result
    # Premultiplied RGB distinguishes missing visible art from transparent padding.
    def rgb(arr):
        selected = arr[union].astype(np.float32)
        return selected[:,:3] * (selected[:,3:]/255)
    metrics = dict(iou=float((source & result).sum()/union.sum()),
                   rgb_mae=float(np.abs(rgb(a)-rgb(b)).mean()),
                   covered_pixels=int((coverage > 1).sum()))
    layout = dict(format="psd2live-layout", version=1, name=plan.get("name","avatar"),
                  canvas=dict(width=ref.width, height=ref.height), layers=layers)
    output.mkdir(parents=True, exist_ok=False)
    (output/"parts").mkdir()
    for name, crop in crops.items():
        crop.save(output/"parts"/f"{name}.png")
    composite.save(output/"composite.png")
    Image.fromarray((coverage > 1).astype(np.uint8)*255).save(output/"overlap.png")
    (output/"layout.json").write_text(json.dumps(layout, indent=2), encoding="utf8")
    return metrics


def fit(data):
    """Solve a local two-axis response in pixels per authored unit."""
    matrix = np.asarray(data["response"], dtype=float)
    error = np.asarray(data["residual"], dtype=float)
    fraction = float(data.get("fraction", .5))
    if matrix.shape != (2,2) or error.shape != (2,) or not 0 < fraction <= 1:
        raise ValueError("Expected a 2x2 response, XY residual and fraction in (0,1]")
    if not np.isfinite(matrix).all() or not np.isfinite(error).all():
        raise ValueError("Nonfinite calibration")
    if np.linalg.cond(matrix) > 1e5 or np.linalg.norm(matrix) < 1e-8:
        raise ValueError("Unstable probe response. Check parent axes and parameter limits")
    return dict(delta=(fraction*np.linalg.solve(matrix, error)).tolist())


def swing(data):
    """Encode a smooth strand displacement in at most 16 PSD2Live translations."""
    p = np.asarray(data["vertices"], dtype=float)
    s = np.asarray(data["distance"], dtype=float)
    pin = float(data.get("pin", .10))
    amplitude = np.array([data["travel"], -float(data.get("lift",0))], dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p)<3 or s.shape != (len(p),)
            or not np.isfinite(p).all() or not np.isfinite(amplitude).all()
            or not 0 <= pin < 1 or not np.all((s>=0) & (s<=1))):
        raise ValueError("Expected finite XY vertices, distance fractions and a pin below 1")
    span = np.ptp(p, axis=0)
    if np.any(span <= 0):
        raise ValueError("Collapsed mesh")
    weights = np.maximum(0, (s-pin)/(1-pin))**1.76
    delta = weights[:,None] * amplitude
    low = delta.min(axis=0)
    operations = [dict(type="translate",delta=(low/span).tolist())]
    for axis,bits in enumerate((8,7)):
        width = np.ptp(delta[:,axis])
        if width == 0:
            continue
        levels = (1<<bits)-1
        codes = np.rint((delta[:,axis]-low[axis])/width*levels).astype(int)
        for bit in range(bits):
            # The vertex at maximum travel carries every bit.
            indices = np.flatnonzero(codes & (1 << bit)).tolist()
            offset = [0.,0.]
            offset[axis] = float(width/levels*(1 << bit)/span[axis])
            operations.append(dict(type="translate", delta=offset,
                                   selection=dict(indices=indices,soft_radius=.00001,falloff="smooth")))
    return dict(operations=operations)


def audit(data):
    """Compare each evaluated triangle with the first frame of a fixed-topology trace."""
    fps = float(data["fps"])
    tri = np.asarray(data["triangles"])
    frames = data["frames"]
    if not 0 < fps <= 1000 or len(frames) < 2 or not tri.size or tri.dtype.kind not in "iu":
        raise ValueError("Expected fps, integer triangle indices and at least two frames")
    points = np.asarray([f["vertices"] for f in frames],dtype=float).reshape(len(frames),-1,2)
    driver = np.asarray([f["driver"] for f in frames],dtype=float)
    if (tri.min() < 0 or tri.max() >= points.shape[1] or not np.isfinite(points).all()
            or driver.shape != (len(frames),) or not np.isfinite(driver).all()):
        raise ValueError("Invalid mesh indices, vertices or driver samples")
    a,b,c = points[:,tri.reshape(-1,3)].transpose(2,0,1,3)
    cross = (b-a)[:,:,0]*(c-a)[:,:,1] - (b-a)[:,:,1]*(c-a)[:,:,0]
    if np.any(np.abs(cross[0]) < 1e-8):
        raise ValueError("Degenerate triangles in baseline")
    ratio = cross / cross[0]
    run = longest = 0
    for value in driver:
        run = run+1 if abs(value) >= .99 else 0
        longest = max(longest, run)
    return dict(inverted_frames=np.flatnonzero((ratio < 0).any(axis=1)).tolist(),
                collapsed_frames=np.flatnonzero((np.abs(ratio) < .05).any(axis=1)).tolist(),
                max_travel_px=float(np.linalg.norm(points-points[0],axis=2).max()),
                longest_limit_s=longest/fps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {"fit":fit,"swing":swing,"audit":audit}
    parser.add_argument("mode",choices=["register", *modes])
    parser.add_argument("input",type=Path)
    parser.add_argument("output",nargs="?",type=Path)
    args = parser.parse_args(argv)
    try:
        if (args.mode=="register") != (args.output is not None):
            raise ValueError("Only register takes a required new output directory")
        if args.mode=="register":
            report = register(args.input,args.output)
        else:
            report = modes[args.mode](json.loads(args.input.read_text(encoding="utf8")))
        print(json.dumps(report,allow_nan=False))
        return int(bool(report.get("inverted_frames") or report.get("collapsed_frames")))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print(f"Error: {exc}",file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
