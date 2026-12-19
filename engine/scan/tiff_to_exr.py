#!/usr/bin/env python3
"""One already merged, linear RGB TIFF per frame; explicit roll D-min -> EXR.

No capture regrouping, demosaic, crop, rotation, exposure inference or sensor
white calibration. RAW flats use Bayer sites in full-resolution visible
coordinates; --raw-flat-geometry visible is an operator declaration, since
matching dimensions cannot establish an unknown TIFF's crop or rotation.
"""
import argparse
import datetime
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import OpenEXR
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_to_exr as rte  # noqa: E402

CLIP_FRACTION = 0.001
GAIN_CAP = 3.0
DEGREE = 4
ANCHOR_KEYS = {"rollanchor", "bakedintoexrs", "anchorapplied", "dminanchorapplied",
               "dminnormalized", "basenormalized", "anchored", "dminexrscale"}


def has_anchor(value):
    if isinstance(value, dict):
        for key, item in value.items():
            name = re.sub(r"[^a-z0-9]", "", str(key).lower())
            active = item is not None and item is not False and item != 0
            if isinstance(item, str):
                active = item.strip().lower() not in ("", "false", "no", "none", "null", "0")
            if name in ANCHOR_KEYS and active:
                return True
            if name in ("inputstate", "state") and item == "anchored":
                return True
            if has_anchor(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(has_anchor(item) for item in value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            return has_anchor(parsed)
        return bool(re.search(
            r"\banchored\b|\bfilm base\s*=\s*1\b|"
            r"\b(?:roll_anchor|baked_into_exrs|anchor_applied)\s*[:=]\s*"
            r"(?:true|1\b|\{)", value, re.IGNORECASE))
    return False


def stamp(path):
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_tiff(path):
    """Strict HWC RGB, retaining the stored top-left orientation and float range."""
    before = stamp(path)
    try:
        with tifffile.TiffFile(str(path)) as source:
            if len(source.pages) != 1 or source.pages[0].subifds:
                raise SystemExit(f"{path}: expected exactly one RGB TIFF page, without sub-IFDs")
            page = source.pages[0]
            if (len(page.shape) != 3 or page.shape[-1] != 3
                    or page.samplesperpixel != 3 or int(page.planarconfig) != 1
                    or int(page.photometric) != 2 or page.extrasamples):
                raise SystemExit(f"{path}: expected single RGB page HWC3, got {page.shape}")
            orientation = page.tags.get("Orientation")
            if orientation is not None and int(orientation.value) != 1:
                raise SystemExit(f"{path}: TIFF orientation must be top-left (1); no automatic flip/rotation")
            for tag in page.tags.values():
                if isinstance(tag.value, (str, bytes)):
                    text = tag.value.decode("utf-8", errors="replace") if isinstance(tag.value, bytes) else tag.value
                    if has_anchor(text):
                        raise SystemExit(f"{path}: existing anchor metadata in {tag.name}; supply unanchored TIFFs")
            dtype = page.dtype
            if not ((dtype.kind == "u" and dtype.itemsize in (1, 2))
                    or (dtype.kind == "f" and dtype.itemsize in (4, 8))):
                raise SystemExit(f"{path}: dtype {dtype} unsupported; use uint8/uint16 or float32/float64")
            image = page.asarray()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"{path}: TIFF read failed: {exc}") from exc
    divisor = int(np.iinfo(dtype).max) if dtype.kind == "u" else 1
    image = image.astype(np.float64 if dtype.itemsize == 8 else np.float32, copy=False)
    image /= divisor
    for row in range(0, image.shape[0], 256):
        chunk = image[row:row + 256]
        if not np.isfinite(chunk).all() or (chunk < 0).any():
            raise SystemExit(f"{path}: nonfinite (NaN/Inf) or negative TIFF values are not allowed")
    if before != stamp(path):
        raise SystemExit(f"{path}: source changed while reading; retry with stable inputs")
    return image, {"path": str(path), "dtype": str(dtype), "shape": list(image.shape),
                   "scale_divisor": divisor, "units": "relative TIFF unit white (1.0)",
                   "sensor_white_level": None, "orientation": "top-left", **before}


def same_shape(image, shape, path):
    if image.shape[:2] != shape:
        raise SystemExit(f"{path}: dimensions {image.shape[:2]} do not match reference {shape}; no crop/rescale")


def resolve_source(text, in_dir):
    path = Path(text).expanduser()
    if not path.is_absolute() and (in_dir / path).is_file():
        path = in_dir / path
    path = path.resolve()
    if not path.is_file():
        raise SystemExit(f"Source is not a file: {path}")
    return path


def discover(in_dir, flats, wanted):
    frames = {}
    for path in in_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in rte.TIFF_EXTS or path.resolve() in flats:
            continue
        match = re.search(r"([0-9]+)$", path.stem)
        if match is None:
            raise SystemExit(f"{path.name}: frame filename needs a trailing numeric ID (e.g. RGB_0001.tif)")
        number = int(match[1])
        if number in frames:
            raise SystemExit(f"Duplicate numeric frame ID {number}: {frames[number].name}, {path.name}")
        frames[number] = path.resolve()
    if not frames:
        raise SystemExit(f"No RGB TIFF frames in {in_dir}")
    if wanted is not None:
        if len(set(wanted)) != len(wanted) or set(wanted) - frames.keys():
            raise SystemExit(f"--frames: duplicate or unknown IDs; available IDs: {sorted(frames)}")
        frames = {number: frames[number] for number in wanted}
    return dict(sorted(frames.items()))


def preflight(frames, reference):
    records, shape = {}, None
    for path in dict.fromkeys([reference, *frames.values()]):
        image, info = read_tiff(path)
        shape = shape or image.shape[:2]
        same_shape(image, shape, path)
        records[path] = info
        del image
    return shape, records


def check_clipping(count, total, label):
    fraction = count / total if total else 1.0
    if fraction >= CLIP_FRACTION:
        raise SystemExit(f"{label}: clipped/at or beyond the white threshold in {fraction:.3%} of selected pixels "
                         f"(limit {CLIP_FRACTION:.3%}); reshoot the flat or reselect an unsaturated D-min ROI")
    return fraction


def sample_step(shape):
    return max(2, 2 * math.ceil(math.sqrt(math.prod(shape) / 50000) / 2))


def fit_points(x, y, z, shape, label):
    h, w = shape
    design = rte._poly_design(x / max(w - 1, 1) * 2 - 1,
                              y / max(h - 1, 1) * 2 - 1, DEGREE)
    mask = np.isfinite(z) & (z > 0) & (z < 1)
    if mask.sum() < design.shape[1] * 4:
        raise SystemExit(f"{label}: too few positive, unclipped flat samples for degree-{DEGREE} fit")
    for _ in range(2):
        coeffs, _, rank, _ = np.linalg.lstsq(design[mask], z[mask], rcond=None)
        if rank != design.shape[1]:
            raise SystemExit(f"{label}: flat samples do not span a two-dimensional polynomial")
        residual = z - design @ coeffs
        sigma = np.std(residual[mask])
        trimmed = mask & (np.abs(residual) < 3.0 * sigma)
        if sigma <= 0 or trimmed.sum() == mask.sum() or trimmed.sum() < design.shape[1] * 4:
            break
        mask = trimmed
    grid_y, grid_x = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 65), indexing="ij")
    model = rte._poly_design(grid_x.ravel(), grid_y.ravel(), DEGREE) @ coeffs
    if not np.isfinite(model).all() or model.min() <= 0:
        raise SystemExit(f"{label}: fitted flat is nonpositive/nonfinite; reshoot a usable flat")
    return coeffs, DEGREE


def raw_flat_points(raw, shape, channel, label):
    image, colors = raw.raw_image_visible, raw.raw_colors_visible
    if image.ndim != 2 or image.shape != shape:
        raise SystemExit(f"{label}: RAW visible dimensions {image.shape} must exactly match TIFF {shape}")
    if getattr(raw.sizes, "flip", None) != 0:
        raise SystemExit(f"{label}: RAW orientation must declare flip=0; rotation/mirroring is unsupported")
    pattern = raw.raw_pattern
    if (pattern is None or np.shape(pattern) != (2, 2) or raw.num_colors not in (3, 4)
            or colors is None or colors.shape != shape):
        raise SystemExit(f"{label}: need a Bayer RAW with a 2x2 CFA and visible color map; mono/non-Bayer unsupported")
    desc = raw.color_desc.decode("ascii") if isinstance(raw.color_desc, bytes) else str(raw.color_desc)
    tile = colors[:2, :2]
    if any(int(index) >= len(desc) for index in tile.ravel()):
        raise SystemExit(f"{label}: invalid CFA color indices")
    letters = sorted(desc[int(index)] for index in tile.ravel())
    if letters != ["B", "G", "G", "R"]:
        raise SystemExit(f"{label}: visible CFA is not Bayer RGBG")
    white, black = float(raw.white_level), np.asarray(raw.black_level_per_channel, np.float64)
    if (not np.isfinite(white) or white <= 0 or int(tile.max()) >= len(black)
            or not np.isfinite(black).all() or (black < 0).any() or (black >= white).any()):
        raise SystemExit(f"{label}: invalid calibrated RAW black/white levels")
    step, selected, clipped, total = sample_step(shape), [], 0, 0
    for cy in range(2):
        for cx in range(2):
            index = int(tile[cy, cx])
            for row in range(cy, shape[0], 256):
                if not np.all(colors[row:row + 256:2, cx::2] == index):
                    raise SystemExit(f"{label}: visible CFA color map is not a repeating 2x2 Bayer pattern")
                if desc[index] == channel:
                    sites = image[row:row + 256:2, cx::2]
                    clipped += int(np.count_nonzero(sites >= white))
                    total += sites.size
            if desc[index] == channel:
                selected.append((index, cy, cx))
    fraction = check_clipping(clipped, total, label)
    points = []
    for index, cy, cx in selected:
        y, x = np.meshgrid(np.arange(cy, shape[0], step), np.arange(cx, shape[1], step), indexing="ij")
        z = (image[y, x].astype(np.float64) - black[index]) / (white - black[index])
        points.append((x.ravel(), y.ravel(), z.ravel()))
    x, y, z = (np.concatenate([point[i] for point in points]) for i in range(3))
    return x, y, z, {"kind": "Bayer RAW", "visible_shape": list(shape),
                      "visible_cfa": tile.tolist(), "color_desc": desc,
                      "black_level_per_channel": black.tolist(), "white_level": white,
                      "selected_channel": channel, "sample_count": int(z.size),
                      "clipped_fraction": fraction, "geometry": "visible; no secondary crop or auto-flip"}


def build_flats(paths, shape, geometry):
    if not paths:
        return None, {"applied": False, "sources": []}
    if any(path.suffix.lower() not in rte.TIFF_EXTS for path in paths) and geometry != "visible":
        raise SystemExit("RAW flats require --raw-flat-geometry visible: confirm the TIFF has the identical "
                         "full-resolution visible crop and orientation; dimensions alone cannot prove this")
    models, records = [], []
    for index, path in enumerate(paths):
        before = stamp(path)
        label = f"{path.name} ({'RGB'[index]} flat)"
        if path.suffix.lower() in rte.TIFF_EXTS:
            image, info = read_tiff(path)
            same_shape(image, shape, path)
            plane = image[..., index]
            fraction = check_clipping(int(np.count_nonzero(plane >= 1)), plane.size, label)
            y, x = np.meshgrid(np.arange(0, shape[0], sample_step(shape)),
                               np.arange(0, shape[1], sample_step(shape)), indexing="ij")
            z = plane[y, x].astype(np.float64).ravel()
            x, y = x.ravel(), y.ravel()
            del plane, image
            info.update(kind="RGB TIFF", selected_channel="RGB"[index], clipped_fraction=fraction,
                        sample_count=int(z.size))
        else:
            if path.suffix.lower() not in rte.RAW_EXTS:
                raise SystemExit(f"{path}: unsupported RAW flat extension")
            import rawpy
            with rawpy.imread(str(path)) as raw:
                x, y, z, info = raw_flat_points(raw, shape, "RGB"[index], label)
            info.update(path=str(path), **before)
        models.append(fit_points(x, y, z, shape, label))
        del x, y, z
        if before != stamp(path):
            raise SystemExit(f"{path}: flat source changed while fitting")
        coeffs, degree = models[-1]
        info.update(coefficients=coeffs.tolist(), degree=degree)
        records.append(info)
        rte.report_gain(label, coeffs, degree, shape, max_gain=GAIN_CAP)
    return models, {"applied": True, "sources": records, "gain_cap": GAIN_CAP,
                    "rule": "spatial polynomial normalized to its peak; no exposure correction"}


def correct_flats(image, models):
    if models:
        for index, (coeffs, degree) in enumerate(models):
            gain = rte.eval_flat_gain(coeffs, degree, *image.shape[:2], max_gain=GAIN_CAP, chunk_rows=64)
            image[..., index] *= gain
            del gain
    return image


def validate_roi(roi, shape):
    if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in roi):
        raise SystemExit("D-min ROI requires four integer pixel coordinates X0 Y0 X1 Y1")
    x0, y0, x1, y1 = roi
    h, w = shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and x1 - x0 >= 16 and y1 - y0 >= 16):
        raise SystemExit(f"D-min ROI {list(roi)} must be inside {w}x{h}, ordered and at least 16x16; no clamping")
    return tuple(int(v) for v in roi)


def roi_planes(image, roi):
    x0, y0, x1, y1 = validate_roi(roi, image.shape[:2])
    return {ch: image[y0:y1, x0:x1, i].ravel() for i, ch in enumerate("RGB")}


def pick_roi(image, reference, family):
    h, w = image.shape[:2]
    downsample = max(1, min(8, min(h, w) // 64))
    small = image[::downsample, ::downsample].astype(np.float64).mean(-1)
    floor = max(1e-9, float(np.percentile(small[small > 0], 0.1)) if (small > 0).any() else 1e-9)
    preview = np.log10(np.maximum(small, floor))
    x0, y0 = max(0, (w - max(16, w // 2)) // 2), max(0, (h - max(16, h // 2)) // 2)
    initial = validate_roi((x0, y0, w - x0, h - y0), (h, w))
    picker = rte.RoiPicker(f"D-min: {reference.name} — {rte.FAMILY_PATCHES[family][0]}",
                           preview, (h, w), downsample, initial, None,
                           lambda box: roi_planes(image, box))
    return validate_roi(picker.run(), (h, w))


def measure_reference(reference, info, models, args, json_name):
    image, current = read_tiff(reference)
    if current != info:
        raise SystemExit(f"{reference}: reference changed since preflight")
    # Retain only saturation bits while correcting the large reference in place.
    clipped = np.zeros(image.shape[:2], np.uint8)
    for row in range(0, image.shape[0], 256):
        for index in range(3):
            clipped[row:row + 256] |= (image[row:row + 256, :, index] >= 1).astype(np.uint8) << index
    correct_flats(image, models)
    roi = pick_roi(image, reference, args.film_family) if args.pick_dmin_roi else validate_roi(args.dmin_roi, image.shape[:2])
    x0, y0, x1, y1 = roi
    stats, gains = {}, {}
    for index, (ch, values) in enumerate(roi_planes(image, roi).items()):
        fraction = check_clipping(int(np.count_nonzero(clipped[y0:y1, x0:x1] & (1 << index))),
                                  values.size, f"D-min {ch} ROI (TIFF unit white = 1)")
        if not np.isfinite(values).all() or (values < 0).any():
            raise SystemExit(f"D-min {ch}: corrected ROI is nonfinite/negative; reselect a usable base patch")
        if rte.bimodality(values):
            raise SystemExit(f"D-min {ch} ROI is bimodal (mixed populations); reselect a clean, uniform base patch")
        mean, std, used = rte.robust_stats(values, f"D-min {ch}")
        gain = 1 / mean if mean > 0 else math.inf
        if not (math.isfinite(mean) and mean > 0 and math.isfinite(gain) and gain <= np.finfo(np.float32).max):
            raise SystemExit(f"D-min {ch}: need a finite positive ROI mean and representable gain; reselect clear base (mean={mean})")
        gains[ch] = gain
        stats[ch] = {"mean": mean, "std": std, "pixels": int(values.size), "used_pixels": used,
                     "bimodal": False, "saturated_fraction": fraction}
    return {"source": info, "roi_px": list(roi), "stats": stats, "gain": gains,
            "dmin_exr_scale": {ch: -math.log10(stats[ch]["mean"]) for ch in "RGB"},
            "density_reference": "flat-corrected relative TIFF unit white, not sensor white",
            "anchor_json": json_name, "rule": "multiply each channel by exactly 1 / its trimmed D-min ROI mean"}


def output_state(out_dir, ignore=None):
    return {p.name: (p.is_dir(), *stamp(p).values()) for p in out_dir.iterdir() if p != ignore} if out_dir.exists() else {}


def recorded_exrs(anchors):
    owned = set()
    for path in anchors:
        problem = f"{path}: cannot establish EXR ownership from the recorded roll"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SystemExit(problem) from error
        frames = record.get("frames") if isinstance(record, dict) else None
        if (not isinstance(record, dict) or record.get("generator") != "tiff_to_exr.py"
                or not isinstance(frames, list) or not frames):
            raise SystemExit(problem)
        names = []
        for frame in frames:
            number = frame.get("id") if isinstance(frame, dict) else None
            if (type(number) is not int or number < 0
                    or frame.get("output") != f"{number:04d}.exr"):
                raise SystemExit(problem)
            names.append(frame["output"].casefold())
        if len(names) != len(set(names)):
            raise SystemExit(problem)
        owned.update(names)
    return owned


def prepare_output(args, frames, sources):
    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir in {Path(args.in_dir).expanduser().resolve(), *(p.parent for p in sources)}:
        raise SystemExit("--out-dir must differ from every source directory; use a separate roll folder")
    roll = args.roll or out_dir.name
    if (not roll or roll.startswith(".") or roll[-1:] in (" ", ".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', roll)):
        raise SystemExit("--roll must be one non-hidden filename component")
    if args.frames is not None and args.replace:
        raise SystemExit("--replace is only allowed for a full roll; --frames requires a fresh output directory")
    if out_dir.exists() and not out_dir.is_dir():
        raise SystemExit(f"Not an output directory: {out_dir}")
    state = output_state(out_dir)
    if args.frames is not None and state:
        raise SystemExit("--frames requires a fresh/empty output directory to keep subset anchors isolated")
    if any(name.startswith((".export-", ".previous-")) for name in state):
        raise SystemExit(f"{out_dir}: recovery staging/backup exists; inspect it before another conversion")
    earlier = []
    if state:
        earlier = sorted(p for p in out_dir.iterdir() if p.suffix.lower() == ".exr" and p.is_file())
        anchors = rte.anchor_records(out_dir)
        if earlier and not anchors:
            raise SystemExit(f"{out_dir}: unrelated existing EXRs have no roll anchor record; refusing replacement")
        owned = recorded_exrs(anchors)
        unowned = [path.name for path in earlier if path.name.casefold() not in owned]
        if unowned:
            raise SystemExit(f"{out_dir}: EXRs not owned by the recorded roll: {', '.join(unowned)}; "
                             "nothing replaced")
        earlier += anchors
    if earlier and not args.replace:
        raise SystemExit(f"{out_dir}: a roll already exists; use --replace for a complete roll replacement")
    expected = {f"{number:04d}.exr" for number in frames} | {f"{roll}.json"}
    earlier_names = {p.name.casefold() for p in earlier}
    for name in state:
        if name.casefold() in {n.casefold() for n in expected} and name.casefold() not in earlier_names:
            raise SystemExit(f"Output collision with unrelated existing file/directory: {out_dir / name}")
    return out_dir, roll, earlier, state, expected


def write_exr(path, image, description, anchor):
    for row in range(0, image.shape[0], 256):
        image[row:row + 256] = rte.apply_anchor(image[row:row + 256], anchor)
    half = rte.to_half(image, path.name, anchor)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage,
              "capture_metadata": json.dumps(description, allow_nan=False)}
    with OpenEXR.File(header, {"RGB": half}) as output:
        output.write(str(path))


def convert(args):
    in_dir = Path(args.in_dir).expanduser().resolve()
    if not in_dir.is_dir():
        raise SystemExit(f"Not an input directory: {in_dir}")
    reference = resolve_source(args.dmin_file, in_dir)
    flats = [resolve_source(path, in_dir) for path in args.flats] if args.flats else []
    if reference in flats:
        raise SystemExit("D-min reference cannot also be a flat")
    frames = discover(in_dir, set(flats), args.frames)
    sources = {reference, *frames.values(), *flats}
    out_dir, roll, earlier, state, expected = prepare_output(args, frames, sources)
    shape, records = preflight(frames, reference)
    models, flat_record = build_flats(flats, shape, args.raw_flat_geometry)
    anchor = measure_reference(reference, records[reference], models, args, f"{roll}.json")
    common = {"generator": "tiff_to_exr.py", "kind": "merged_linear_rgb_tiff", "roll": roll,
              "film_family": args.film_family, "input_state": args.input_state,
              "operator_assumptions": {"linear_unanchored_tiffs": True, "consistent_upstream_scale": True,
                                       "raw_flat_geometry": args.raw_flat_geometry,
                                       "geometry_note": "matching dimensions cannot prove the unknown TIFF crop/rotation"},
              "capture_exposure_s": {ch: None for ch in "RGB"}, "iso": {ch: None for ch in "RGB"},
              "f_number": {ch: None for ch in "RGB"}, "capture_metadata_status": "unknown; no exposure normalization inferred",
              "values": "linear RGB relative to the explicit roll D-min (base=1); values above 1 retained",
              "input_units": "relative TIFF unit white; not calibrated sensor white", "horizontal_flip": False,
              "flat_field": flat_record, "roll_anchor": anchor}
    record = {**common, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "shape": [*shape, 3], "output": {"dtype": "float16", "compression": "ZIP"},
              "subset": args.frames is not None,
              "frames": [{"id": number, "output": f"{number:04d}.exr", "source": records[path]}
                         for number, path in frames.items()],
              "dmin_exr_scale": anchor["dmin_exr_scale"],
              "baked_into_exrs": {"gain": anchor["gain"], "note": "applied once to every listed EXR; do not anchor again"}}
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export-tiff-", dir=out_dir))
    try:
        for number, path in frames.items():
            image, info = read_tiff(path)
            if info != records[path]:
                raise SystemExit(f"{path}: source changed since preflight")
            correct_flats(image, models)
            write_exr(staging / f"{number:04d}.exr", image, {**common, "frame_id": number, "source": info}, anchor)
            del image
            print(f"{path.name} -> {number:04d}.exr ({shape[1]}x{shape[0]}, ZIP half-float, base=1)", flush=True)
        (staging / f"{roll}.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        if ({p.name for p in staging.iterdir()} != expected
                or any(not p.is_file() or p.stat().st_size == 0 for p in staging.iterdir())):
            raise SystemExit("Staged roll is incomplete or contains unexpected files; nothing published")
        for info in [*records.values(), *flat_record["sources"]]:
            if stamp(Path(info["path"])) != {key: info[key] for key in ("size_bytes", "mtime_ns")}:
                raise SystemExit(f"{info['path']}: source changed during conversion")
        if output_state(out_dir, staging) != state:
            raise SystemExit("Output directory changed during conversion; nothing published")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    # Outside the cleanup block: failed promotion may need BOTH hidden sets for recovery.
    try:
        rte.promote(staging, out_dir, earlier)
    except BaseException:
        print(f"Publication failed; retain recovery staging/backup in {out_dir} (staging {staging}).", flush=True)
        raise
    print(f"Wrote {out_dir / (roll + '.json')}")
    return record


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--in-dir", required=True, help="folder of already merged LINEAR RGB TIFFs; trailing numeric IDs required, gaps allowed")
    result.add_argument("--out-dir", required=True, help="separate roll output folder; cannot be a source folder")
    result.add_argument("--roll", help="roll ID / JSON basename (default: output folder name)")
    result.add_argument("--film-family", choices=("negative", "reversal"), default="negative", help="negative: unexposed base; reversal: clear light-struck leader (default: negative)")
    result.add_argument("--dmin-file", required=True, help="explicit per-roll D-min TIFF path or input basename; same dimensions as selected frames")
    roi = result.add_mutually_exclusive_group(required=True)
    roi.add_argument("--dmin-roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"), help="strict pixel bounds, exclusive X1/Y1, minimum 16x16; unsaturated, uniform base patch")
    roi.add_argument("--pick-dmin-roi", action="store_true", help="pick ROI in corrected log preview with existing RGB histogram; bimodal ROI is refused")
    flats = result.add_mutually_exclusive_group(required=True)
    flats.add_argument("--flats", nargs=3, metavar=("R", "G", "B"), help="matching-geometry R/G/B Bayer RAW or RGB TIFF flats; selected pixels >= white at fraction >=0.001 are refused before fitting")
    flats.add_argument("--no-flats", action="store_true", help="explicitly omit spatial vignette correction")
    result.add_argument("--raw-flat-geometry", choices=("visible",), help="required for RAW flats: TIFF matches raw_image_visible, unrotated/full resolution; dimensions alone do not prove crop/rotation")
    result.add_argument("--frames", type=int, nargs="+", metavar="ID", help="optional numeric-ID subset; requires fresh/empty output folder, incompatible with --replace")
    result.add_argument("--input-state", choices=("unanchored",), required=True, help="declare LINEAR TIFF values have not already been normalized to a film base; detected anchors are always refused")
    result.add_argument("--assume-consistent-scale", action="store_true", required=True, help="acknowledge unknown upstream exposure/ISO and assume identical TIFF scale across the roll and reference")
    result.add_argument("--replace", action="store_true", help="replace only EXRs owned by an earlier tiff_to_exr JSON frame manifest after full-roll staging; unrecorded EXRs are refused")
    result.epilog = ("Integers divide by dtype max; float32/64 values are preserved (including >1). "
                     "Reference ROI / TIFF flats must be below TIFF unit white=1 (not sensor white). "
                     "RAW flats check all selected CFA pixels against LibRaw white before black subtraction. "
                     "Vignette fit: robust degree-4 polynomial, peak-normalized gain capped at 3. "
                     "No prompts except the requested ROI picker; EXR overflow is refused.")
    return result


def main(argv=None):
    return convert(parser().parse_args(argv))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
