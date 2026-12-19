#!/usr/bin/env python3
"""Synthetic TIFF -> EXR regression. No user images or external test framework.

Only rawpy decoding and deliberate I/O failures are stubbed. Run from the
repository root with the prepared Python (isolated mode is also supported).
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiff_to_exr as tte  # noqa: E402

SHAPE = (64, 80)
ROI = (7, 5, 31, 29)
BASE = np.array([13247, 17869, 23491], np.uint16)


class FakeRaw:
    active = peak_active = 0

    def __init__(self, image, colors, black, flip=0):
        self.raw_image_visible = image
        self.raw_colors_visible = colors
        self.raw_pattern = np.array([[0, 1], [3, 2]])
        self.color_desc = b"RGBG"
        self.num_colors = 3
        self.black_level_per_channel = black
        self.white_level = 15872
        self.sizes = types.SimpleNamespace(flip=flip, top_margin=8, left_margin=64,
                                          crop_left_margin=64, crop_top_margin=8,
                                          crop_width=9552, crop_height=6367)

    def __enter__(self):
        FakeRaw.active += 1
        FakeRaw.peak_active = max(FakeRaw.peak_active, FakeRaw.active)
        return self

    def __exit__(self, *exc):
        FakeRaw.active -= 1


def bayer_raw(field, tile=None, green_delta=0, black=(62, 80, 62, 110)):
    h, w = field.shape
    tile = np.array([[0, 1], [3, 2]]) if tile is None else tile
    colors = np.tile(tile, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
    x, y = np.linspace(-1, 1, w)[None, :], np.linspace(-1, 1, h)[:, None]
    delta = green_delta * (1 - x*x) * (1 - y*y)
    image = np.empty((h, w), np.uint16)
    for index in range(4):
        plane = field + (delta if index == 1 else -delta if index == 3 else 0)
        mask = colors == index
        image[mask] = np.rint(black[index] + plane[mask] * (15872 - black[index])).astype(np.uint16)
    return FakeRaw(image, colors, black)


class TiffConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tiff-selftest-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.input = self.root / "input"
        self.output = self.root / "roll"
        self.input.mkdir()
        self.reference = self.input / "RGB_0001.tif"
        self.scene = self.input / "RGB_0006.tif"
        reference = np.full((*SHAPE, 3), 7000, np.uint16)
        x0, y0, x1, y1 = ROI
        reference[y0:y1, x0:x1] = BASE
        y, x = np.indices(SHAPE)
        self.pixels = (3000 + x[..., None] * 111 + y[..., None] * 77 + np.arange(3) * 300).astype(np.uint16)
        self.write(self.reference, reference)
        self.write(self.scene, self.pixels)

    @staticmethod
    def write(path, image, **kwargs):
        tifffile.imwrite(path, image, photometric="rgb", metadata=None, **kwargs)

    def argv(self, out=None, extra=(), flats=None, roi=ROI):
        args = ["--in-dir", str(self.input), "--out-dir", str(out or self.output),
                "--dmin-file", self.reference.name, "--dmin-roi", *map(str, roi),
                "--input-state", "unanchored", "--assume-consistent-scale"]
        return args + (["--no-flats"] if flats is None else ["--flats", *map(str, flats)]) + list(extra)

    def run_cli(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return tte.main(self.argv(**kwargs))

    def refuse(self, message, **kwargs):
        with self.assertRaisesRegex(SystemExit, message):
            self.run_cli(**kwargs)

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.output.iterdir() if p.is_file()}

    def test_should_anchor_noncentral_uint16_roi_and_preserve_gap_ids_orientation(self):
        source_bytes = {p: p.read_bytes() for p in (self.reference, self.scene)}
        record = self.run_cli()
        self.assertEqual(set(self.snapshot()), {"0001.exr", "0006.exr", "roll.json"})
        rgb, header = tte.rte.read_exr(self.output / "0006.exr")
        np.testing.assert_allclose(rgb, self.pixels / BASE, rtol=5.1e-4, atol=2e-6)
        self.assertLess(rgb[0, 0, 0], rgb[0, -1, 0])
        base, _ = tte.rte.read_exr(self.output / "0001.exr")
        x0, y0, x1, y1 = ROI
        np.testing.assert_array_equal(base[y0:y1, x0:x1], np.ones((y1 - y0, x1 - x0, 3)))
        with OpenEXR.File(str(self.output / "0006.exr")) as exr:
            self.assertEqual(exr.channels()["RGB"].pixels.dtype, np.float16)
        self.assertEqual(header["compression"], OpenEXR.ZIP_COMPRESSION)
        metadata = json.loads(header["capture_metadata"])
        for index, ch in enumerate("RGB"):
            expected = 1 / float(np.float32(BASE[index]) / np.float32(65535))
            self.assertEqual(record["roll_anchor"]["gain"][ch], expected)
            self.assertIsNone(metadata["capture_exposure_s"][ch])
            self.assertIsNone(metadata["iso"][ch])
        self.assertEqual(record["roll_anchor"]["roi_px"], list(ROI))
        self.assertEqual(metadata["source"]["path"], str(self.scene))
        self.assertIsNone(metadata["source"]["sensor_white_level"])
        self.assertIn("TIFF unit", record["roll_anchor"]["density_reference"])
        self.assertEqual(source_bytes, {p: p.read_bytes() for p in source_bytes})

    def test_should_isolate_subsets_and_require_declarations(self):
        self.run_cli()
        old = self.snapshot()
        self.refuse("fresh/empty", extra=("--frames", "6"))
        self.refuse("only allowed for a full roll", out=self.root / "subset", extra=("--frames", "6", "--replace"))
        subset = self.root / "subset"
        record = self.run_cli(out=subset, extra=("--frames", "6"))
        self.assertEqual({p.name for p in subset.iterdir()}, {"0006.exr", "subset.json"})
        self.assertTrue(record["subset"])
        self.assertEqual(old, self.snapshot())
        for flag in ("--assume-consistent-scale", "--input-state"):
            args = self.argv(out=self.root / "missing")
            index = args.index(flag)
            del args[index:index + (2 if flag == "--input-state" else 1)]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tte.main(args)

    def test_should_preserve_float_range_and_scale_uint8(self):
        gain = 1 / (BASE.astype(np.float32) / 65535)
        for dtype, value in ((np.float32, 2.125), (np.float64, 3.375), (np.uint8, 123)):
            with self.subTest(dtype=dtype):
                self.write(self.scene, np.full((*SHAPE, 3), value, dtype=dtype))
                destination = self.root / np.dtype(dtype).name
                self.run_cli(out=destination, extra=("--frames", "6"))
                rgb, _ = tte.rte.read_exr(destination / "0006.exr")
                expected = (value / 255 if dtype == np.uint8 else value) * gain
                np.testing.assert_allclose(rgb, np.broadcast_to(expected, rgb.shape), rtol=5.1e-4)
                if dtype != np.uint8:
                    self.assertGreater(float(rgb.min()), 1)

    def test_should_refuse_dimensions_duplicate_ids_and_bad_names_before_output(self):
        self.write(self.scene, np.zeros((65, 80, 3), np.uint16))
        self.refuse("dimensions")
        self.assertFalse(self.output.exists())
        self.write(self.scene, self.pixels)
        duplicate = self.input / "Other_6.tiff"
        self.write(duplicate, self.pixels)
        self.refuse("Duplicate numeric frame ID", extra=("--frames", "1"))
        duplicate.unlink()
        bad_name = self.input / "unnumbered.tif"
        self.write(bad_name, self.pixels)
        self.refuse("trailing numeric ID")
        self.assertFalse(self.output.exists())

    def test_should_refuse_invalid_rois_zero_saturation_and_bimodality(self):
        for roi in ((-1, 0, 31, 29), (7, 5, 81, 29), (31, 5, 7, 29), (7, 5, 20, 29)):
            with self.subTest(roi=roi):
                self.refuse("ROI.*inside", roi=roi)
        with self.assertRaisesRegex(SystemExit, "integer"):
            tte.validate_roi((7.5, 5, 31, 29), SHAPE)
        for kind in ("zero", "clipped", "bimodal"):
            data = np.broadcast_to(BASE, (*SHAPE, 3)).copy()
            x0, y0, x1, y1 = ROI
            if kind == "zero":
                data[y0:y1, x0:x1, 0] = 0
            elif kind == "clipped":
                data[y0:y1, x0:x1, 2] = 65535
            else:
                data[y0:y1, x0:(x0 + x1) // 2, 0] = 10000
                data[y0:y1, (x0 + x1) // 2:x1, 0] = 20000
            self.write(self.reference, data)
            with self.subTest(kind=kind):
                self.refuse({"zero": "positive ROI mean", "clipped": "clipped", "bimodal": "bimodal.*reselect"}[kind])
        self.assertFalse(self.output.exists())

    def test_should_refuse_anchors_invalid_numbers_and_half_overflow(self):
        metadata_cases = ({"capture_metadata": json.dumps({"pipeline": {"anchor_applied": True}})},
                          {"capture_metadata": {"roll_anchor": {"gain": {"R": 2}}}}, {"baked_into_exrs": {}})
        for metadata in metadata_cases:
            self.write(self.scene, self.pixels, description=json.dumps(metadata))
            self.refuse("existing anchor metadata")
        for value in (np.nan, np.inf, -0.01):
            data = self.pixels.astype(np.float64) / 65535
            data[-1, -1, 2] = value
            self.write(self.scene, data)
            self.refuse("nonfinite.*negative")
        self.write(self.scene, np.full((*SHAPE, 3), 20000, np.float32))
        self.refuse("half float cannot hold")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_should_refuse_non_rgb_pages_orientation_and_signed_tiff(self):
        self.write(self.scene, np.zeros((*SHAPE, 4), np.uint16))
        self.refuse("HWC3")
        tifffile.imwrite(self.scene, np.zeros((3, *SHAPE), np.uint16), photometric="rgb", planarconfig="separate", metadata=None)
        self.refuse("HWC3")
        self.write(self.scene, self.pixels, extratags=[(274, "H", 1, 6, False)])
        self.refuse("orientation must be top-left")
        self.write(self.scene, self.pixels.astype(np.int16))
        self.refuse("dtype.*unsupported")
        with tifffile.TiffWriter(self.scene) as writer:
            for _ in range(2):
                writer.write(self.pixels, photometric="rgb", metadata=None)
        self.refuse("exactly one RGB TIFF page")
        self.assertFalse(self.output.exists())

    def test_should_recover_known_tiff_vignette_after_same_reference_correction(self):
        y, x = np.meshgrid(np.linspace(-1, 1, SHAPE[0]), np.linspace(-1, 1, SHAPE[1]), indexing="ij")
        fields = np.stack([0.82 - 0.12 * x*x - 0.08 * y*y + shift * x for shift in (0.02, -0.04, 0.06)], -1)
        self.write(self.reference, (fields * np.array([0.5, 0.6, 0.7])).astype(np.float32))
        self.write(self.scene, (fields * np.array([0.2, 0.3, 0.4])).astype(np.float32))
        flats = [self.input / f"{ch}_flat.tif" for ch in "RGB"]
        for path in flats:
            self.write(path, fields.astype(np.float32))
        record = self.run_cli(flats=flats)
        rgb, _ = tte.rte.read_exr(self.output / "0006.exr")
        np.testing.assert_allclose(rgb, np.broadcast_to([0.4, 0.5, 4/7], rgb.shape), atol=3e-4)
        self.assertTrue(record["flat_field"]["applied"])
        clipped = fields.astype(np.float32)
        clipped[1:8, 1:8, 2] = 1
        self.write(flats[2], clipped)
        self.refuse("B flat.*clipped", out=self.root / "clipped", flats=flats)

    def raw_paths(self):
        paths = [self.root / f"{ch}_flat.raf" for ch in "RGB"]
        for path in paths:
            path.write_bytes(b"synthetic rawpy decoder fixture")
        return paths

    def test_should_fit_true_visible_cfa_coordinates_and_pool_both_greens(self):
        shape = (128, 160)
        y, x = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]), indexing="ij")
        field = 0.75 - 0.08*x*x - 0.04*y*y + 0.025*x - 0.02*y + 0.03*x*y
        tile = np.array([[2, 3], [1, 0]])  # visible phase differs from full-RAW pattern
        paths = self.raw_paths()
        raws = {str(path): bayer_raw(field, tile=tile, green_delta=0.08) for path in paths}
        FakeRaw.active = FakeRaw.peak_active = 0
        decoder = types.SimpleNamespace(imread=lambda path: raws[path])
        with patch.dict(sys.modules, {"rawpy": decoder}), contextlib.redirect_stdout(io.StringIO()):
            models, provenance = tte.build_flats(paths, shape, "visible")
        for index, (coeffs, degree) in enumerate(models):
            fitted = (tte.rte._poly_design(x.ravel(), y.ravel(), degree) @ coeffs).reshape(shape)
            np.testing.assert_allclose(fitted, field, atol=0.004 if index == 1 else 0.0001)
        self.assertEqual(provenance["sources"][1]["visible_cfa"], tile.tolist())
        self.assertEqual(FakeRaw.peak_active, 1)
        self.assertEqual(FakeRaw.active, 0)

    def test_should_detect_blue_raw_clipping_between_sparse_fit_samples(self):
        shape = (512, 640)
        paths = self.raw_paths()
        raws = {str(path): bayer_raw(np.full(shape, 0.7), black=(62,)*4) for path in paths}
        blue = raws[str(paths[2])]
        blue.raw_image_visible[3::4, 3::4] = 16383
        self.assertLess(int(blue.raw_image_visible[::16, ::16].max()), blue.white_level)
        decoder = types.SimpleNamespace(imread=lambda path: raws[path])
        with patch.dict(sys.modules, {"rawpy": decoder}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, "B flat.*clipped"):
                tte.build_flats(paths, shape, "visible")
        # A single hot B site is below 0.1%; it is excluded from the fit, not mistaken for broad clipping.
        blue.raw_image_visible[:] = raws[str(paths[0])].raw_image_visible
        blue.raw_image_visible[1, 1] = 16383
        with patch.dict(sys.modules, {"rawpy": decoder}), contextlib.redirect_stdout(io.StringIO()):
            models, _ = tte.build_flats(paths, shape, "visible")
        self.assertEqual(len(models), 3)

    def test_should_require_raw_geometry_and_reject_nonbayer_wrong_shape_orientation(self):
        paths = self.raw_paths()
        self.refuse("require --raw-flat-geometry visible", flats=paths)
        raw = bayer_raw(np.full(SHAPE, 0.7))
        decoder = types.SimpleNamespace(imread=lambda path: raw)
        with patch.dict(sys.modules, {"rawpy": decoder}):
            for problem in ("orientation", "shape", "nonbayer", "mono"):
                raw = bayer_raw(np.full(SHAPE, 0.7))
                if problem == "orientation":
                    raw.sizes.flip = 6
                elif problem == "shape":
                    raw.raw_image_visible = raw.raw_image_visible[:-1]
                elif problem == "nonbayer":
                    raw.raw_pattern = np.zeros((6, 6), np.uint8)
                else:
                    raw.num_colors = 1
                with self.subTest(problem=problem), self.assertRaises(SystemExit):
                    tte.build_flats(paths, SHAPE, "visible")

    def test_should_replace_whole_roll_and_refuse_unrelated_collisions(self):
        self.run_cli()
        self.refuse("already exists")
        (self.output / "note.txt").write_text("keep", encoding="utf-8")
        self.run_cli(extra=("--replace", "--roll", "renamed"))
        self.assertEqual(set(self.snapshot()), {"0001.exr", "0006.exr", "renamed.json", "note.txt"})
        destination = self.root / "unrelated"
        destination.mkdir()
        (destination / "unrelated.json").write_text('{"note":"keep"}', encoding="utf-8")
        self.refuse("collision with unrelated", out=destination, extra=("--replace",))
        untracked = self.root / "untracked"
        untracked.mkdir()
        (untracked / "0006.exr").write_bytes(b"unrelated existing image")
        self.refuse("unrelated existing EXRs", out=untracked, extra=("--replace",))
        self.assertEqual((untracked / "0006.exr").read_bytes(), b"unrelated existing image")
        self.refuse("differ from every source directory", out=self.input)

    def test_should_refuse_unowned_exrs_and_unverifiable_roll_records(self):
        self.run_cli()
        preview = self.output / "preview.exr"
        preview.write_bytes(b"unrelated preview beside a valid roll")
        old = self.snapshot()
        self.refuse("not owned by the recorded roll", extra=("--replace",))
        self.assertEqual(old, self.snapshot())
        self.assertFalse(any(p.is_dir() for p in self.output.iterdir()))
        preview.unlink()
        record_path = self.output / "roll.json"
        original = json.loads(record_path.read_text(encoding="utf-8"))
        for frames in (None, {}, [], [{"id": 6, "output": "../0006.exr"}]):
            with self.subTest(frames=frames):
                record = dict(original, frames=frames)
                record_path.write_text(json.dumps(record), encoding="utf-8")
                before = self.snapshot()
                self.refuse("cannot establish EXR ownership", extra=("--replace",))
                self.assertEqual(before, self.snapshot())

    def test_should_preserve_prior_roll_on_staged_write_failure(self):
        self.run_cli()
        old = self.snapshot()
        self.write(self.scene, self.pixels // 2)
        original = tte.write_exr
        calls = 0

        def fail_second(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("injected staged write failure")
            return original(*args)

        with patch.object(tte, "write_exr", side_effect=fail_second), self.assertRaisesRegex(OSError, "injected"):
            self.run_cli(extra=("--replace",))
        self.assertEqual(old, self.snapshot())
        self.assertFalse(any(p.is_dir() for p in self.output.iterdir()))

    def test_should_rollback_promotion_and_keep_recovery_staging(self):
        self.run_cli()
        old = self.snapshot()
        self.write(self.scene, self.pixels // 2)
        replace = os.replace
        failed = False

        def fail_second_move(source, destination):
            nonlocal failed
            source, destination = Path(source), Path(destination)
            if (not failed and source.parent.name.startswith(".export-tiff-")
                    and destination.parent == self.output and destination.name == "0006.exr"):
                failed = True
                raise OSError("injected promotion failure")
            return replace(source, destination)

        with patch.object(tte.rte.os, "replace", side_effect=fail_second_move):
            self.refuse("earlier run is back in place", extra=("--replace",))
        self.assertTrue(failed)
        self.assertEqual(old, self.snapshot())
        staging = list(self.output.glob(".export-tiff-*"))
        self.assertEqual(len(staging), 1)
        self.assertEqual({p.name for p in staging[0].iterdir()}, set(old))
        self.refuse("recovery staging/backup", extra=("--replace",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
