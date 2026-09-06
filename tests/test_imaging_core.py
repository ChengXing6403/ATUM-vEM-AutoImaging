import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import tifffile


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import RoiIdentEllPoly as selector
import stage_controller as controller
from project_management import (
    ACQUISITION_STITCH_DEFAULTS,
    STITCH_DEFAULTS_VERSION,
    ProjectManager,
    apply_acquisition_stitch_defaults,
    next_section_number,
    rollback_candidates,
    rollback_from_section,
    write_section_manifest,
)
from stitch_tiles import (
    build_parser,
    create_legacy_folder_manifest,
    create_native_preview,
    resolve_registration_mode,
    run_all_options,
    run_mask_inset_sweep,
    stitch_manifest,
)
from tiff_viewer import TiffImageSource, discover_tiffs


class ExternalAutofocusTests(unittest.TestCase):
    def setUp(self):
        selector.SCREEN_W = 1000
        selector.SCREEN_H = 1000
        selector.AUTOFOCUS_MARGIN_PX = 0.0
        selector.selected_rois.clear()

    def test_external_box_is_saved_in_overview_frame_and_maps_back(self):
        imaging = selector.make_rectangle((500, 500), 200, 100, 30, role="imaging")
        autofocus = selector.make_rectangle((750, 200), 80, 60, 10, role="autofocus")
        selector.selected_rois.extend([imaging, autofocus])
        valid, reason = selector.autofocus_region_valid(autofocus)
        self.assertTrue(valid, reason)

        profile = selector.autofocus_profile_from_rois(imaging, autofocus)
        self.assertEqual(profile["version"], 2)
        geometry = [{
            "Rectangle": {
                "Offset": {"X": {"Value": 0.0}, "Y": {"Value": 0.0}},
                "Width": {"Value": 0.2},
                "Height": {"Value": 0.1},
                "Rotation": {"Value": 30.0},
            }
        }]
        mapped = controller.autofocus_rectangle_normalized(geometry, profile=profile)
        self.assertAlmostEqual(mapped["offset_x"], 0.25, places=6)
        self.assertAlmostEqual(mapped["offset_y"], 0.30, places=6)
        self.assertAlmostEqual(mapped["width"], 0.08, places=6)
        self.assertAlmostEqual(mapped["height"], 0.06, places=6)
        self.assertAlmostEqual(mapped["rotation_deg"], 10.0, places=6)

    def test_overlap_with_imaging_roi_is_rejected(self):
        imaging = selector.make_rectangle((500, 500), 300, 200, 25, role="imaging")
        autofocus = selector.make_rectangle((500, 500), 30, 30, 0, role="autofocus")
        selector.selected_rois.extend([imaging, autofocus])
        valid, _ = selector.autofocus_region_valid(autofocus)
        self.assertFalse(valid)

    def test_external_offset_is_not_skewed_by_non_square_overview(self):
        selector.SCREEN_W = 1200
        selector.SCREEN_H = 800
        imaging = selector.make_rectangle((600, 400), 240, 80, 90, role="imaging")
        autofocus = selector.make_rectangle((600, 200), 100, 60, 20, role="autofocus")
        profile = selector.autofocus_profile_from_rois(imaging, autofocus)
        geometry = [{
            "Rectangle": {
                "Offset": {"X": {"Value": 0.0}, "Y": {"Value": 0.0}},
                "Width": {"Value": 0.2},
                "Height": {"Value": 0.1},
                "Rotation": {"Value": 90.0},
            }
        }]
        mapped = controller.autofocus_rectangle_normalized(geometry, profile=profile)
        self.assertAlmostEqual(mapped["offset_x"], 0.0, places=6)
        self.assertAlmostEqual(mapped["offset_y"], 0.25, places=6)

    def test_mapped_af_outside_later_overview_is_warning_not_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            old_region_path = controller.autofocus_region_path
            old_qa_folder = controller.qa_folder
            old_fov = controller.FOVO
            old_params = controller.UI_PARAMS
            controller.autofocus_region_path = str(temporary_path / "autofocus_region.json")
            controller.qa_folder = str(temporary_path / "qa")
            controller.FOVO = 100.0
            controller.UI_PARAMS = {"autofocus_roi_margin_um": 0.0}
            profile = {
                "version": 2,
                "offset_x_overview_fraction": 0.75,
                "offset_y_overview_fraction": 0.0,
                "width_overview_fraction": 0.20,
                "height_overview_fraction": 0.20,
                "relative_rotation_deg": 0.0,
            }
            Path(controller.autofocus_region_path).write_text(
                json.dumps(profile), encoding="utf-8"
            )
            geometry = [{
                "Rectangle": {
                    "Offset": {"X": {"Value": 0.0}, "Y": {"Value": 0.0}},
                    "Width": {"Value": 0.2},
                    "Height": {"Value": 0.2},
                    "Rotation": {"Value": 0.0},
                }
            }]
            image = np.full((200, 300), 1000, dtype=np.uint16)
            logger = controller.Logger("af_warning.log", temporary)
            try:
                result = controller.validate_and_save_autofocus_qa(
                    image, geometry, 2, logger
                )
                qa_path = Path(controller.qa_folder) / "af_region_00002.tif"
                qa_image = cv2.imread(str(qa_path), cv2.IMREAD_UNCHANGED)
                log_text = (temporary_path / "af_warning.log").read_text(encoding="utf-8")
            finally:
                controller.autofocus_region_path = old_region_path
                controller.qa_folder = old_qa_folder
                controller.FOVO = old_fov
                controller.UI_PARAMS = old_params

            self.assertTrue(result)
            self.assertIsNotNone(qa_image)
            self.assertGreater(qa_image.shape[1], image.shape[1])
            self.assertIn("will continue with the saved geometry", log_text)
            self.assertIn("outside_overview=True", log_text)


class MosaicGeometryTests(unittest.TestCase):
    def test_overlap_is_relative_to_each_tile_axis(self):
        controller.UI_PARAMS = {
            "mosaic_overlap_x_percent": 10.0,
            "mosaic_overlap_y_percent": 20.0,
            "autofocus_policy": "external_overview_only",
        }
        tiles = controller.build_mosaic_tiles_real(0, 0, 100, 80, 27, 3, 2)
        self.assertEqual(len(tiles), 12)
        self.assertEqual({round(tile[4], 8) for tile in tiles}, {27})
        tile_w, tile_h = tiles[0][2], tiles[0][3]
        self.assertAlmostEqual(4 * tile_w - 3 * 0.10 * tile_w, 100.0, places=7)
        self.assertAlmostEqual(3 * tile_h - 2 * 0.20 * tile_h, 80.0, places=7)

    def test_external_policy_removes_per_tile_afas(self):
        controller.UI_PARAMS = {"autofocus_policy": "external_overview_only"}
        tile = {"tile_w_um": 40, "tile_h_um": 30, "tile_rot_deg": 18}
        command = controller.build_centered_tile_roi_json(tile)
        self.assertNotIn("BeamTuningSettings", command["StackImage"]["Settings"])
        controller.UI_PARAMS = {"autofocus_policy": "legacy_tile_local"}
        command = controller.build_centered_tile_roi_json(tile)
        self.assertIn("BeamTuningSettings", command["StackImage"]["Settings"])


class FullOverviewMatchingTests(unittest.TestCase):
    def test_full_overview_affine_carries_rotated_roi(self):
        previous = np.zeros((1000, 1000), dtype=np.uint8)
        current = np.zeros_like(previous)
        previous_roi = ((300.0, 600.0), (500.0, 400.0))
        affine = np.asarray([[1.0, 0.0, 30.0], [0.0, 1.0, 20.0]])

        original_stitch = controller.stitch_images
        original_draw = controller.draw_overlay
        controller.stitch_images = lambda *args, **kwargs: (
            None,
            None,
            False,
            (0, 0),
            {"Inlier Count": 25, "Inlier Ratio": 0.8},
            affine,
        )
        controller.draw_overlay = lambda *args, **kwargs: None
        controller.UI_PARAMS = {"full_overview_scale": 0.5}
        logger = controller.Logger("matching.log", tempfile.gettempdir())
        try:
            top_left, bottom_right, rotation, good, data = controller.full_overview_matching(
                previous,
                current,
                previous_roi,
                30.0,
                2,
                logger,
            )
        finally:
            controller.stitch_images = original_stitch
            controller.draw_overlay = original_draw

        self.assertTrue(good)
        self.assertAlmostEqual(top_left[0], 330.0, places=5)
        self.assertAlmostEqual(top_left[1], 580.0, places=5)
        self.assertAlmostEqual(bottom_right[0], 530.0, places=5)
        self.assertAlmostEqual(bottom_right[1], 380.0, places=5)
        self.assertAlmostEqual(rotation, 30.0, places=5)
        self.assertEqual(data["Inlier Count"], 25)


class ProjectStateTests(unittest.TestCase):
    def test_rollback_from_one_quarantines_legacy_overview_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = ProjectManager(Path(temporary) / "data").active()
            invalid = project.overview / "overview_0.tif"
            invalid.write_bytes(b"legacy invalid section")
            self.assertIn("overview_images/overview_0.tif", rollback_candidates(project, 1))
            report = rollback_from_section(project, 1)
            self.assertFalse(invalid.exists())
            self.assertIn("overview_images/overview_0.tif", report["moved"])
            self.assertEqual(report["next_section"], 1)

    def test_inclusive_rollback_is_recoverable_and_restarts_same_section(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ProjectManager(Path(temporary) / "data")
            project = manager.active()
            for section in (1, 2, 3):
                (project.overview / f"overview_{section}.tif").write_bytes(b"image")
                (project.metadata / f"metadata_overview_{section}.tif.npz").write_bytes(b"metadata")
                write_section_manifest(
                    project, section, "complete" if section != 2 else "prepared"
                )
            tile_dir = project.acquired / "section_00002"
            tile_dir.mkdir(parents=True, exist_ok=True)
            (tile_dir / "tile_00001.tif").write_bytes(b"tile")
            (tile_dir / "tile_manifest.json").write_text("{}", encoding="utf-8")
            self.assertIn("overview_images/overview_2.tif", rollback_candidates(project, 2))
            self.assertIn(
                "Aquired_ROI/section_00002/tile_00001.tif",
                rollback_candidates(project, 2),
            )
            report = rollback_from_section(project, 2)
            self.assertEqual(report["next_section"], 2)
            self.assertTrue((project.overview / "overview_1.tif").exists())
            self.assertFalse((project.overview / "overview_2.tif").exists())
            self.assertFalse((project.overview / "overview_3.tif").exists())
            self.assertFalse(tile_dir.exists())
            self.assertTrue(Path(report["trash_path"], "rollback_report.json").exists())
            self.assertIn(
                "Aquired_ROI/section_00002/tile_00001.tif", report["moved"]
            )
            self.assertEqual(next_section_number(project), 2)

    def test_project_switch_is_blocked_during_prepared_section(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ProjectManager(Path(temporary) / "data")
            first = manager.active()
            second = manager.create("Second")
            manager.set_active(first.project_id)
            first.state_file("section_context.json").write_text(
                json.dumps({"section_number": 4, "roi_geometries": [{"Rectangle": {}}]}),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                manager.set_active(second.project_id)
            self.assertEqual(manager.active().project_id, first.project_id)

    def test_tile_journal_advances_only_after_correlated_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ProjectManager(Path(temporary) / "data")
            project = manager.active()
            controller.ACTIVE_PROJECT = project
            controller.tile_state_path = str(project.state_file("tile_state.json"))
            controller.stage_position_path = str(project.state_file("last_stage_position.json"))
            controller.event_journal_path = str(project.state_file("events.jsonl"))
            controller.stig_counter_path = str(project.state_file("stig_counter.txt"))
            controller.skip_counter_path = str(project.state_file("skip_counter.txt"))
            controller.section_context_path = str(project.state_file("section_context.json"))
            controller.UI_PARAMS = {
                "mosaic_split_x": 1,
                "mosaic_split_y": 0,
                "mosaic_overlap_x_percent": 10.0,
                "mosaic_overlap_y_percent": 10.0,
                "autofocus_policy": "external_overview_only",
                "stage_position_tolerance_um": 2.0,
            }
            controller.FOVO = 100.0
            controller.FOVR = 100.0
            controller.PIXELCR = 100
            controller.write_last_stage_position_m(0.0, 0.0)
            logger = controller.Logger("test.log", str(project.logs))
            geometry = [{
                "Rectangle": {
                    "Offset": {"X": {"Value": 0.0}, "Y": {"Value": 0.0}},
                    "Width": {"Value": 1.0},
                    "Height": {"Value": 0.5},
                    "Rotation": {"Value": 0.0},
                }
            }]
            first_move = controller.maybe_initialize_tile_loop(
                geometry, 1, logger, str(project.acquired)
            )
            self.assertIn("Reposition", first_move)
            state = controller.read_tile_state()
            first_tile = state["tiles"][0]
            # Simulate monitor edits between Rhodium callbacks. The active run
            # must retain its journaled settings.
            controller.FOVR = 333.0
            controller.PIXELCR = 999
            controller.UI_PARAMS["autofocus_policy"] = "legacy_tile_local"
            image_command = controller.handle_active_tile_loop(
                "Reposition", "", 2, logger, str(project.metadata), str(project.acquired),
                first_tile["stage_x_m"], first_tile["stage_y_m"],
            )
            self.assertIn("StackImage", image_command)
            settings = image_command["StackImage"]["Settings"]
            self.assertNotIn("BeamTuningSettings", settings)
            self.assertEqual(settings["Image"]["Beam"]["Fov"]["Value"], 100.0)
            self.assertEqual(
                settings["Image"]["Protocol"]["SimpleImagingContext"]["PixelCount"],
                100,
            )

            original_fetch = controller.fetch_image_array_from_dms
            controller.fetch_image_array_from_dms = lambda image_id, log: np.full((50, 55), 123, np.uint16)
            try:
                second_move = controller.handle_active_tile_loop(
                    "GrabImage", "image-one", 3, logger,
                    str(project.metadata), str(project.acquired),
                )
            finally:
                controller.fetch_image_array_from_dms = original_fetch
            self.assertIn("Reposition", second_move)
            state = controller.read_tile_state()
            self.assertEqual(state["tile_index"], 1)
            self.assertEqual(state["tiles"][0]["image_id"], "image-one")
            self.assertEqual(state["tiles"][0]["status"], "saved")

            rejected = controller.handle_active_tile_loop(
                "GrabImage", "image-one", 4, logger,
                str(project.metadata), str(project.acquired),
            )
            self.assertEqual(rejected["Status"]["Command"], "Fail")
            self.assertEqual(controller.read_tile_state()["phase"], "paused_error")


class StitchingTests(unittest.TestCase):
    def test_registration_defaults_to_sift_for_sweep_and_normal_cli(self):
        self.assertEqual(
            resolve_registration_mode(None, mask_inset_sweep=True), "sift"
        )
        self.assertEqual(
            resolve_registration_mode(None, mask_inset_sweep=False), "sift"
        )
        self.assertEqual(
            resolve_registration_mode("fast", mask_inset_sweep=True), "fast"
        )

    def test_acquisition_stitch_defaults_migrate_once_and_preserve_custom_values(self):
        legacy = {
            "stitch_blend": "feather",
            "stitch_registration": "stage",
            "stitch_overlap_search": "expected",
            "stitch_mask_inset_px": 0.0,
        }
        apply_acquisition_stitch_defaults(legacy)
        for key, value in ACQUISITION_STITCH_DEFAULTS.items():
            self.assertEqual(legacy[key], value)
        self.assertEqual(legacy["stitch_defaults_version"], STITCH_DEFAULTS_VERSION)

        customized = {
            "stitch_defaults_version": STITCH_DEFAULTS_VERSION,
            "stitch_blend": "average",
            "stitch_registration": "fast",
            "stitch_overlap_search": "full",
            "stitch_mask_inset_px": 25.0,
        }
        apply_acquisition_stitch_defaults(customized)
        self.assertEqual(customized["stitch_blend"], "average")
        self.assertEqual(customized["stitch_registration"], "fast")
        self.assertEqual(customized["stitch_overlap_search"], "full")
        self.assertEqual(customized["stitch_mask_inset_px"], 25.0)

        with tempfile.TemporaryDirectory() as temporary:
            defaults = controller.load_params_from_ui_format(
                str(Path(temporary) / "missing_params.json")
            )
        for key, value in ACQUISITION_STITCH_DEFAULTS.items():
            self.assertEqual(defaults[key], value)

        cli = build_parser().parse_args(["--manifest", "tile_manifest.json"])
        self.assertEqual(cli.blend, "priority")
        self.assertIsNone(cli.registration)
        self.assertEqual(
            resolve_registration_mode(cli.registration, mask_inset_sweep=False),
            "sift",
        )
        self.assertEqual(cli.overlap_search, "half")
        self.assertEqual(cli.mask_inset_px, 100.0)

    @staticmethod
    def _raw_rotated_tile(path, value, width_um, height_um, angle_deg, pixels_per_um):
        theta = math.radians(angle_deg)
        raw_w = int(round((width_um * abs(math.cos(theta)) + height_um * abs(math.sin(theta))) * pixels_per_um))
        raw_h = int(round((width_um * abs(math.sin(theta)) + height_um * abs(math.cos(theta))) * pixels_per_um))
        image = np.zeros((raw_h, raw_w), dtype=np.uint16)
        points = cv2.boxPoints(
            ((raw_w / 2.0, raw_h / 2.0), (width_um * pixels_per_um, height_um * pixels_per_um), -angle_deg)
        )
        cv2.fillConvexPoly(image, np.round(points).astype(np.int32), int(value))
        self_ok = cv2.imwrite(str(path), image)
        if not self_ok:
            raise AssertionError(f"Could not create test tile {path}")

    def test_known_position_stitch_preserves_uint16_and_common_angle(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            angle = 30.0
            width_um, height_um, pixels_per_um = 100.0, 80.0, 2.0
            tile_paths = [folder / "tile_001.tif", folder / "tile_002.tif"]
            self._raw_rotated_tile(tile_paths[0], 1000, width_um, height_um, angle, pixels_per_um)
            self._raw_rotated_tile(tile_paths[1], 2000, width_um, height_um, angle, pixels_per_um)
            manifest = {
                "schema_version": 2,
                "section_number": 7,
                "tiles": [],
            }
            for index, (path, center_x_um) in enumerate(zip(tile_paths, (-45.0, 45.0))):
                manifest["tiles"].append({
                    "tile_index": index,
                    "row": 0,
                    "col": index,
                    "tile_w_um": width_um,
                    "tile_h_um": height_um,
                    "tile_rot_deg": angle,
                    "stage_x_m": center_x_um * 1e-6,
                    "stage_y_m": 0.0,
                    "image_path": str(path),
                    "saved": True,
                })
            # Partial actual-stage reporting must not mix coordinate sources.
            manifest["tiles"][0]["actual_stage_x_m"] = 0.25
            manifest["tiles"][0]["actual_stage_y_m"] = 0.25
            manifest_path = folder / "tile_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = folder / "stitched.tif"
            report = stitch_manifest(manifest_path, output, overwrite=True)
            stitched = tifffile.imread(output)
            self.assertEqual(stitched.dtype, np.uint16)
            with tifffile.TiffFile(output) as tif:
                self.assertTrue(tif.is_bigtiff)
                self.assertEqual(tif.pages[0].compression.name, "NONE")
                self.assertEqual(int(tif.pages[0].bitspersample), 16)
            self.assertEqual(report["tile_count"], 2)
            self.assertEqual(report["center_source"], "target")
            self.assertEqual({item["center_source"] for item in report["placements"]}, {"target"})
            self.assertAlmostEqual(report["rotation_deg"], angle)
            self.assertGreater(np.count_nonzero(stitched), 0)
            self.assertEqual(int(stitched.max()), 2000)
            self.assertEqual(report["analysis_tiff"]["dtype"], "uint16")
            self.assertEqual(report["analysis_tiff"]["bits_per_sample"], [16])
            self.assertTrue(report["analysis_tiff"]["uncompressed"])
            display_preview = folder / "stitched_preview.png"
            self.assertTrue(display_preview.exists())
            preview = cv2.imread(str(display_preview), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(preview)
            self.assertEqual(preview.dtype, np.uint8)
            self.assertTrue(report["display_preview"]["display_only"])
            # Windows may hand back an 8.3 short path for the temp dir, so compare resolved forms.
            self.assertEqual(
                os.path.realpath(report["display_preview"]["path"]),
                os.path.realpath(str(display_preview)),
            )
            before_preview_hash = hashlib.sha256(output.read_bytes()).hexdigest()
            manual_preview = folder / "manual_native_preview.png"
            manual_report = create_native_preview(output, manual_preview)
            after_preview_hash = hashlib.sha256(output.read_bytes()).hexdigest()
            self.assertEqual(before_preview_hash, after_preview_hash)
            self.assertEqual(manual_report["source_storage"]["dtype"], "uint16")
            self.assertTrue(manual_preview.exists())
            self.assertTrue(output.with_suffix(".tif.json").exists())

            fallback_output = folder / "featureless_sift_fallback.tif"
            fallback_report = stitch_manifest(
                manifest_path,
                fallback_output,
                overwrite=True,
                registration="sift",
                overlap_search="full",
            )
            self.assertEqual(fallback_report["registration"]["accepted_pairs"], 0)
            self.assertEqual(fallback_report["registration"]["attempted_pairs"], 1)
            self.assertEqual(
                fallback_report["registration"]["pairs"][0]["status"], "rejected"
            )
            self.assertTrue(fallback_output.exists())
            self.assertTrue(
                Path(fallback_report["registration"]["pairs"][0]["qa_path"]).exists()
            )

    def test_sift_and_fast_refine_translation_and_save_accepted_match_qa(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rng = np.random.default_rng(7)
            source = np.zeros((240, 420), dtype=np.uint8)
            for _ in range(300):
                center = (int(rng.integers(5, 415)), int(rng.integers(5, 235)))
                cv2.circle(
                    source,
                    center,
                    int(rng.integers(1, 5)),
                    int(rng.integers(50, 255)),
                    -1,
                )
            cv2.putText(
                source, "BIOLOGY", (75, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3
            )
            first = (source[:, :240].astype(np.uint16) * 257)
            second = (source[:, 160:400].astype(np.uint16) * 257)
            first_path, second_path = folder / "tile_001.tif", folder / "tile_002.tif"
            tifffile.imwrite(first_path, first)
            tifffile.imwrite(second_path, second)
            manifest = {
                "schema_version": 2,
                "section_number": 9,
                "tiles": [
                    {
                        "tile_index": 0, "row": 0, "col": 0,
                        "tile_w_um": 240.0, "tile_h_um": 240.0,
                        "tile_rot_deg": 0.0, "stage_x_m": 0.0, "stage_y_m": 0.0,
                        "image_path": str(first_path), "saved": True,
                    },
                    {
                        "tile_index": 1, "row": 0, "col": 1,
                        "tile_w_um": 240.0, "tile_h_um": 240.0,
                        "tile_rot_deg": 0.0, "stage_x_m": 170e-6, "stage_y_m": 0.0,
                        "image_path": str(second_path), "saved": True,
                    },
                ],
            }
            manifest_path = folder / "tile_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            for detector in ("sift", "fast"):
                with self.subTest(detector=detector):
                    output = folder / f"stitched_{detector}.tif"
                    report = stitch_manifest(
                        manifest_path,
                        output,
                        overwrite=True,
                        registration=detector,
                        overlap_search="expected",
                        registration_scale=0.6,
                        registration_min_matches=6,
                        registration_max_correction_px=30.0,
                    )
                    registration = report["registration"]
                    self.assertEqual(registration["accepted_pairs"], 1)
                    measured = registration["pairs"][0]["measured_delta_px"]
                    self.assertAlmostEqual(measured[0], 160.0, delta=1.5)
                    self.assertAlmostEqual(measured[1], 0.0, delta=1.5)
                    self.assertTrue(Path(registration["pairs"][0]["qa_path"]).exists())
                    self.assertAlmostEqual(report["full_shape"][1], 400, delta=1)
                    self.assertEqual(tifffile.imread(output).dtype, np.uint16)

    def test_legacy_folder_manifest_uses_numeric_order_and_overlap_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for name, value in (("tile_10.tif", 10), ("tile_2.tif", 2), ("tile_1.tif", 1)):
                tifffile.imwrite(folder / name, np.full((80, 100), value, dtype=np.uint16))
            manifest_path = folder / "results" / "generated_tile_manifest.json"
            manifest = create_legacy_folder_manifest(
                folder,
                manifest_path,
                grid_cols=2,
                overlap_x_percent=50.0,
                overlap_y_percent=25.0,
            )
            names = [Path(tile["image_path"]).name for tile in manifest["tiles"]]
            self.assertEqual(names, ["tile_1.tif", "tile_2.tif", "tile_10.tif"])
            self.assertAlmostEqual(manifest["tiles"][1]["stage_x_m"], 50e-6)
            self.assertAlmostEqual(manifest["tiles"][2]["stage_y_m"], -60e-6)
            self.assertTrue(manifest_path.exists())
            full_overlap_manifest = create_legacy_folder_manifest(
                folder,
                folder / "results" / "full_overlap_manifest.json",
                grid_cols=3,
                overlap_x_percent=100.0,
            )
            self.assertEqual(
                {tile["stage_x_m"] for tile in full_overlap_manifest["tiles"]}, {0.0}
            )

    def test_priority_compositor_uses_lowest_tile_index_as_authoritative_layer(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            first = np.full((6, 8), 100, dtype=np.uint16)
            first[:, 6] = 0  # A real zero inside valid geometry must still win.
            second = np.full((6, 8), 200, dtype=np.uint16)
            first_path = folder / "tile_first.tif"
            second_path = folder / "tile_second.tif"
            tifffile.imwrite(first_path, first)
            tifffile.imwrite(second_path, second)
            manifest = {
                "schema_version": 2,
                "section_number": 12,
                # Reverse manifest order to prove priority follows tile_index.
                "tiles": [
                    {
                        "tile_index": 1, "row": 0, "col": 1,
                        "tile_w_um": 8.0, "tile_h_um": 6.0,
                        "tile_rot_deg": 0.0, "stage_x_m": 4e-6, "stage_y_m": 0.0,
                        "image_path": str(second_path), "saved": True,
                    },
                    {
                        "tile_index": 0, "row": 0, "col": 0,
                        "tile_w_um": 8.0, "tile_h_um": 6.0,
                        "tile_rot_deg": 0.0, "stage_x_m": 0.0, "stage_y_m": 0.0,
                        "image_path": str(first_path), "saved": True,
                    },
                ],
            }
            manifest_path = folder / "tile_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = folder / "priority.tif"
            report = stitch_manifest(
                manifest_path,
                output,
                blend="priority",
                overlap_search="full",
                overwrite=True,
            )
            stitched = tifffile.imread(output)

            self.assertEqual(stitched.shape, (6, 12))
            np.testing.assert_array_equal(stitched[:, :6], first[:, :6])
            np.testing.assert_array_equal(stitched[:, 6], np.zeros(6, dtype=np.uint16))
            np.testing.assert_array_equal(stitched[:, 7], first[:, 7])
            np.testing.assert_array_equal(stitched[:, 8:], second[:, 4:])
            self.assertEqual(report["compositing"]["tile_priority"], [0, 1])
            self.assertEqual(
                report["compositing"]["overlap_rule"],
                "lowest_tile_index_first_valid_pixel_wins",
            )
            self.assertEqual(report["registration"]["overlap_search"], "half")
            self.assertTrue(report["registration"]["overlap_search_forced_by_blend"])

    def test_all_options_always_writes_full_resolution_analysis_tiffs(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            tile_folder = folder / "tiles"
            tile_folder.mkdir()
            tifffile.imwrite(
                tile_folder / "tile_1.tif",
                np.full((24, 48), 1000, dtype=np.uint16),
            )
            tifffile.imwrite(
                tile_folder / "tile_2.tif",
                np.full((24, 48), 2000, dtype=np.uint16),
            )
            manifest_path = folder / "generated_tile_manifest.json"
            create_legacy_folder_manifest(
                tile_folder,
                manifest_path,
                grid_cols=2,
                overlap_x_percent=50.0,
            )
            arguments = SimpleNamespace(
                # This old/misleading limit must not shrink comparison TIFFs.
                analysis_max_dimension=20,
                blend="average",
                overwrite=True,
                display_preview_max_dimension=64,
                no_match_qa=True,
                registration_scale=1.0,
                registration_max_features=100,
                registration_ratio=0.78,
                registration_min_matches=3,
                registration_inlier_threshold_px=2.0,
                registration_max_correction_px=32.0,
            )
            summary = run_all_options(manifest_path, folder / "comparison", arguments)

            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["analytical_outputs"], "full_resolution")
            self.assertEqual(len(summary["results"]), 3)
            self.assertEqual(
                [result["label"] for result in summary["results"]],
                ["stage_half", "sift_half", "fast_half"],
            )
            for result in summary["results"]:
                with self.subTest(configuration=result["label"]):
                    self.assertTrue(result["is_full_resolution"])
                    self.assertEqual(result["output_shape"], result["full_shape"])
                    self.assertEqual(
                        list(tifffile.imread(result["output_path"]).shape),
                        result["full_shape"],
                    )

    def test_mask_inset_sweep_writes_five_full_resolution_stitches_and_tile_qa(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            tile_folder = folder / "tiles"
            tile_folder.mkdir()
            for index, value in enumerate((1000, 2000), start=1):
                image = np.full((450, 450), value, dtype=np.uint16)
                tifffile.imwrite(tile_folder / f"tile_{index}.tif", image)
            manifest_path = folder / "generated_tile_manifest.json"
            create_legacy_folder_manifest(
                tile_folder,
                manifest_path,
                grid_cols=2,
                overlap_x_percent=50.0,
            )
            arguments = SimpleNamespace(
                overwrite=True,
                display_preview_max_dimension=256,
                registration="stage",
                no_match_qa=True,
                registration_scale=1.0,
                registration_max_features=100,
                registration_ratio=0.78,
                registration_min_matches=3,
                registration_inlier_threshold_px=2.0,
                registration_max_correction_px=32.0,
            )
            summary = run_mask_inset_sweep(
                manifest_path, folder / "mask_sweep", arguments
            )

            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["mask_insets_px"], [10, 25, 50, 100, 200])
            self.assertEqual(len(summary["results"]), 5)
            retained_fractions = []
            for result in summary["results"]:
                with self.subTest(inset=result["mask_inset_px"]):
                    self.assertTrue(result["is_full_resolution"])
                    self.assertEqual(result["output_shape"], result["full_shape"])
                    report = json.loads(
                        Path(result["report_path"]).read_text(encoding="utf-8")
                    )
                    qa_files = report["geometry_mask"]["qa_files"]
                    self.assertEqual(len(qa_files), 2)
                    self.assertTrue(all(Path(item["path"]).exists() for item in qa_files))
                    retained_fractions.append(qa_files[0]["mask_valid_fraction"])
            self.assertTrue(
                all(
                    first > second
                    for first, second in zip(retained_fractions, retained_fractions[1:])
                )
            )
            self.assertTrue(Path(summary["comparison_grid"]).exists())


class TiffViewerTests(unittest.TestCase):
    def test_recursive_discovery_deduplicates_and_naturally_sorts(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            nested = folder / "nested"
            nested.mkdir()
            for name in ("stitch_10.tif", "stitch_2.tiff", "stitch_1.tif"):
                tifffile.imwrite(folder / name, np.zeros((8, 8), dtype=np.uint16))
            tifffile.imwrite(nested / "stitch_3.tif", np.zeros((8, 8), dtype=np.uint16))
            (folder / "not_an_image.txt").write_text("ignored", encoding="utf-8")

            found = discover_tiffs([folder, folder / "stitch_2.tiff"], recursive=True)
            self.assertEqual(
                [path.name for path in found],
                ["stitch_1.tif", "stitch_2.tiff", "stitch_3.tif", "stitch_10.tif"],
            )
            top_level = discover_tiffs([folder], recursive=False)
            self.assertNotIn("stitch_3.tif", [path.name for path in top_level])

    def test_memory_mapped_viewport_preserves_source_and_exact_pixel_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "full_stitch.tif"
            data = np.arange(300 * 500, dtype=np.uint16).reshape(300, 500)
            tifffile.imwrite(path, data, compression=None, bigtiff=True)
            before = hashlib.sha256(path.read_bytes()).hexdigest()

            source = TiffImageSource(path)
            try:
                self.assertEqual(source.dtype, np.dtype(np.uint16))
                self.assertTrue(source.is_bigtiff)
                self.assertEqual(source.compression, ["NONE"])
                self.assertEqual(source.pixel_value(17, 23), int(data[23, 17]))
                rendered = source.render_region(100, 50, 300, 250, 600, 600)
                self.assertEqual(rendered.size, (600, 600))
                self.assertEqual(rendered.mode, "RGB")
            finally:
                source.close()

            after = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(before, after)


class ProtocolOutputTests(unittest.TestCase):
    def test_incidental_stdout_is_removed_from_rhodium_response(self):
        response = {"Status": {"Command": "Continue"}}
        captured = "vendor status\n" + json.dumps(response, indent=2) + "\nS\n"
        parsed, noise = controller.protocol_response_from_captured_stdout(captured)
        self.assertEqual(parsed, response)
        self.assertIn("vendor status", noise)
        self.assertIn("S", noise)


if __name__ == "__main__":
    unittest.main()
