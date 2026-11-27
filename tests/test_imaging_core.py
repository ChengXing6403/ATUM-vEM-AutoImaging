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
import section_metrics
import stage_controller as controller
from project_management import (
    ACQUISITION_STITCH_DEFAULTS,
    STITCH_DEFAULTS_VERSION,
    ProjectManager,
    apply_acquisition_stitch_defaults,
    discard_interrupted_section,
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


class InstrumentHangTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved_project = controller.ACTIVE_PROJECT
        self.addCleanup(setattr, controller, "ACTIVE_PROJECT", self.saved_project)
        controller.ACTIVE_PROJECT = SimpleNamespace(state_file=lambda name: Path(self.tmp.name) / name)
        controller.UI_PARAMS = {}

    def test_unanswered_autofocus_is_remembered_for_that_section_only(self):
        controller.record_instrument_command("AutoFocus", 492, {"AutoFocus": {}})
        hung = controller.unanswered_instrument_command(492)
        self.assertEqual(hung["operation"], "AutoFocus")
        self.assertIsNone(controller.unanswered_instrument_command(493))

    def test_callback_clears_the_pending_command(self):
        controller.record_instrument_command("AutoStig", 7, {"AutoStig": {}})
        controller.clear_instrument_command()
        self.assertIsNone(controller.unanswered_instrument_command(7))

    def test_non_instrument_response_is_not_recorded(self):
        controller.record_instrument_command("AutoFocus", 8, {"Status": {"Command": "Finish"}})
        self.assertIsNone(controller.unanswered_instrument_command(8))

    def test_stale_record_expires(self):
        controller.write_json_atomic(controller._pending_command_path(), {
            "active": True, "operation": "AutoFocus", "section_number": 9,
            "issued_at": "2020-01-01T00:00:00",
        })
        self.assertIsNone(controller.unanswered_instrument_command(9))


class FocusReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (controller.ACTIVE_PROJECT, controller.read_beam_state_from_dms,
                 controller.HALF_RANGE_VAL, controller.STEP_SIZE)
        self.addCleanup(self._restore, saved)
        controller.ACTIVE_PROJECT = SimpleNamespace(state_file=lambda name: Path(self.tmp.name) / name)
        controller.UI_PARAMS = {}
        controller.HALF_RANGE_VAL, controller.STEP_SIZE = 10e-6, 3e-6
        self.logger = controller.Logger("focus.log", self.tmp.name)
        # Large structures carry the contrast range; fine texture carries the focus detail.
        rng = np.random.default_rng(3)
        coarse = cv2.GaussianBlur(rng.standard_normal((600, 600)).astype(np.float32), (0, 0), 20)
        coarse *= 60.0 / coarse.std()
        sharp = np.clip(128 + coarse + 20 * rng.standard_normal((600, 600)), 0, 255).astype(np.uint8)
        self.sharp_path = os.path.join(self.tmp.name, "sharp.tif")
        self.blurry_path = os.path.join(self.tmp.name, "blurry.tif")
        cv2.imwrite(self.sharp_path, sharp)
        cv2.imwrite(self.blurry_path, cv2.GaussianBlur(sharp, (0, 0), 1.5))
        ref_sharpness = controller.overview_sharpness(sharp)
        controller.write_focus_history([
            {"section_number": n, "wd_m": 8.70e-3 - 15e-6 * i, "stig_x": -1.0, "stig_y": 3.2,
             "sharpness": ref_sharpness}
            for i, n in enumerate(range(10, 15))
        ])

    @staticmethod
    def _restore(saved):
        (controller.ACTIVE_PROJECT, controller.read_beam_state_from_dms,
         controller.HALF_RANGE_VAL, controller.STEP_SIZE) = saved

    def _beam(self, wd_m, stig_x, stig_y):
        controller.read_beam_state_from_dms = lambda image_id, logger: {
            "wd_m": wd_m, "stig_x": stig_x, "stig_y": stig_y}

    def test_normal_section_searches_the_recent_drift(self):
        self._beam(8.70e-3 - 75e-6, -1.1, 3.3)
        plan = controller.plan_autofocus(15, "id", self.sharp_path, self.logger)
        self.assertEqual(plan["mode"], "reference")
        self.assertAlmostEqual(plan["half_range_m"], 22.5e-6, places=9)
        self.assertFalse(plan["force_autostig"])
        self.assertEqual(controller.read_focus_history()[-1]["section_number"], 15)

    def test_lost_column_state_gets_coarse_search_and_autostig(self):
        self._beam(8.60e-3, -5.9, -1.8)
        plan = controller.plan_autofocus(15, "id", self.blurry_path, self.logger)
        self.assertEqual(plan["mode"], "coarse")
        self.assertAlmostEqual(plan["half_range_m"], 120e-6, places=9)
        self.assertTrue(plan["force_autostig"])
        self.assertEqual(len(plan["reasons"]), 2)
        self.assertTrue(json.loads(controller.ACTIVE_PROJECT.state_file("focus_alert.json")
                                   .read_text(encoding="utf-8"))["active"])
        # An off-reference section must not become the next section's reference.
        self.assertTrue(controller.read_focus_history()[-1]["off_reference"])

    def test_af_command_uses_the_planned_search(self):
        controller.UI_PARAMS = {"autofocus_policy": "legacy_tile_local"}
        saved = controller.USE_CENTERED_OVERVIEW_AUTOFOCUS
        controller.USE_CENTERED_OVERVIEW_AUTOFOCUS = True
        try:
            response = controller.generate_run_af_json(None, half_range_m=120e-6, step_m=15e-6)
        finally:
            controller.USE_CENTERED_OVERVIEW_AUTOFOCUS = saved
        settings = response["AutoFocus"]["Settings"]["AutofocusSettings"]
        self.assertAlmostEqual(settings["HalfRange"]["Value"], 120e-6)
        self.assertAlmostEqual(settings["Step"]["Value"], 15e-6)


class RemountRotationTests(unittest.TestCase):
    def test_angle_rejected_match_needs_independent_confirmation(self):
        controller.UI_PARAMS = {}
        image = np.zeros((3200, 3200), dtype=np.uint8)
        candidate = {
            "top_left": (1100.0, 1600.0), "bottom_right": (1200.0, 600.0),
            "new_rotation_deg": 315.0, "score": 112.0, "rotation_error_deg": 92.1,
        }
        # Rotation search lands on the same ROI within its 5 deg step: accepted.
        confirmed = controller._rotation_search_confirms(
            [candidate], (1130.0, 1580.0), (1230.0, 580.0), 312.0, image
        )
        self.assertIs(confirmed, candidate)
        # Same angle but a different place, or same place but another angle: rejected.
        self.assertIsNone(controller._rotation_search_confirms(
            [candidate], (1700.0, 1600.0), (1800.0, 600.0), 315.0, image
        ))
        self.assertIsNone(controller._rotation_search_confirms(
            [candidate], (1100.0, 1600.0), (1200.0, 600.0), 270.0, image
        ))


class OverviewPolarityTests(unittest.TestCase):
    @staticmethod
    def _bright_substrate_overview(dtype=np.uint8):
        """Smooth bright substrate with a darker, textured section, like an inverted SEM view."""
        rng = np.random.default_rng(7)
        full = np.iinfo(dtype).max
        image = np.full((1200, 1200), 0.78 * full, dtype=np.float32)
        image += rng.normal(0.0, 0.01 * full, image.shape)
        texture = cv2.GaussianBlur(rng.normal(0.0, 1.0, (1200, 1200)).astype(np.float32), (0, 0), 4)
        texture /= texture.std()
        section = np.zeros(image.shape, dtype=np.uint8)
        cv2.fillPoly(section, [np.array([[150, 200], [900, 120], [1000, 1000], [250, 1100]])], 1)
        image[section > 0] = (0.45 + 0.12 * texture[section > 0]) * full
        return np.clip(image, 0, full).astype(dtype)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        controller.overview_polarity_path = os.path.join(self.tmp.name, "overview_polarity.json")
        controller.UI_PARAMS = {"overview_polarity": "auto"}
        self.logger = controller.Logger("polarity.log", self.tmp.name)

    def test_inverted_view_is_kept_and_uninverted_grab_is_flipped(self):
        bright = self._bright_substrate_overview()
        kept = controller.decide_overview_polarity(bright, self.logger)
        self.assertFalse(kept["invert"])
        self.assertTrue(kept["confident"])

        flipped = controller.decide_overview_polarity(controller.invert_intensity(bright), self.logger)
        self.assertTrue(flipped["invert"])
        self.assertTrue(flipped["confident"])

    def test_inversion_preserves_uint16_and_round_trips(self):
        bright = self._bright_substrate_overview(np.uint16)
        inverted = controller.invert_intensity(bright)
        self.assertEqual(inverted.dtype, np.uint16)
        self.assertEqual(int(inverted[0, 0]), 65535 - int(bright[0, 0]))
        np.testing.assert_array_equal(controller.invert_intensity(inverted), bright)
        self.assertLess(controller.estimate_overview_polarity(inverted)["score"], -0.1)

    def test_flat_frame_reuses_last_confident_decision(self):
        bright = self._bright_substrate_overview()
        controller.decide_overview_polarity(controller.invert_intensity(bright), self.logger)
        flat = np.full((800, 800), 12, dtype=np.uint8)
        decision = controller.decide_overview_polarity(flat, self.logger)
        self.assertTrue(decision["invert"])
        self.assertFalse(decision["confident"])

    def test_manual_override_wins(self):
        controller.UI_PARAMS = {"overview_polarity": "as_grabbed"}
        dark = controller.invert_intensity(self._bright_substrate_overview())
        self.assertFalse(controller.decide_overview_polarity(dark, self.logger)["invert"])

    def test_uninverted_reference_and_template_are_flipped_together(self):
        bright = self._bright_substrate_overview()
        template = bright[400:600, 400:600].copy()
        ref, tmpl = controller.ensure_reference_polarity(
            controller.invert_intensity(bright), controller.invert_intensity(template),
            "metadata_overview_1.npz", self.logger,
        )
        np.testing.assert_array_equal(ref, bright)
        np.testing.assert_array_equal(tmpl, template)

    def _rotated_tile_from_overview(self, overview):
        """A 4x finer tile of an overview region, on black filler like a rotated DMS raster."""
        region = overview[300:500, 350:550]
        tile = cv2.resize(region, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        tile = np.clip(tile, 1, 255).astype(np.uint8)
        scan = np.zeros(tile.shape, dtype=np.uint8)
        corners = cv2.boxPoints(((400, 400), (620, 520), 30)).astype(np.int32)
        cv2.fillConvexPoly(scan, corners, 1)
        tile[scan == 0] = 0
        return tile, scan

    def _tile_reference(self, overview):
        overview_path = os.path.join(self.tmp.name, "overview_2.tif")
        cv2.imwrite(overview_path, overview)
        # Overview 600 um over 1200 px (0.5 um/px); tile 100 um over 800 px (0.125 um/px).
        return {
            "overview_path": overview_path,
            "overview_fov_um": 600.0,
            "overview_inverted_from_grab": False,
            "roi_fov_um": 100.0,
            "roi_pixel_count": 800,
        }

    def test_inverted_tile_content_keeps_filler_black(self):
        tile, scan = self._rotated_tile_from_overview(self._bright_substrate_overview())
        inverted = controller.invert_tile_content(tile.copy())
        self.assertTrue(np.all(inverted[scan == 0] == 0))
        inner = cv2.erode(scan, np.ones((3, 3), np.uint8)) > 0
        np.testing.assert_array_equal(inverted[inner], 255 - tile[inner])

    def test_tile_polarity_follows_the_overview_view(self):
        overview = self._bright_substrate_overview()
        reference = self._tile_reference(overview)
        tile, _ = self._rotated_tile_from_overview(overview)

        keep, _ = controller.decide_tile_polarity(tile, reference, self.logger)
        self.assertFalse(keep)
        # Even if the overview grab was inverted, the tile's own evidence wins.
        flip, _ = controller.decide_tile_polarity(
            controller.invert_tile_content(tile.copy()),
            {**reference, "overview_inverted_from_grab": False},
            self.logger,
        )
        self.assertTrue(flip)

    def test_tile_check_falls_back_to_overview_decision(self):
        reference = self._tile_reference(self._bright_substrate_overview())
        reference["overview_path"] = os.path.join(self.tmp.name, "missing.tif")
        reference["overview_inverted_from_grab"] = True
        tile = np.full((400, 400), 90, dtype=np.uint8)
        self.assertTrue(controller.decide_tile_polarity(tile, reference, self.logger)[0])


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

    def test_interrupted_section_restart_keeps_stage_position_and_counters(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager = ProjectManager(Path(temporary) / "data")
            project = manager.active()
            for section in (1, 2):
                (project.overview / f"overview_{section}.tif").write_bytes(b"image")
                (project.metadata / f"metadata_overview_{section}.tif.npz").write_bytes(b"metadata")
                (project.metadata / f"cropped_overview_{section}.tif").write_bytes(b"crop")
                write_section_manifest(project, section, "complete" if section == 1 else "prepared")
            stage = project.state_file("last_stage_position.json")
            stage.write_text('{"x_m": -0.04, "y_m": -0.02}', encoding="utf-8")
            project.state_file("stig_counter.txt").write_text("3", encoding="utf-8")
            project.state_file("section_context.json").write_text('{"section_number": 2}', encoding="utf-8")

            report = discard_interrupted_section(project, 2)

            self.assertFalse((project.metadata / "metadata_overview_2.tif.npz").exists())
            self.assertFalse((project.metadata / "cropped_overview_2.tif").exists())
            self.assertTrue((project.metadata / "metadata_overview_1.tif.npz").exists())
            self.assertEqual(stage.read_text(encoding="utf-8"), '{"x_m": -0.04, "y_m": -0.02}')
            self.assertEqual(project.state_file("stig_counter.txt").read_text(encoding="utf-8"), "3")
            self.assertEqual(
                json.loads(project.state_file("section_context.json").read_text(encoding="utf-8")),
                {"active": False},
            )
            self.assertTrue(Path(report["trash_path"], "discard_report.json").exists())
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
                    # The stage placement is 10 px off; the registered seam must match better.
                    pair = registration["pairs"][0]
                    self.assertGreater(pair["seam_ncc_final"], 0.95)
                    self.assertGreater(pair["seam_ncc_final"], pair["seam_ncc_nominal"])
                    summary = section_metrics.stitch_metrics_from_report(report)
                    self.assertEqual(summary["pairs_accepted"], 1)
                    self.assertAlmostEqual(summary["correction_px_max"], 10.0, delta=1.5)
                    self.assertAlmostEqual(summary["correction_um_max"], 10.0, delta=1.5)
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


def _texture(shape, seed=3):
    rng = np.random.default_rng(seed)
    image = np.zeros(shape, dtype=np.uint8)
    for _ in range(shape[0] * shape[1] // 400):
        center = (int(rng.integers(0, shape[1])), int(rng.integers(0, shape[0])))
        cv2.circle(image, center, int(rng.integers(2, 9)), int(rng.integers(40, 255)), -1)
    return image


class SectionMetricsTests(unittest.TestCase):
    def test_focus_metric_drops_with_blur_and_ignores_rotated_filler(self):
        tile = _texture((600, 600))
        tile[tile == 0] = 1  # tissue never zero here, so the filler is exact
        canvas = np.zeros((800, 800), dtype=np.uint8)
        canvas[100:700, 100:700] = tile
        sharp = section_metrics.focus_metrics(canvas)
        blurred = section_metrics.focus_metrics(cv2.GaussianBlur(canvas, (0, 0), 2.5))
        self.assertGreater(sharp["focus_lapvar"], 3 * blurred["focus_lapvar"])
        self.assertGreater(sharp["focus_lapvar_norm"], blurred["focus_lapvar_norm"])
        self.assertGreater(sharp["focus_brenner_norm"], blurred["focus_brenner_norm"])
        # Content is 600x600 of 800x800 (0.5625) minus the edge erosion.
        self.assertGreater(sharp["content_fraction"], 0.45)
        self.assertLess(sharp["content_fraction"], 0.5625)

    def test_zero_valued_tissue_inside_the_scan_counts_as_content(self):
        canvas = np.zeros((640, 640), dtype=np.uint8)
        canvas[64:576, 64:576] = 120
        canvas[200:400, 200:400] = 0  # dark tissue, not filler
        mask = section_metrics.content_mask(canvas)
        self.assertTrue(mask[300, 300])
        self.assertFalse(mask[10, 10])

    def test_roi_alignment_reports_residual_shift_and_polarity(self):
        reference = _texture((256, 256), seed=5)
        shifted = np.roll(reference, (3, -4), axis=(0, 1))
        metrics = section_metrics.roi_alignment_metrics(reference, shifted, um_per_px=0.25)
        self.assertAlmostEqual(metrics["residual_dx_px"], -4.0, delta=0.5)
        self.assertAlmostEqual(metrics["residual_dy_px"], 3.0, delta=0.5)
        self.assertAlmostEqual(metrics["residual_shift_um"], 1.25, delta=0.15)
        same = section_metrics.roi_alignment_metrics(reference, reference)
        self.assertAlmostEqual(same["crop_ncc"], 1.0, places=5)
        self.assertLess(same["residual_shift_px"], 0.5)
        inverted = section_metrics.roi_alignment_metrics(255 - reference, reference)
        self.assertTrue(inverted["crop_polarity_flipped"])
        self.assertAlmostEqual(inverted["crop_ncc"], 1.0, places=5)

    def test_roi_alignment_recovers_small_rotation_and_flags_no_peak(self):
        reference = _texture((420, 300), seed=11)
        matrix = cv2.getRotationMatrix2D((150, 210), 1.5, 1.0)
        matrix[:, 2] += (3.0, -2.0)
        turned = cv2.warpAffine(reference, matrix, (300, 420), borderMode=cv2.BORDER_REFLECT)
        metrics = section_metrics.roi_alignment_metrics(reference, turned, um_per_px=0.25)
        self.assertTrue(metrics["residual_reliable"])
        # The correlation peak is flat in angle; ~0.2 deg is the method's precision.
        self.assertAlmostEqual(abs(metrics["residual_rotation_deg"]), 1.5, delta=0.25)
        self.assertLess(metrics["residual_shift_px"], 6.0)
        unrelated = section_metrics.roi_alignment_metrics(reference, _texture((420, 300), seed=99))
        self.assertFalse(unrelated["residual_reliable"])

    def test_ransac_rmse_and_match_statistics(self):
        src = np.float32([[0, 0], [10, 0], [0, 10], [10, 10]]).reshape(-1, 1, 2)
        dst = src + np.float32([5, 2])
        dst[3, 0, 0] += 3.0  # one 3 px outlier among the inliers
        M = np.float64([[1, 0, 5], [0, 1, 2]])
        rmse = controller.ransac_inlier_rmse_px(M, src, dst, np.ones((4, 1), np.uint8))
        self.assertAlmostEqual(rmse, 1.5, places=5)
        stats = controller.match_statistics(
            {"Template Key Points": [1, 2], "Matches": [1], "Inlier Count": 1,
             "Inlier Ratio": 1.0, "Inlier RMSE px": rmse, "Feature Detector": "SIFT"}
        )
        self.assertEqual(stats["keypoints_template"], 2)
        self.assertEqual(stats["inliers"], 1)
        self.assertEqual(stats["detector"], "SIFT")

    def test_records_merge_into_one_row_per_section_and_rollback_purges(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = ProjectManager(Path(temporary) / "data").active()
            root = project.root
            for section in (1, 2, 3):
                write_section_manifest(
                    project, section, "complete",
                    prepared_at=f"2026-01-01T10:{section * 10:02d}:00",
                    completed_at=f"2026-01-01T10:{section * 10 + 8:02d}:00",
                )
                section_metrics.record(
                    root, section, "roi_tracking", status="accepted", inliers=100 + section,
                    center_x_um=10.0 * section, center_y_um=0.0, rotation_deg=359.0 + section,
                )
            section_metrics.record(root, 2, "autofocus", status="failed", attempts=1, duration_s=12)
            section_metrics.record(root, 2, "autofocus", status="success", attempts=2, duration_s=14)
            for idx, value in enumerate((40.0, 60.0)):
                section_metrics.record(root, 2, "tile", tile_index=idx, focus_lapvar=value)
            report = {
                "status": "complete", "created": "2026-01-01T10:30:00",
                "completed": "2026-01-01T10:30:05", "pixels_per_um_x": 2.0,
                "pixels_per_um_y": 2.0,
                "registration": {
                    "mode": "sift", "attempted_pairs": 2, "accepted_pairs": 1,
                    "pairs": [
                        {"status": "accepted", "correction_px": [3.0, 4.0],
                         "accepted_matches": 50, "median_inlier_error_px": 1.2,
                         "seam_ncc_nominal": 0.5, "seam_ncc_final": 0.9},
                        {"status": "rejected", "seam_ncc_nominal": 0.4, "seam_ncc_final": 0.4},
                    ],
                },
            }
            (project.stitched / "section_00003.tif.json").write_text(json.dumps(report), encoding="utf-8")

            rows = {row["section"]: row for row in section_metrics.build_rows(root)}
            self.assertEqual(sorted(rows), [1, 2, 3])
            self.assertEqual(rows[2]["af_status"], "success")
            self.assertEqual(rows[2]["af_attempts"], 2)
            self.assertAlmostEqual(rows[2]["tile_focus_lapvar_mean"], 50.0)
            self.assertAlmostEqual(rows[2]["tile_focus_lapvar_cv"], 0.2)
            self.assertAlmostEqual(rows[2]["roi_center_shift_um"], 10.0)
            self.assertAlmostEqual(rows[2]["roi_rotation_change_deg"], 1.0)
            self.assertAlmostEqual(rows[1]["acquisition_min"], 8.0)
            self.assertAlmostEqual(rows[2]["cycle_min"], 10.0)
            self.assertEqual(rows[3]["stitch_pairs_accepted"], 1)
            self.assertAlmostEqual(rows[3]["stitch_acceptance_rate"], 0.5)
            self.assertAlmostEqual(rows[3]["stitch_correction_um_max"], 2.5)
            self.assertAlmostEqual(rows[3]["stitch_seam_ncc_mean"], 0.65)
            csv_file = section_metrics.write_csv(root)
            header = csv_file.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertEqual(header[:3], ["section", "status", "status_detail"])

            report = rollback_from_section(project, 2)
            remaining = {r["section_number"] for r in section_metrics.load_records(root)}
            self.assertEqual(remaining, {1})
            trashed = Path(report["trash_path"], "metrics", "section_metrics.jsonl")
            self.assertTrue(trashed.exists())
            self.assertFalse(section_metrics.csv_path(root).exists())

    def test_backfill_parses_roi_tracking_and_autofocus_from_log(self):
        log = "\n".join([
            "[2026-01-01 10:00:00] [INFO] FOVO=800 um, FOVR=800 um, PIXELCO=3200",
            "[2026-01-01 10:00:01] [INFO] Writing overview: project=p, section=5, source=x, "
            "path=y, polarity=inverted from grab (auto).",
            "[2026-01-01 10:00:02] [INFO] Match attempt 1/4 using metadata_overview_4.tif.npz",
            "[2026-01-01 10:00:02] [INFO] Match pass: 180 deg pre-rotation off (row settings declare off).",
            "[2026-01-01 10:00:03] [INFO] Features [8000][50000]",
            "[2026-01-01 10:00:03] [INFO] Matches [600] via FLANN",
            "[2026-01-01 10:00:04] [INFO] Accepted match: 180 deg pre-rotation off, 150 inliers "
            "(ratio 0.250), ROI angle 2.00 deg from the previous section's.",
            "[2026-01-01 10:00:05] [INFO] Accepted match from metadata_overview_4.tif.npz.",
            "[2026-01-01 10:00:06] [INFO] Section manifest: project=p, section=5, status=prepared.",
            "[2026-01-01 10:00:06] [INFO] Issuing autofocus command: offset=(1, 2) um",
            "[2026-01-01 10:00:20] [INFO] Parsed previous_state='AutoFocus', "
            "state_status='FinishedFailedState'",
            "[2026-01-01 10:00:21] [INFO] Issuing autofocus command: offset=(1, 2) um",
            "[2026-01-01 10:00:36] [INFO] Parsed previous_state='AutoFocus', "
            "state_status='FinishedSuccessState'",
        ])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "logs.txt"
            path.write_text(log, encoding="utf-8")
            parsed = section_metrics.parse_log_metrics(path)
        roi = parsed[5]["roi_tracking"]
        self.assertEqual(roi["status"], "accepted")
        self.assertEqual(roi["reference_section"], 4)
        self.assertEqual(roi["inliers"], 150)
        self.assertEqual(roi["matches"], 600)
        self.assertEqual(roi["keypoints_template"], 8000)
        self.assertFalse(roi["flip_180"])
        self.assertTrue(roi["overview_inverted"])
        self.assertEqual(roi["match_time_s"], 3.0)
        af = parsed[5]["autofocus"]
        self.assertEqual(af["status"], "success")
        self.assertEqual(af["attempts"], 2)
        self.assertEqual(af["duration_s"], 15.0)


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
