"""Project-scoped paths and recoverable section rollback for microscope runs.

The acquisition controller is launched once per Rhodium callback, so project
selection must live on disk rather than in process memory.  This module is
deliberately dependency-free so both the controller and Tk monitor can use the
same path and state rules.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import uuid


PROJECT_SCHEMA_VERSION = 1
TERMINAL_SECTION_STATES = {"complete", "skipped"}
STITCH_DEFAULTS_VERSION = 2
ACQUISITION_STITCH_DEFAULTS = {
    "stitch_blend": "priority",
    "stitch_registration": "sift",
    "stitch_overlap_search": "half",
    "stitch_mask_inset_px": 100.0,
}
_LEGACY_STITCH_DEFAULTS = {
    "stitch_blend": "feather",
    "stitch_registration": "stage",
    "stitch_overlap_search": "expected",
    "stitch_mask_inset_px": 0.0,
}


def apply_acquisition_stitch_defaults(params: dict) -> dict:
    """Add current defaults and migrate the exact former default configuration once."""
    try:
        version = int(params.get("stitch_defaults_version", 1))
    except (TypeError, ValueError):
        version = 1
    was_legacy_default = all(
        params.get(key, old_value) == old_value
        for key, old_value in _LEGACY_STITCH_DEFAULTS.items()
    )
    if version < STITCH_DEFAULTS_VERSION and was_legacy_default:
        params.update(ACQUISITION_STITCH_DEFAULTS)
    for key, value in ACQUISITION_STITCH_DEFAULTS.items():
        params.setdefault(key, value)
    params["stitch_defaults_version"] = STITCH_DEFAULTS_VERSION
    return params


def _now() -> str:
    return datetime.now().isoformat()


def data_root() -> Path:
    configured = os.environ.get("NBIF_DATA_ROOT", "").strip()
    if configured:
        root = Path(configured).expanduser()
    else:
        # Preserve the microscope's established shared location when present so
        # a monitor launched from another checkout still controls the same data.
        # NBIF_DATA_ROOT is the explicit, portable override for new systems.
        legacy_shared = Path(r"C:\code\GitHub\NBIF\NBIF-precision-imaging\python\datamanagement")
        root = legacy_shared if legacy_shared.exists() else Path(__file__).resolve().parent / "datamanagement"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name).strip()).strip("-._").lower()
    return slug or "project"


@dataclass(frozen=True)
class ProjectPaths:
    project_id: str
    name: str
    root: Path

    @property
    def overview(self) -> Path:
        return self.root / "overview_images"

    @property
    def acquired(self) -> Path:
        return self.root / "Aquired_ROI"

    @property
    def matches(self) -> Path:
        return self.root / "match_images"

    @property
    def bboxes(self) -> Path:
        return self.root / "bbox_images"

    @property
    def metadata(self) -> Path:
        return self.root / "templates_and_metadata"

    @property
    def qa(self) -> Path:
        return self.root / "qa"

    @property
    def stitched(self) -> Path:
        return self.root / "stitched"

    @property
    def stitch_jobs(self) -> Path:
        return self.root / "stitch_jobs"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def trash(self) -> Path:
        return self.root / "trash"

    @property
    def state(self) -> Path:
        # Transitional legacy projects retain their existing flat state files.
        return self.root if self.project_id == "legacy" else self.root / "state"

    @property
    def section_state(self) -> Path:
        return self.state / "sections"

    @property
    def params(self) -> Path:
        return self.root / "params.json"

    def state_file(self, filename: str) -> Path:
        return self.state / filename

    def ensure(self) -> "ProjectPaths":
        for folder in (
            self.root,
            self.overview,
            self.acquired,
            self.matches,
            self.bboxes,
            self.metadata,
            self.qa,
            self.stitched,
            self.stitch_jobs / "pending",
            self.stitch_jobs / "completed",
            self.stitch_jobs / "failed",
            self.logs,
            self.trash,
            self.section_state,
        ):
            folder.mkdir(parents=True, exist_ok=True)
        manifest = self.root / "project.json"
        if not manifest.exists():
            _atomic_json(
                manifest,
                {
                    "schema_version": PROJECT_SCHEMA_VERSION,
                    "project_id": self.project_id,
                    "name": self.name,
                    "created": _now(),
                    "root": str(self.root),
                },
            )
        return self


class ProjectManager:
    def __init__(self, root: Path | None = None):
        self.data_root = (root or data_root()).resolve()
        self.projects_root = self.data_root / "projects"
        self.registry_path = self.data_root / "projects.json"
        self.active_path = self.data_root / "active_project.json"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self._ensure_registry()

    def _legacy_data_exists(self) -> bool:
        candidates = ("overview_images", "templates_and_metadata", "Aquired_ROI", "params.json")
        return any((self.data_root / name).exists() for name in candidates)

    def _ensure_registry(self) -> None:
        if self.registry_path.exists():
            return
        projects = []
        if self._legacy_data_exists():
            projects.append(
                {
                    "project_id": "legacy",
                    "name": "Legacy Data",
                    "path": ".",
                    "created": _now(),
                    "legacy": True,
                }
            )
        else:
            project_id = "default"
            projects.append(
                {
                    "project_id": project_id,
                    "name": "Default",
                    "path": str(Path("projects") / project_id),
                    "created": _now(),
                    "legacy": False,
                }
            )
        _atomic_json(self.registry_path, {"schema_version": 1, "projects": projects})
        _atomic_json(self.active_path, {"project_id": projects[0]["project_id"], "selected_at": _now()})
        self.get(projects[0]["project_id"]).ensure()

    def _registry(self) -> dict:
        try:
            with self.registry_path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            if isinstance(value, dict) and isinstance(value.get("projects"), list):
                return value
        except (OSError, ValueError, TypeError):
            pass
        return {"schema_version": 1, "projects": []}

    def list_projects(self) -> list[ProjectPaths]:
        result = []
        for entry in self._registry()["projects"]:
            try:
                result.append(self._paths_from_entry(entry))
            except (KeyError, ValueError):
                continue
        return result

    def _paths_from_entry(self, entry: dict) -> ProjectPaths:
        raw_path = Path(str(entry["path"]))
        root = raw_path if raw_path.is_absolute() else self.data_root / raw_path
        root = root.resolve()
        if root != self.data_root and self.data_root not in root.parents:
            raise ValueError("Project path escapes the configured data root")
        return ProjectPaths(str(entry["project_id"]), str(entry["name"]), root)

    def get(self, project_id: str) -> ProjectPaths:
        for entry in self._registry()["projects"]:
            if str(entry.get("project_id")) == str(project_id):
                return self._paths_from_entry(entry).ensure()
        raise KeyError(f"Unknown project: {project_id}")

    def active(self) -> ProjectPaths:
        project_id = None
        try:
            with self.active_path.open("r", encoding="utf-8") as stream:
                project_id = json.load(stream).get("project_id")
        except (OSError, ValueError, AttributeError):
            pass
        projects = self.list_projects()
        if project_id:
            try:
                return self.get(str(project_id))
            except KeyError:
                pass
        if not projects:
            return self.create("Default")
        self.set_active(projects[0].project_id)
        return projects[0].ensure()

    @staticmethod
    def _active_acquisition_reason(project: ProjectPaths) -> str | None:
        """Return why a project cannot be left between Rhodium callbacks."""
        tile_state = project.state_file("tile_state.json")
        try:
            with tile_state.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            if isinstance(value, dict) and bool(value.get("active", False)):
                return "an active tile acquisition"
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            return "an unreadable tile state that must be reviewed or rolled back"

        section_context = project.state_file("section_context.json")
        try:
            with section_context.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            if (
                isinstance(value, dict)
                and value.get("section_number") is not None
                and bool(value.get("roi_geometries"))
            ):
                return "a prepared section awaiting autofocus/ROI completion"
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            return "an unreadable prepared-section state that must be reviewed or rolled back"
        return None

    def _assert_current_project_can_be_left(self, target_project_id: str) -> None:
        try:
            with self.active_path.open("r", encoding="utf-8") as stream:
                current_id = json.load(stream).get("project_id")
        except (OSError, ValueError, AttributeError):
            current_id = None
        if not current_id or str(current_id) == str(target_project_id):
            return
        try:
            current = self.get(str(current_id))
        except KeyError:
            return
        reason = self._active_acquisition_reason(current)
        if reason:
            raise RuntimeError(
                f"Project '{current.name}' has {reason}. Finish or roll it back "
                "before switching projects."
            )

    def set_active(self, project_id: str) -> ProjectPaths:
        project = self.get(project_id)
        self._assert_current_project_can_be_left(project.project_id)
        _atomic_json(self.active_path, {"project_id": project.project_id, "selected_at": _now()})
        return project

    def create(self, name: str) -> ProjectPaths:
        name = str(name).strip()
        if not name:
            raise ValueError("Project name cannot be empty")
        registry = self._registry()
        existing_names = {str(item.get("name", "")).casefold() for item in registry["projects"]}
        if name.casefold() in existing_names:
            raise ValueError(f"A project named '{name}' already exists")
        base = _safe_slug(name)
        project_id = f"{base}-{uuid.uuid4().hex[:8]}"
        # Check before changing the registry so a blocked switch cannot leave a
        # half-created project entry behind.
        self._assert_current_project_can_be_left(project_id)
        entry = {
            "project_id": project_id,
            "name": name,
            "path": str(Path("projects") / project_id),
            "created": _now(),
            "legacy": False,
        }
        registry["projects"].append(entry)
        _atomic_json(self.registry_path, registry)
        project = self._paths_from_entry(entry).ensure()
        self.set_active(project.project_id)
        return project


def section_manifest_path(project: ProjectPaths, section_number: int) -> Path:
    return project.section_state / f"section_{int(section_number):05d}.json"


def read_section_manifest(project: ProjectPaths, section_number: int) -> dict | None:
    path = section_manifest_path(project, section_number)
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def write_section_manifest(project: ProjectPaths, section_number: int, status: str, **fields) -> dict:
    section_number = int(section_number)
    if section_number < 1:
        raise ValueError("Section numbers must be at least 1")
    current = read_section_manifest(project, section_number) or {
        "schema_version": 1,
        "project_id": project.project_id,
        "section_number": section_number,
        "created": _now(),
    }
    current.update(fields)
    current["status"] = str(status)
    current["updated"] = _now()
    _atomic_json(section_manifest_path(project, section_number), current)
    return current


def next_section_number(project: ProjectPaths) -> int:
    manifests = []
    for path in project.section_state.glob("section_*.json"):
        match = re.match(r"section_(\d+)\.json$", path.name, re.IGNORECASE)
        if not match:
            continue
        try:
            with path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            manifests.append((int(match.group(1)), str(value.get("status", ""))))
        except (OSError, ValueError, AttributeError):
            continue
    if manifests:
        incomplete = sorted(number for number, status in manifests if status not in TERMINAL_SECTION_STATES)
        terminal = [number for number, status in manifests if status in TERMINAL_SECTION_STATES]
        expected = max(terminal, default=0) + 1
        return min(incomplete) if incomplete and min(incomplete) <= expected else expected

    # Backward-compatible bootstrap for existing projects.  Once the first
    # section manifest is written, manifests become authoritative.
    numbers = []
    for path in project.metadata.glob("metadata_overview_*.npz"):
        match = re.match(r"metadata_overview_(\d+)", path.name, re.IGNORECASE)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def _section_number_from_path(path: Path) -> int | None:
    # Tile files use tile_00001-style names, so their containing section_N
    # directory is the authoritative section identity. Inspect each component
    # before falling back to legacy flat artifact filenames.
    for part in reversed(path.parts):
        match = re.fullmatch(r"section_(\d+)", part, re.IGNORECASE)
        if match:
            return int(match.group(1))
    patterns = (
        r"(?:overview|bbox|match|acquired|straightened|af_region|section)_(\d+)",
        r"(?:metadata|cropped)_overview_(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, path.name, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def rollback_candidates(project: ProjectPaths, section_number: int) -> list[str]:
    """Return the recoverable rollback plan without changing project data."""
    section_number = int(section_number)
    roots = (
        project.overview,
        project.acquired,
        project.matches,
        project.bboxes,
        project.metadata,
        project.qa,
        project.stitched,
        project.stitch_jobs,
        project.section_state,
    )
    candidates = []
    for source_root in roots:
        if not source_root.exists():
            continue
        for source in source_root.rglob("*"):
            if not source.is_file():
                continue
            number = _section_number_from_path(source)
            if number is not None and (
                number >= section_number or (section_number == 1 and number == 0)
            ):
                candidates.append(source.relative_to(project.root).as_posix())
    return sorted(set(candidates))


def _move_section_artifacts(project: ProjectPaths, section_number: int, destination: Path) -> list:
    """Move every artifact of section N and later (and their metrics) into destination."""
    moved = []
    roots = (
        project.overview,
        project.acquired,
        project.matches,
        project.bboxes,
        project.metadata,
        project.qa,
        project.stitched,
        project.stitch_jobs,
        project.section_state,
    )
    for source_root in roots:
        if not source_root.exists():
            continue
        for source in sorted(source_root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if not source.exists() or source.is_dir():
                continue
            number = _section_number_from_path(source)
            if number is None or (
                number < section_number and not (section_number == 1 and number == 0)
            ):
                continue
            relative = source.relative_to(project.root)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            moved.append(relative.as_posix())

    # Remove now-empty section directories without touching any non-empty path.
    for source_root in roots:
        if not source_root.exists():
            continue
        for folder in sorted((p for p in source_root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                folder.rmdir()
            except OSError:
                pass

    # Metrics of removed sections go to the same trash folder, so a re-acquired
    # section never mixes old and new measurements.
    from section_metrics import JSONL_NAME, METRICS_DIRNAME, csv_path, purge_sections_from

    if purge_sections_from(project.root, section_number, destination):
        moved.append(f"{METRICS_DIRNAME}/{JSONL_NAME} (records for sections >= {section_number})")
        stale_csv = csv_path(project.root)
        if stale_csv.exists():
            try:
                stale_csv.unlink()
            except OSError:
                pass
    return moved


def rollback_from_section(project: ProjectPaths, section_number: int) -> dict:
    """Recoverably remove section N and later, then reset transient state."""
    section_number = int(section_number)
    if section_number < 1:
        raise ValueError("Rollback section must be at least 1")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = (project.trash / f"rollback_from_{section_number:05d}_{timestamp}").resolve()
    destination.mkdir(parents=True, exist_ok=False)

    moved = _move_section_artifacts(project, section_number, destination)

    transient_names = (
        "tile_state.json",
        "section_context.json",
        "last_stage_position.json",
        "pre_overview_reposition_state.json",
        "shutdown_pending.txt",
        "skip_counter.txt",
        "stig_counter.txt",
    )
    for name in transient_names:
        source = project.state_file(name)
        if source.exists():
            target = destination / "state" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            moved.append(source.relative_to(project.root).as_posix())

    _atomic_json(project.state_file("tile_state.json"), {"schema_version": 2, "active": False})
    _atomic_json(project.state_file("section_context.json"), {"active": False})
    project.state_file("skip_counter.txt").write_text("0", encoding="utf-8")
    project.state_file("stig_counter.txt").write_text("0", encoding="utf-8")
    project.state_file("shutdown_pending.txt").write_text("0", encoding="utf-8")

    if section_number == 1:
        af_path = project.state_file("autofocus_region.json")
        if af_path.exists():
            target = destination / "state" / af_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(af_path), str(target))
            moved.append(af_path.relative_to(project.root).as_posix())

    report = {
        "schema_version": 1,
        "project_id": project.project_id,
        "project_name": project.name,
        "rollback_from_section": section_number,
        "created": _now(),
        "trash_path": str(destination),
        "moved_count": len(moved),
        "moved": sorted(moved),
        "next_section": next_section_number(project),
    }
    _atomic_json(destination / "rollback_report.json", report)
    return report


def discard_interrupted_section(project: ProjectPaths, section_number: int) -> dict:
    """
    Recoverably remove the leftovers of section N (and any later stragglers) when the
    microscope restarts that section after an interruption, e.g. a callback that never
    returned.  Unlike a rollback it is run inside a live sequence, so the stage position
    written by this section's start callback, the counters and the shutdown flag are kept;
    only the stale section context and tile journal are reset.
    """
    section_number = int(section_number)
    if section_number < 1:
        raise ValueError("Section must be at least 1")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = (project.trash / f"interrupted_{section_number:05d}_{timestamp}").resolve()
    destination.mkdir(parents=True, exist_ok=False)

    moved = _move_section_artifacts(project, section_number, destination)
    for name in ("tile_state.json", "section_context.json"):
        source = project.state_file(name)
        if source.exists():
            target = destination / "state" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(source), str(target))
            moved.append(source.relative_to(project.root).as_posix())
    _atomic_json(project.state_file("tile_state.json"), {"schema_version": 2, "active": False})
    _atomic_json(project.state_file("section_context.json"), {"active": False})

    report = {
        "schema_version": 1,
        "project_id": project.project_id,
        "project_name": project.name,
        "discarded_interrupted_section": section_number,
        "created": _now(),
        "trash_path": str(destination),
        "moved_count": len(moved),
        "moved": sorted(moved),
    }
    _atomic_json(destination / "discard_report.json", report)
    return report


def project_summary(project: ProjectPaths) -> dict:
    return {
        **asdict(project),
        "root": str(project.root),
        "next_section": next_section_number(project),
    }
