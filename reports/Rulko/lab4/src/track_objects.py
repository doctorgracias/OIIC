from dataclasses import dataclass
from pathlib import Path
from ultralytics import YOLO


@dataclass(frozen=True)
class TrackerRunConfig:
    label: str
    tracker: str
    run_name: str


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parent


def resolve_model_path(project_root: Path, relative_weights: str) -> Path:
    candidate = project_root / relative_weights
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Weights file not found: {candidate}. "
        "Check the relative path or pass it via arguments."
    )


def run_single_tracker(
    model: YOLO,
    source: Path,
    output_project: Path,
    config: TrackerRunConfig,
) -> None:
    print(f"Running {config.label}...")
    stream = model.track(
        source=str(source),
        tracker=config.tracker,
        save=True,
        project=str(output_project),
        name=config.run_name,
        stream=True,
    )
    for _ in stream:
        pass


def run_tracker_suite(
    configs: list[TrackerRunConfig],
    weights_rel_path: str = "runs/detect/yolo12s_vehicles-2/weights/best.pt",
    video_rel_path: str = "video1.mp4",
    output_rel_dir: str = "runs/track",
) -> None:
    project_root = resolve_project_root()
    model_path = resolve_model_path(project_root, weights_rel_path)
    video_source = project_root / video_rel_path
    output_project = project_root / output_rel_dir

    if not video_source.exists():
        raise FileNotFoundError(f"Video source not found: {video_source}")

    model = YOLO(str(model_path))

    for cfg in configs:
        run_single_tracker(
            model=model,
            source=video_source,
            output_project=output_project,
            config=cfg,
        )