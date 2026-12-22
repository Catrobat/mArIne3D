from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import trimesh
from shapely.geometry import Point

from animgen import cli
from animgen.core.spline import Spline


def _make_curved_tube_glb(path: Path) -> trimesh.Trimesh:
    """Create a curved tubular mesh and export it as a GLB file."""
    control_points = [
        [0.0, 0.0, 0.0],
        [0.6, 0.0, 1.0],
        [1.2, 0.0, 2.0],
        [0.6, 0.0, 3.0],
        [0.0, 0.0, 4.0],
    ]
    pts = [torch.tensor(pt, dtype=torch.float32) for pt in control_points]
    spline = Spline(pts, alpha=0.5)
    curve_tensors = spline.evaluate_curve(num_points_per_segment=8)
    curve_pts = np.array([t.detach().cpu().numpy() for t in curve_tensors])

    circle_poly = Point(0, 0).buffer(0.25, quad_segs=8)
    mesh = trimesh.creation.sweep_polygon(circle_poly, curve_pts)
    mesh.export(str(path))
    return mesh


def test_main_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main([])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Procedural Animation Generation Framework" in captured.out


@pytest.mark.parametrize(
    "argv",
    [
        ["process", "-m", "nonexistent_model.glb"],
        ["autorig", "-m", "nonexistent_model.glb"],
        ["straighten", "-m", "nonexistent_model.glb"],
        ["info", "-m", "nonexistent_model.glb"],
    ],
)
def test_missing_model_returns_error(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 1
    assert "Model file not found" in captured.err


def test_info_command_on_glb(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_path = tmp_path / "box.glb"
    trimesh.creation.box(extents=(1.0, 2.0, 3.0)).export(str(model_path))

    rc = cli.main(["info", "-m", str(model_path)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Geometry Overview" in captured.out
    assert "glTF Articulation & Animation" in captured.out
    assert "Vertices:" in captured.out


def test_straighten_command_end_to_end(tmp_path: Path) -> None:
    input_path = tmp_path / "curved.glb"
    output_path = tmp_path / "curved_straight_y.glb"
    curved_mesh = _make_curved_tube_glb(input_path)

    rc = cli.main(
        ["straighten", "-m", str(input_path), "-o", str(output_path), "--axis", "y"]
    )
    assert rc == 0
    assert output_path.exists()

    loaded = trimesh.load(str(output_path))
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    assert isinstance(loaded, trimesh.Trimesh)
    assert len(loaded.vertices) == len(curved_mesh.vertices)

    # Curved tube had significant X excursion; straightening along Y collapses X/Z spread.
    orig_x_span = float(np.ptp(curved_mesh.vertices[:, 0]))
    straight_x_span = float(np.ptp(loaded.vertices[:, 0]))
    assert straight_x_span < orig_x_span * 0.7


def test_straighten_command_default_output_path(tmp_path: Path) -> None:
    input_path = tmp_path / "tube.glb"
    _make_curved_tube_glb(input_path)

    rc = cli.main(["straighten", "-m", str(input_path)])
    assert rc == 0
    assert (tmp_path / "tube_straight.glb").exists()


def test_autorig_forwards_no_straighten_and_exports(tmp_path: Path) -> None:
    input_path = tmp_path / "fish.glb"
    output_path = tmp_path / "out" / "fish_rigged.glb"
    trimesh.creation.icosphere().export(str(input_path))

    mock_pipeline = MagicMock()
    mock_pipeline.export.return_value = output_path

    with patch("animgen.cli.FishModels", return_value=mock_pipeline) as fish_cls:
        rc = cli.main(
            [
                "autorig",
                "-m",
                str(input_path),
                "-s",
                "fish",
                "-o",
                str(output_path),
                "--no-straighten",
            ]
        )

    assert rc == 0
    fish_cls.assert_called_once()
    assert fish_cls.call_args.kwargs["straighten_mesh"] is False
    mock_pipeline.autorig.assert_called_once_with()
    mock_pipeline.export.assert_called_once_with(output_path, animation=None)


def test_process_serpentine_forwards_n_bones(tmp_path: Path) -> None:
    input_path = tmp_path / "eel.glb"
    output_path = tmp_path / "eel_animated.glb"
    trimesh.creation.icosphere().export(str(input_path))

    mock_pipeline = MagicMock()
    mock_pipeline.export.return_value = output_path

    with patch("animgen.cli.SerpentineModels", return_value=mock_pipeline) as serp_cls:
        rc = cli.main(
            [
                "process",
                "-m",
                str(input_path),
                "-s",
                "serpentine",
                "-o",
                str(output_path),
                "--n-bones",
                "16",
            ]
        )

    assert rc == 0
    serp_cls.assert_called_once()
    assert serp_cls.call_args.kwargs["n_bones"] == 16
    mock_pipeline.process.assert_called_once_with()
    mock_pipeline.export.assert_called_once_with(output_path)
