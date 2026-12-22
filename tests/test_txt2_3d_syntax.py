import ast
import inspect
from pathlib import Path


def test_txt2_3d_modules_parse_without_syntax_errors() -> None:
    txt2_3d_dir = Path(__file__).resolve().parent.parent / "txt2_3D"
    py_files = sorted(txt2_3d_dir.glob("*.py"))
    assert py_files, "Expected Python files in txt2_3D/"

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))


def test_generate_mesh_signature_has_default_runtime() -> None:
    from txt2_3D.utils import generate_mesh

    sig = inspect.signature(generate_mesh)
    assert sig.parameters["mesh_pipeline"].default is None
    assert sig.parameters["runtime"].default is True
