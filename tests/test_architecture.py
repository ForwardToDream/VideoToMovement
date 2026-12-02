import ast
import os
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "video_to_movement"
DOC_LIMIT = 2_000


def project_imports(path):
    relative = path.relative_to(PACKAGE)
    package = ".".join((PACKAGE.name, *relative.parent.parts))
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), package)
            names = (
                [f"{name}.{alias.name}" for alias in node.names]
                if name == PACKAGE.name
                else [name]
            )
        else:
            continue
        for name in names:
            if name.startswith(f"{PACKAGE.name}."):
                yield name.split(".")[1], node.lineno


def test_project_imports_follow_module_boundaries():
    violations = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        owner = relative.parts[0] if len(relative.parts) > 1 else path.stem
        for target, line in project_imports(path):
            if target in {owner, "__version__"}:
                continue
            if owner == "pipeline" or (owner not in {"common", "__init__"} and target == "common"):
                continue
            violations.append(f"{path.relative_to(ROOT)}:{line}: {owner} → {target}")
    assert not violations, "\n".join(violations)


def test_project_navigation_stays_short():
    local_resource_dirs = {
        ROOT / directory
        for directory in (
            "data/raw_videos", "data/checkpoints", "data/human_motion",
            "data/retargeted_motion", "data/optimized_motion", "experiments/logs",
            "reference/papers", "reference/third_party",
        )
    }
    oversized = []
    for directory, dirs, files in os.walk(ROOT):
        path = Path(directory)
        dirs[:] = [name for name in dirs if not name.startswith(".") and name != "__pycache__"]
        if path in local_resource_dirs:
            dirs.clear()
        for name in {"README.md", "AGENTS.md"}.intersection(files):
            if len((path / name).read_text(encoding="utf-8")) > DOC_LIMIT:
                oversized.append(str((path / name).relative_to(ROOT)))
    assert not oversized, f"Over {DOC_LIMIT} characters: {', '.join(oversized)}"
