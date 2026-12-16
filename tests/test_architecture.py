import ast
import os
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "video_to_movement"
DOC_LIMIT = 2_000


def project_imports(path, package):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imports = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            imports = (
                [(f"{module}.{alias.name}", None) for alias in node.names]
                if module == PACKAGE.name
                else [(module, alias.name) for alias in node.names]
            )
        else:
            continue
        for module, symbol in imports:
            if module.startswith(f"{PACKAGE.name}."):
                yield module.split(".")[1:], symbol, node.lineno


def public_exports(owner):
    facade = PACKAGE / owner / "__init__.py"
    if not facade.is_file():
        return set()
    source = facade.read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return set()


def import_violation(owner, path_parts, symbol):
    target = path_parts[0]
    if target in {owner, "__version__"}:
        return None
    if owner != "pipeline" and (target != "common" or owner in {"common", "__init__"}):
        return f"{owner} → {target} reverses the dependency direction"
    if len(path_parts) != 1 or symbol not in public_exports(target):
        return f"{owner} must import public exports from {target}"
    return None


def test_project_imports_follow_module_boundaries():
    violations = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        owner = relative.parts[0] if len(relative.parts) > 1 else path.stem
        package = ".".join((PACKAGE.name, *relative.parent.parts))
        for path_parts, symbol, line in project_imports(path, package):
            message = import_violation(owner, path_parts, symbol)
            if message:
                violations.append(f"{path.relative_to(ROOT)}:{line}: {message}")
    assert not violations, "\n".join(violations)


def test_boundary_check_rejects_private_stage_imports(tmp_path):
    stage = tmp_path / "runner.py"
    stage.write_text(
        "from ..vision.config import SAM3DBODY_BACKEND\n"
        "from ..vision import _private\n"
        "from ..vision import SAM3DBODY_BACKEND\n",
        encoding="utf-8",
    )
    imports = project_imports(stage, f"{PACKAGE.name}.pipeline")
    assert [
        line for parts, symbol, line in imports if import_violation("pipeline", parts, symbol)
    ] == [1, 2]


def test_project_navigation_stays_short():
    local_resource_dirs = {
        ROOT / directory
        for directory in (
            "data/raw_videos", "data/checkpoints", "runs", "runtime",
            "reference/papers", "reference/third_party", "reference/robots",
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
