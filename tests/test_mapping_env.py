import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import mapping_env as m


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for name in ("MAPANYTHING_PY", "MAPANYTHING_REPO", "BA_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(m, "LOCAL", tmp_path / "local_paths.json")
    monkeypatch.setattr(m, "ROOT", tmp_path)


def test_shell_wins_over_file(monkeypatch):
    m.LOCAL.write_text(json.dumps({"BA_PYTHON": "file"}))
    assert m.setting("BA_PYTHON") == "file"
    monkeypatch.setenv("BA_PYTHON", "shell")
    assert m.setting("BA_PYTHON") == "shell"


def test_missing_package_says_how_to_install():
    with pytest.raises(SystemExit, match="setup_mapping.sh"):
        m.python_with("no_such_package_here", "MAPANYTHING_PY")


def test_wrong_path_is_named(monkeypatch):
    monkeypatch.setenv("BA_PYTHON", "/no/such/python")
    with pytest.raises(SystemExit, match="/no/such/python"):
        m.ba_python()


def test_ba_environment_from_setup_is_found(tmp_path):
    made = tmp_path / ".venv-ba/bin/python"
    made.parent.mkdir(parents=True)
    made.touch()
    assert m.ba_python() == str(made)


def test_mapanything_source_folder_goes_on_the_path(monkeypatch, tmp_path):
    (tmp_path / "ma/mapanything").mkdir(parents=True)
    monkeypatch.setenv("MAPANYTHING_REPO", str(tmp_path / "ma"))
    python, env = m.mapanything()
    assert python == sys.executable and env["PYTHONPATH"].split(":")[0] == str(tmp_path / "ma")


def test_commercial_stack_imports_zero_maploc():
    """--stack commercial must never import non-commercial maploc/ modules."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    code = (
        f"import sys; sys.path[:0] = [{str(root / 'tools')!r}, {str(root)!r}]; "
        "import geo_utils, pf_core, fuse_gps, gps_track, bench_autocompass_ground; "
        "bad = [k for k in sys.modules if k == 'maploc' or k.startswith('maploc.')]; "
        "assert not bad, bad"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
