"""Tests for install_harnesses.py — the vision-MCP installer.

All tests redirect HOME (via monkeypatching pathlib.Path.home) to a temp dir so
real user configs are never touched. ``which`` is stubbed to None so detect()
never finds real CLIs. Run with the rest of the plugin suite:
    uv run --with pytest pytest tests/ -q
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import install_harnesses as ih


# ---------------------------------------------------------------------------
# Fixtures: isolated HOME + fake plugin tree
# ---------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    # Never resolve real CLIs / harnesses during detection.
    monkeypatch.setattr(ih, "which", lambda name: None)
    return fake_home


@pytest.fixture
def plugin(tmp_path):
    """A minimal valid plugin tree (pyproject + skill + prime_skill)."""
    p = tmp_path / "plugin"
    (p / "skill").mkdir(parents=True)
    (p / "prime_skill").mkdir()
    (p / "pyproject.toml").write_text("[project]\nname=\"ds4f-vision-mcp\"\n")
    (p / "skill" / "SKILL.md").write_text("# DSpark vision skill\n")
    (p / "prime_skill" / "SKILL.md").write_text("# Prime skill\n")
    (p / "prime_skill" / "pyproject.toml").write_text("[project]\nname=\"ds4f-vision-prime\"\n")
    return p


def make_ctx(home: Path, plugin: Path, base_url: str = "http://127.0.0.1:18889"):
    return {
        "uvx": Path("/fake/.local/bin/uvx"),
        "plugin": plugin,
        "skill": plugin / "skill",
        "base_url": base_url,
    }


# ---------------------------------------------------------------------------
# copy_skill
# ---------------------------------------------------------------------------


def test_copy_skill_copies_skill(tmp_path):
    src = tmp_path / "src"
    (src / "skill").mkdir(parents=True)
    (src / "skill" / "SKILL.md").write_text("skill\n")
    dest = tmp_path / "dest" / "ds4f-vision"
    ih.copy_skill(src / "skill", dest)
    assert (dest / "SKILL.md").read_text() == "skill\n"


def test_copy_skill_missing_skill_raises(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(FileNotFoundError):
        ih.copy_skill(src, tmp_path / "dest")


def test_copy_skill_replaces_existing_and_removes_legacy(tmp_path):
    src = tmp_path / "src"
    (src / "skill").mkdir(parents=True)
    (src / "skill" / "SKILL.md").write_text("new\n")

    dest = tmp_path / "dest" / "ds4f-vision"
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_text("old\n")
    (dest / "stale_extra.txt").write_text("junk\n")  # should be wiped

    # Legacy dir named with the old server key lives next to dest.
    legacy = tmp_path / "dest" / ih.LEGACY_SERVER_KEY
    legacy.mkdir()
    (legacy / "SKILL.md").write_text("legacy\n")

    ih.copy_skill(src / "skill", dest)

    assert (dest / "SKILL.md").read_text() == "new\n"
    assert not (dest / "stale_extra.txt").exists()  # tree replaced, not merged
    assert not legacy.exists()  # legacy removed


# ---------------------------------------------------------------------------
# upsert_mcp_servers_json
# ---------------------------------------------------------------------------


def test_upsert_creates_mcp_servers_key(tmp_path):
    path = tmp_path / "mcp.json"
    ih.upsert_mcp_servers_json(path, {"command": "/uvx"})
    data = json.loads(path.read_text())
    assert data["mcpServers"]["ds4f-vision"]["command"] == "/uvx"


def test_upsert_merges_preserving_other_servers(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"other": {"command": "/x"}}}))
    ih.upsert_mcp_servers_json(path, {"command": "/uvx"})
    data = json.loads(path.read_text())
    assert set(data["mcpServers"]) == {"other", "ds4f-vision"}


def test_upsert_drops_legacy_key(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {ih.LEGACY_SERVER_KEY: {"command": "/old"}}})
    )
    ih.upsert_mcp_servers_json(path, {"command": "/uvx"})
    data = json.loads(path.read_text())
    assert ih.LEGACY_SERVER_KEY not in data["mcpServers"]
    assert "ds4f-vision" in data["mcpServers"]


def test_upsert_applies_settings(tmp_path):
    path = tmp_path / "mcp.json"
    ih.upsert_mcp_servers_json(
        path, {"command": "/uvx"}, settings={"toolPrefix": "none"}
    )
    data = json.loads(path.read_text())
    assert data["settings"]["toolPrefix"] == "none"


# ---------------------------------------------------------------------------
# stdio_entry per style
# ---------------------------------------------------------------------------

ENTRY_ARGS = ["--from", "/fake/plugin", "ds4f-vision-mcp"]


def test_stdio_entry_pi_direct_tools():
    e = ih.stdio_entry(Path("/uvx"), Path("/fake/plugin"), "http://x:18889", style="pi")
    assert e["args"] == ENTRY_ARGS
    assert e["env"]["DSPARK_VL_BASE_URL"] == "http://x:18889"
    assert e["directTools"] == ["describe_image", "ocr_image", "compare_images"]


def test_stdio_entry_opencode_shape():
    e = ih.stdio_entry(Path("/uvx"), Path("/fake/plugin"), "http://x:18889", style="opencode")
    assert e["type"] == "local"
    assert e["command"] == ["/uvx", *ENTRY_ARGS]
    assert e["environment"]["DSPARK_VL_BASE_URL"] == "http://x:18889"
    assert e["enabled"] is True


def test_stdio_entry_unknown_style_raises():
    with pytest.raises(ValueError):
        ih.stdio_entry(Path("/uvx"), Path("/fake/plugin"), "http://x:18889", style="nope")


# ---------------------------------------------------------------------------
# parse_harnesses
# ---------------------------------------------------------------------------


def test_parse_harnesses_all():
    assert ih.parse_harnesses("all") == list(ih.SUPPORTED)


def test_parse_harnesses_comma_list():
    assert ih.parse_harnesses("opencode,omp") == ["opencode", "omp"]


def test_parse_harnesses_unknown_raises():
    with pytest.raises(SystemExit):
        ih.parse_harnesses("bogus")


# ---------------------------------------------------------------------------
# load_json / write_json (incl. JSON5 fallback for openclaw)
# ---------------------------------------------------------------------------


def test_load_json_missing_returns_empty(tmp_path):
    assert ih.load_json(tmp_path / "none.json") == {}


def test_json5_fallback(tmp_path):
    # OpenClaw uses JSON5: comments + trailing commas.
    path = tmp_path / "openclaw.json"
    path.write_text(
        "{\n  // comment\n  \"mcp\": { \"servers\": {}, },  /* block */\n}\n"
    )
    data = ih.load_json(path)
    assert "mcp" in data


def test_write_json_roundtrip(tmp_path):
    path = tmp_path / "out.json"
    ih.write_json(path, {"a": 1, "mcp": {"mcpServers": {}}})
    assert json.loads(path.read_text()) == {"a": 1, "mcp": {"mcpServers": {}}}


# ---------------------------------------------------------------------------
# Adapters: end-to-end installs against isolated HOME
# ---------------------------------------------------------------------------


def test_install_opencode_writes_json_and_skill(home, plugin):
    ctx = make_ctx(home, plugin)
    msg = ih.install_opencode(ctx)
    assert "installed" in msg

    path = home / ".config" / "opencode" / "opencode.json"
    data = json.loads(path.read_text())
    servers = data["mcp"]["servers"]
    assert "ds4f-vision" in servers
    assert servers["ds4f-vision"]["type"] == "local"
    assert servers["ds4f-vision"]["environment"]["DSPARK_VL_BASE_URL"] == ctx["base_url"]
    assert (home / ".config" / "opencode" / "skills" / "ds4f-vision" / "SKILL.md").is_file()


def test_install_opencode_removes_legacy_mcp(home, plugin):
    ctx = make_ctx(home, plugin)
    path = home / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"mcp": {"servers": {ih.LEGACY_SERVER_KEY: {"type": "local"}}}}))
    ih.install_opencode(ctx)
    data = json.loads(path.read_text())
    assert ih.LEGACY_SERVER_KEY not in data["mcp"]["servers"]


def test_install_opencode_preserves_other_mcp(home, plugin):
    ctx = make_ctx(home, plugin)
    path = home / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"mcp": {"servers": {"some-other": {"type": "local"}}}}))
    ih.install_opencode(ctx)
    data = json.loads(path.read_text())
    assert "some-other" in data["mcp"]["servers"]
    assert "ds4f-vision" in data["mcp"]["servers"]


def test_install_omp_writes_mcp_and_skill(home, plugin):
    ctx = make_ctx(home, plugin)
    msg = ih.install_omp(ctx)
    assert "installed" in msg
    path = home / ".omp" / "agent" / "mcp.json"
    data = json.loads(path.read_text())
    assert "ds4f-vision" in data["mcpServers"]
    assert (home / ".omp" / "agent" / "skills" / "ds4f-vision" / "SKILL.md").is_file()


def test_install_prime_copies_python_skill_and_env(home, plugin):
    ctx = make_ctx(home, plugin)
    msg = ih.install_prime(ctx)
    dest = home / ".prime" / "agent" / "skills" / "ds4f-vision"
    assert (dest / "SKILL.md").is_file()
    assert (dest / "pyproject.toml").is_file()
    env = (dest / "sidecar.env").read_text()
    assert f"DSPARK_VL_BASE_URL={ctx['base_url']}" in env
    settings = json.loads((home / ".prime" / "agent" / "settings.json").read_text())
    assert str(dest) in settings["skills"]


# ---------------------------------------------------------------------------
# Helper-level: YAML block for hermes / goose (guarded on pyyaml)
# ---------------------------------------------------------------------------


def test_yaml_keyed_block(yaml_available):
    if not yaml_available:
        pytest.skip("PyYAML not installed")
    block = ih._yaml_keyed_block({"command": "/uvx", "enabled": True})
    assert "ds4f-vision:" in block
    assert "/uvx" in block


@pytest.fixture
def yaml_available():
    try:
        import yaml  # noqa: F401

        return True
    except ImportError:
        return False
