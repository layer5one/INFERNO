import pytest
from pathlib import Path
from mcp_servers.filesystem.server import (
    read_file, write_file, list_directory, create_directory,
    is_allowed_path
)

ALLOWED = ["/tmp/jaraxxus_test"]

def test_allowed_path_inside():
    assert is_allowed_path("/tmp/jaraxxus_test/foo.txt", ALLOWED) is True

def test_allowed_path_outside():
    assert is_allowed_path("/etc/passwd", ALLOWED) is False

def test_allowed_path_traversal():
    assert is_allowed_path("/tmp/jaraxxus_test/../etc/passwd", ALLOWED) is False

@pytest.mark.asyncio
async def test_write_and_read_file(tmp_path):
    path = str(tmp_path / "hello.txt")
    result = await write_file(path, "hello world", allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    result2 = await read_file(path, allowed_paths=[str(tmp_path)])
    assert result2["content"] == "hello world"

@pytest.mark.asyncio
async def test_read_nonexistent(tmp_path):
    result = await read_file(str(tmp_path / "nope.txt"), allowed_paths=[str(tmp_path)])
    assert result["success"] is False
    assert "not found" in result["error"].lower()

@pytest.mark.asyncio
async def test_write_outside_allowed(tmp_path):
    result = await write_file("/etc/evil.txt", "bad", allowed_paths=[str(tmp_path)])
    assert result["success"] is False
    assert "not allowed" in result["error"].lower()

@pytest.mark.asyncio
async def test_list_directory(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    result = await list_directory(str(tmp_path), allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    names = [e["name"] for e in result["entries"]]
    assert "a.txt" in names
    assert "b.txt" in names

@pytest.mark.asyncio
async def test_create_directory(tmp_path):
    new_dir = str(tmp_path / "subdir")
    result = await create_directory(new_dir, allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    assert Path(new_dir).is_dir()

@pytest.mark.asyncio
async def test_create_directory_outside_allowed(tmp_path):
    bad_dir = "/tmp/definitely_not_in_allowed"
    result = await create_directory(bad_dir, allowed_paths=[str(tmp_path)])
    assert result["success"] is False
    assert "not allowed" in result["error"].lower()

def test_allowed_path_prefix_collision():
    """'/tmp/jaraxxus_evil' must NOT pass when '/tmp/jaraxxus' is allowed."""
    assert is_allowed_path("/tmp/jaraxxus_evil/file.txt", ["/tmp/jaraxxus"]) is False
