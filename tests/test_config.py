import json, pytest
from pathlib import Path
from jaraxxus.config import Config, load_config

def test_load_config_defaults(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.port == 8888
    assert cfg.max_retries == 3
    assert cfg.nexus_url == "http://localhost:8080/v1"

def test_load_config_overrides(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"port": 9000, "max_retries": 5}))
    cfg = load_config(cfg_file)
    assert cfg.port == 9000
    assert cfg.max_retries == 5

def test_config_allowed_paths_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.allowed_paths == ["/home/taylo/workspace", "/tmp/jaraxxus"]


def test_config_codex_dir_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.codex_dir == str(Path.home() / ".jaraxxus" / "codex")


def test_config_codex_top_k_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.codex_top_k == 3


def test_config_embedding_model_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.embedding_model == "all-MiniLM-L6-v2"


def test_config_codex_dir_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"codex_dir": "/custom/codex"}')
    cfg = load_config(cfg_file)
    assert cfg.codex_dir == "/custom/codex"


def test_config_memory_lake_all_fields_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "codex_dir": "/custom/codex",
        "codex_top_k": 10,
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
    }))
    cfg = load_config(cfg_file)
    assert cfg.codex_dir == "/custom/codex"
    assert cfg.codex_top_k == 10
    assert cfg.embedding_model == "sentence-transformers/all-mpnet-base-v2"

def test_config_notifications_defaults(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.notifications["enabled"] is True
    assert cfg.notifications["ntfy_url"] == "https://ntfy.sh"
    assert cfg.notifications["ntfy_topic"] == "jaraxxus"
    assert cfg.notifications["min_severity"] == "warning"

def test_config_notifications_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "notifications": {"ntfy_topic": "my-topic", "min_severity": "critical"}
    }))
    cfg = load_config(cfg_file)
    assert cfg.notifications["ntfy_topic"] == "my-topic"
    assert cfg.notifications["min_severity"] == "critical"
    assert cfg.notifications["ntfy_url"] == "https://ntfy.sh"  # default preserved

def test_config_node_c_url_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.node_c_url == "http://192.168.1.27:8082"

def test_config_node_c_url_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"node_c_url": "http://pitest:8082"}))
    cfg = load_config(cfg_file)
    assert cfg.node_c_url == "http://pitest:8082"
