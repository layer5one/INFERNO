from __future__ import annotations
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path


_DEFAULT_NOTIFICATIONS: dict = {
    "enabled": True,
    "ntfy_url": "https://ntfy.sh",
    "ntfy_topic": "jaraxxus",
    "min_severity": "warning",
}


@dataclass
class ModelProfile:
    """A named LLM endpoint configuration."""
    url: str = "http://localhost:8080/v1"
    model: str = "local"
    temperature: float = 0.1
    max_tokens: int = 4096
    api_key: str = "local"


@dataclass
class Config:
    # Service
    port: int = 8888
    identity_name: str = "Jaraxxus"
    log_dir: str = "/home/taylo/.jaraxxus/logs"
    history_max_messages: int = 200

    # Memory Lake — Phase 2
    codex_dir: str = field(default_factory=lambda: str(Path.home() / ".jaraxxus" / "codex"))
    codex_top_k: int = 3
    embedding_model: str = "all-MiniLM-L6-v2"

    # Agent behaviour
    max_retries: int = 3
    context_window_steps: int = 10
    sandbox_timeout_seconds: int = 30
    allowed_paths: list[str] = field(
        default_factory=lambda: ["/home/taylo/workspace", "/tmp/jaraxxus"]
    )

    # Model registry — keyed by role name.
    # "orchestrator" is Node A (deep reasoning / planning).
    # "coder"        is Node B (fast code generation — Phase 3).
    # "active"       is which profile the agent uses right now.
    models: dict[str, ModelProfile] = field(default_factory=lambda: {
        "orchestrator": ModelProfile(
            url="http://localhost:8080/v1",
            model="local",
            temperature=0.1,
            max_tokens=4096,
        ),
        "generator": ModelProfile(
            url="http://localhost:8081/v1",
            model="local",
            temperature=0.7,
            max_tokens=4096,
        ),
    })
    active_model: str = "orchestrator"

    # Phase 3: Node C (Pi watchdog) URL
    node_c_url: str = "http://192.168.1.27:8082"

    # Phase 3: Push notification settings
    notifications: dict = field(default_factory=lambda: dict(_DEFAULT_NOTIFICATIONS))

    # Legacy flat fields — kept for backwards compat, derived from active model.
    @property
    def nexus_url(self) -> str:
        return self.models[self.active_model].url

    @property
    def model(self) -> str:
        return self.models[self.active_model].model


def _profile_from_dict(d: dict) -> ModelProfile:
    fields = {f.name for f in dataclasses.fields(ModelProfile)}
    return ModelProfile(**{k: v for k, v in d.items() if k in fields})


def load_config(path: Path | str = "config.json") -> Config:
    path = Path(path)
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config file {path}: {e}") from e

    field_names = {f.name for f in dataclasses.fields(Config)}
    filtered = {k: v for k, v in data.items() if k in field_names}

    # Deserialise nested model registry
    if "models" in filtered:
        filtered["models"] = {
            role: _profile_from_dict(prof)
            for role, prof in filtered["models"].items()
        }

    # Merge notifications with defaults so partial overrides work
    if "notifications" in filtered:
        if not isinstance(filtered["notifications"], dict):
            raise ValueError(
                f"Config field 'notifications' must be a dict, "
                f"got {type(filtered['notifications']).__name__}"
            )
        notif = dict(_DEFAULT_NOTIFICATIONS)
        notif.update(filtered["notifications"])
        filtered["notifications"] = notif

    return Config(**filtered)
