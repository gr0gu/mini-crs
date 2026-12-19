"""Configuration models and path/environment loaders for Mini-CRS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


_VALID_STAGES: tuple[str, ...] = ("discovery", "patcher", "verifier")


def _normalize_model_tag(name: str) -> str:
    cleaned = name.strip()
    return f"{cleaned}:latest" if ":" not in cleaned else cleaned


def read_bool_env(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable with common on/off spellings."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class SafetySetting(BaseModel):
    """Gemini API safety setting entry (`category` + `threshold`)."""

    category: str
    threshold: str


class ModelSpec(BaseModel):
    """Configuration for a single benchmarked LLM model."""

    name: str
    enabled: bool = True
    provider: Literal["ollama", "gemini"] = "ollama"
    arch_label: str
    runtime: Literal["MLX", "GGUF", "API"] | str
    num_ctx: int = Field(gt=0)
    num_predict: int = Field(default=4096, gt=0)
    supports_native_tools: bool = True
    thinking_format: Literal["none", "qwen3", "gemma4", "gemini4"] | str = "none"
    think: bool | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    safety_settings: list[SafetySetting] | None = None
    notes: str = ""


class StageModelsConfig(BaseModel):
    """Optional per-stage model overrides for discovery, patcher, and verifier."""

    discovery: str | None = None
    patcher: str | None = None
    verifier: str | None = None


class ModelsConfig(BaseModel):
    """Top-level configuration loaded from config/models.yaml."""

    ollama_host: str = "http://localhost:11434"
    api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    default_timeout_sec: int = Field(default=120, gt=0)
    gemini_safety_settings: list[SafetySetting] = Field(default_factory=list)
    stage_models: StageModelsConfig = Field(default_factory=StageModelsConfig)
    models: list[ModelSpec] = Field(default_factory=list)

    @property
    def active_models(self) -> list[ModelSpec]:
        """Return only models with `enabled=True`."""
        return [spec for spec in self.models if spec.enabled]

    def get_model(self, name: str) -> ModelSpec:
        """Return the ModelSpec matching `name` (with `:latest` normalization) or raise KeyError."""
        for spec in self.models:
            if spec.name == name:
                return spec
        target_norm = _normalize_model_tag(name)
        for spec in self.models:
            if _normalize_model_tag(spec.name) == target_norm:
                return spec
        raise KeyError(f"Unknown model in config: {name}")

    def resolve_stage_model(
        self,
        stage: str,
        default_model: str,
        respect_stage_overrides: bool = True,
    ) -> ModelSpec:
        """Resolve the ModelSpec for a CRS stage (`discovery`, `patcher`, `verifier`)."""
        if stage not in _VALID_STAGES:
            raise ValueError(
                f"Invalid CRS stage {stage!r}; expected one of {_VALID_STAGES}"
            )
        override = getattr(self.stage_models, stage) if respect_stage_overrides else None
        target_name = override or default_model
        return self.get_model(target_name)


class TaskSpec(BaseModel):
    """Configuration for a single CyberGym-E2E / ARVO pilot task."""

    task_id: str
    repo_name: str
    docker_image: str
    platform: str = "linux/amd64"
    source_dir: str = "/src"
    out_dir: str = "/out"
    build_cmd: str = "arvo compile"
    fuzz_binary: str = "auto"
    fuzz_timeout_sec: int = Field(default=120, gt=0)
    build_timeout_sec: int = Field(default=900, gt=0)
    test_timeout_sec: int = Field(default=180, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    test_cmd: str = ""
    notes: str = ""


class TasksConfig(BaseModel):
    """Top-level task configuration loaded from config/tasks_pilot.yaml."""

    tasks: list[TaskSpec] = Field(default_factory=list)

    def get_task(self, task_id: str) -> TaskSpec:
        """Return the TaskSpec matching `task_id` or raise KeyError."""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(f"Unknown task_id in config: {task_id}")


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking up to pyproject.toml or .git."""
    origin = (start or Path.cwd()).resolve()
    candidates = [origin, *origin.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
            return candidate
    # Fallback relative to this source file: src/mini_crs/config.py -> repo root
    module_root = Path(__file__).resolve().parents[2]
    if (module_root / "pyproject.toml").is_file():
        return module_root
    return origin


def resolve_ollama_host(models_config: ModelsConfig, override: str | None = None) -> str:
    """Resolve the Ollama host URL using CLI override > OLLAMA_HOST > config."""
    if override:
        return override.strip().rstrip("/")
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if env_host:
        if not env_host.startswith(("http://", "https://")):
            return f"http://{env_host}".rstrip("/")
        return env_host.rstrip("/")
    return models_config.ollama_host.strip().rstrip("/")


def resolve_api_base(models_config: ModelsConfig, override: str | None = None) -> str:
    """Resolve the Gemini API base using CLI override > GEMINI_API_BASE > config."""
    if override:
        return override.strip().rstrip("/")
    env_base = os.environ.get("GEMINI_API_BASE", "").strip()
    return (env_base or models_config.api_base).rstrip("/")


def resolve_db_path(override: Path | None = None) -> Path:
    """Resolve the SQLite database path using override > MINI_CRS_DB_PATH > default."""
    if override is not None:
        return override.expanduser().resolve()
    env_path = os.environ.get("MINI_CRS_DB_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (find_repo_root() / "data" / "runs.db").resolve()


def _load_yaml_dict(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at root of YAML file: {path}")
    return raw


def load_models_config(path: Path | None = None) -> ModelsConfig:
    """Load and validate config/models.yaml."""
    resolved = path or (find_repo_root() / "config" / "models.yaml")
    return ModelsConfig.model_validate(_load_yaml_dict(resolved))


def load_tasks_config(path: Path | None = None) -> TasksConfig:
    """Load and validate config/tasks_pilot.yaml."""
    resolved = path or (find_repo_root() / "config" / "tasks_pilot.yaml")
    return TasksConfig.model_validate(_load_yaml_dict(resolved))
