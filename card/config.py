"""Runtime configuration and YAML loading.

Model names, endpoints and credentials are supplied through environment
variables or an interactive prompt.  Literal values may also be placed in the
``api:`` block of a pipeline YAML for local use, but files under ``configs/``
are tracked, so real credentials must not be committed to the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    data_root: Path
    work_dir: Path
    api_base: str = ""
    api_key: str = ""
    api_key_env: str = "CARD_API_KEY"
    prompt_if_missing: bool = True
    retries: int = 5
    timeout: int = 120
    max_tokens: int = 512

    rewrite_model: str = ""
    judge_model: str = ""
    sentiment_model: str = ""
    base_model: str = ""

    rewrite_temperature: float | None = 1.2
    rewrite_top_p: float | None = None
    rewrite_max_tokens: int = 512
    judge_temperature: float | None = 0.3
    revision_temperature: float | None = None
    judge_max_tokens: int = 1024
    revision_max_tokens: int = 1024
    sample_temperature: float | None = 1.2
    sample_top_p: float | None = 0.95
    sample_n: int = 3
    sample_enable_thinking: bool = False
    sample_max_tokens: int = 1024

    judge_json_mode: bool = True
    judge_parallel: bool = True
    revision_json_mode: bool = True
    sample_json_mode: bool = True

    dl_ratio_threshold: float = 0.05
    complexity_threshold: float = 0.536476212
    complexity_delta_threshold: float = 0.1
    sentiment_temperature: float | None = 0.0
    sentiment_max_tokens: int = 16
    sentiment_system_prompt: str = "You are a sentiment classification assistant."
    random_seed: int = 20261228
    bootstrap_replicates: int = 10000

    @classmethod
    def from_env(
        cls,
        data_root: str | Path = "data",
        work_dir: str | Path = "results",
    ) -> "Settings":
        def optional_float(name: str, default: float | None) -> float | None:
            value = _env(name)
            return float(value) if value else default

        return cls(
            data_root=Path(data_root),
            work_dir=Path(work_dir),
            api_base=_env("CARD_API_BASE_URL"),
            api_key=_env("CARD_API_KEY"),
            rewrite_model=_env("CARD_REWRITE_MODEL"),
            judge_model=_env("CARD_JUDGE_MODEL"),
            sentiment_model=_env("CARD_SENTIMENT_MODEL"),
            base_model=_env("CARD_BASE_MODEL"),
            dl_ratio_threshold=optional_float("CARD_DL_RATIO_THRESHOLD", 0.05),
            complexity_threshold=optional_float("CARD_COMPLEXITY_THRESHOLD", 0.536476212),
            complexity_delta_threshold=optional_float("CARD_COMPLEXITY_DELTA_THRESHOLD", 0.1),
            rewrite_temperature=optional_float("CARD_REWRITE_TEMPERATURE", 1.2),
            rewrite_top_p=optional_float("CARD_REWRITE_TOP_P", None),
            rewrite_max_tokens=int(_env("CARD_REWRITE_MAX_TOKENS", "512")),
            judge_temperature=optional_float("CARD_JUDGE_TEMPERATURE", 0.3),
            revision_temperature=optional_float("CARD_REVISION_TEMPERATURE", None),
            judge_max_tokens=int(_env("CARD_JUDGE_MAX_TOKENS", "1024")),
            revision_max_tokens=int(_env("CARD_REVISION_MAX_TOKENS", "1024")),
            sample_temperature=optional_float("CARD_SAMPLE_TEMPERATURE", 1.2),
            sample_top_p=optional_float("CARD_SAMPLE_TOP_P", 0.95),
            sample_n=int(_env("CARD_SAMPLE_N", "3")),
            sample_enable_thinking=_env("CARD_SAMPLE_ENABLE_THINKING", "0") in ("1", "true", "True"),
            sample_max_tokens=int(_env("CARD_SAMPLE_MAX_TOKENS", "1024")),
            max_tokens=int(_env("CARD_API_MAX_TOKENS", "512")),
            timeout=int(_env("CARD_API_TIMEOUT", "120")),
            retries=int(_env("CARD_API_RETRIES", "5")),
            random_seed=int(_env("CARD_RANDOM_SEED", "20261228")),
            bootstrap_replicates=int(_env("CARD_BOOTSTRAP_REPLICATES", "10000")),
        )

    def require_api(self, model: str) -> None:
        if not model:
            raise RuntimeError(
                "API model is not configured; set the relevant model environment "
                "variable (or configure it in configs/pipeline/*.yaml)."
            )

    @property
    def prompts_dir(self) -> Path:
        # Prompts live next to the package in a source checkout (run commands
        # from the repository root, or use an editable install).
        candidates = [
            Path(__file__).resolve().parents[1] / "prompts",
            Path.cwd() / "prompts",
        ]
        for path in candidates:
            if path.is_dir():
                return path
        return candidates[0]


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _env_set(*names: str) -> bool:
    """True when any of the given environment variables is set (non-empty)."""
    return any(os.environ.get(name, "").strip() for name in names)


def apply_default_config(settings: Settings, path: str | Path) -> Settings:
    """Apply the global (non-API) settings from configs/pipeline/default.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return settings
    cfg = _load_yaml(cfg_path)
    if "complexity_threshold" in cfg and not _env_set("CARD_COMPLEXITY_THRESHOLD"):
        settings.complexity_threshold = float(cfg["complexity_threshold"])
    if "dl_ratio_threshold" in cfg and not _env_set("CARD_DL_RATIO_THRESHOLD"):
        settings.dl_ratio_threshold = float(cfg["dl_ratio_threshold"])
    if "random_seed" in cfg and not _env_set("CARD_RANDOM_SEED"):
        settings.random_seed = int(cfg["random_seed"])
    if "bootstrap_replicates" in cfg and not _env_set("CARD_BOOTSTRAP_REPLICATES"):
        settings.bootstrap_replicates = int(cfg["bootstrap_replicates"])
    return settings


def _resolve_value(env_names: list[Any], direct_values: list[Any], existing: str) -> str:
    """Resolve an API setting: environment variable first, then literal YAML."""
    for env_name in env_names:
        if env_name:
            value = os.environ.get(str(env_name), "").strip()
            if value:
                return value
    for value in direct_values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return existing


def apply_pipeline_config(settings: Settings, path: str | Path) -> Settings:
    """Apply a stage YAML file to a Settings instance.

    API settings may be given either as ``*_env`` environment-variable names
    or as literal YAML values (``base_url``, ``api_key``, ``rewrite_model``,
    ``sentiment_model``, ``judge_model``, ``revision_model``, ``base_model``).
    Environment variables take precedence over literal YAML values.
    """
    cfg = _load_yaml(path)
    api = cfg.get("api", {}) or {}
    settings.api_base = _resolve_value(
        [api.get("base_url_env"), "CARD_API_BASE_URL"],
        [api.get("base_url"), api.get("api_base")],
        settings.api_base,
    )
    if "api_key_env" in api and api.get("api_key_env"):
        settings.api_key_env = str(api.get("api_key_env"))
    settings.api_key = _resolve_value(
        [settings.api_key_env, "CARD_API_KEY"],
        [api.get("api_key")],
        settings.api_key,
    )
    if "prompt_if_missing" in api:
        settings.prompt_if_missing = bool(api["prompt_if_missing"])
    if "timeout" in api and not _env_set("CARD_API_TIMEOUT"):
        settings.timeout = int(api["timeout"])
    if "retries" in api and not _env_set("CARD_API_RETRIES"):
        settings.retries = int(api["retries"])
    if "max_tokens" in api and not _env_set("CARD_API_MAX_TOKENS"):
        settings.max_tokens = int(api["max_tokens"])

    settings.rewrite_model = _resolve_value(
        [api.get("model_env"), api.get("rewrite_model_env"), "CARD_REWRITE_MODEL"],
        [api.get("rewrite_model"), api.get("model")],
        settings.rewrite_model,
    )
    settings.sentiment_model = _resolve_value(
        [api.get("sentiment_model_env"), "CARD_SENTIMENT_MODEL"],
        [api.get("sentiment_model")],
        settings.sentiment_model,
    )
    settings.judge_model = _resolve_value(
        [api.get("judge_model_env"), "CARD_JUDGE_MODEL"],
        [api.get("judge_model")],
        settings.judge_model,
    )
    settings.base_model = _resolve_value(
        [api.get("base_model_env"), "CARD_BASE_MODEL"],
        [api.get("base_model")],
        settings.base_model,
    )

    # Rewrite stage. CARD_* environment variables take precedence over YAML.
    if "temperature" in api and not _env_set("CARD_REWRITE_TEMPERATURE"):
        settings.rewrite_temperature = api.get("temperature")
    if "top_p" in api and not _env_set("CARD_REWRITE_TOP_P"):
        settings.rewrite_top_p = api.get("top_p")
    if "max_tokens" in api and not _env_set("CARD_REWRITE_MAX_TOKENS"):
        settings.rewrite_max_tokens = int(api["max_tokens"])
    filters = cfg.get("filters", {}) or {}
    if "dl_ratio_threshold" in filters and not _env_set("CARD_DL_RATIO_THRESHOLD"):
        settings.dl_ratio_threshold = float(filters["dl_ratio_threshold"])
    if "complexity_threshold" in filters and not _env_set("CARD_COMPLEXITY_THRESHOLD"):
        settings.complexity_threshold = float(filters["complexity_threshold"])
    if "complexity_delta_threshold" in filters and not _env_set("CARD_COMPLEXITY_DELTA_THRESHOLD"):
        settings.complexity_delta_threshold = float(filters["complexity_delta_threshold"])
    sentiment_cfg = filters.get("sentiment_check", {}) or {}
    if "system_prompt" in sentiment_cfg:
        settings.sentiment_system_prompt = str(sentiment_cfg["system_prompt"])
    if "temperature" in sentiment_cfg:
        settings.sentiment_temperature = sentiment_cfg.get("temperature")
    if "max_tokens" in sentiment_cfg:
        settings.sentiment_max_tokens = int(sentiment_cfg["max_tokens"])

    # Multi-agent stage: revision uses the rewrite-model slot. Only override it
    # for configs that actually define the revision model so rewrite-stage
    # configs keep using CARD_REWRITE_MODEL.  The revision model is resolved
    # strictly (empty when unset) so it never silently falls back to another
    # model; revise_record raises a clear error instead.
    if ("revision" in cfg or "revision_model_env" in api
            or "revision_model" in api):
        settings.rewrite_model = _resolve_value(
            [api.get("revision_model_env"), "CARD_REVISION_MODEL"],
            [api.get("revision_model")],
            "",
        )
    judges = cfg.get("judges", {}) or {}
    if "temperature" in judges and not _env_set("CARD_JUDGE_TEMPERATURE"):
        settings.judge_temperature = judges.get("temperature")
    if "response_format" in judges:
        settings.judge_json_mode = judges.get("response_format") == "json_object"
    if "parallel" in judges:
        settings.judge_parallel = bool(judges["parallel"])
    if "max_tokens" in judges and not _env_set("CARD_JUDGE_MAX_TOKENS"):
        settings.judge_max_tokens = int(judges["max_tokens"])
    revision = cfg.get("revision", {}) or {}
    if "temperature" in revision and not _env_set("CARD_REVISION_TEMPERATURE"):
        settings.revision_temperature = revision.get("temperature")
    if "response_format" in revision:
        settings.revision_json_mode = revision.get("response_format") == "json_object"
    if "max_tokens" in revision and not _env_set("CARD_REVISION_MAX_TOKENS"):
        settings.revision_max_tokens = int(revision["max_tokens"])

    # Sampling stage.
    sampling = cfg.get("sampling", {}) or {}
    if "n_samples" in sampling and not _env_set("CARD_SAMPLE_N"):
        settings.sample_n = int(sampling["n_samples"])
    if "temperature" in sampling and not _env_set("CARD_SAMPLE_TEMPERATURE"):
        settings.sample_temperature = sampling.get("temperature")
    if "top_p" in sampling and not _env_set("CARD_SAMPLE_TOP_P"):
        settings.sample_top_p = sampling.get("top_p")
    if "enable_thinking" in sampling and not _env_set("CARD_SAMPLE_ENABLE_THINKING"):
        settings.sample_enable_thinking = bool(sampling["enable_thinking"])
    if "response_format" in sampling:
        settings.sample_json_mode = sampling.get("response_format") == "json_object"
    if "max_tokens" in sampling and not _env_set("CARD_SAMPLE_MAX_TOKENS"):
        settings.sample_max_tokens = int(sampling["max_tokens"])

    return settings
