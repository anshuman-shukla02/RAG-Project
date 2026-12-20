"""Load, validate, and render versioned prompts from prompts/prompt_library.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.config import PROMPT_LIBRARY_FILE

REQUIRED_PROMPT_FIELDS = (
    "name",
    "version",
    "description",
    "system_instruction",
    "user_template",
)


@dataclass(frozen=True)
class PromptTemplate:
    """Immutable representation of a single prompt mode."""

    mode: str
    name: str
    version: str
    description: str
    system_instruction: str
    user_template: str
    internal: bool = False


class PromptManager:
    """Manages versioned prompt templates loaded from a YAML library."""

    def __init__(self, library_path: Path | str | None = None) -> None:
        self.library_path: Path = Path(library_path) if library_path else PROMPT_LIBRARY_FILE
        self.library_version: str = ""
        self._prompts: dict[str, PromptTemplate] = {}
        self._load()

    def _load(self) -> None:
        """Read and validate the YAML prompt library file."""
        if not self.library_path.exists():
            raise FileNotFoundError(
                f"Prompt library not found at: {self.library_path}"
            )

        with self.library_path.open("r", encoding="utf-8") as handle:
            raw: Any = yaml.safe_load(handle)

        if not isinstance(raw, dict):
            raise ValueError(
                f"Prompt library at {self.library_path} must be a YAML mapping."
            )

        version = raw.get("version")
        if not version:
            raise ValueError("Prompt library is missing top-level 'version' field.")
        self.library_version = str(version)

        prompts_section = raw.get("prompts")
        if not isinstance(prompts_section, dict) or not prompts_section:
            raise ValueError(
                "Prompt library must define a non-empty 'prompts' mapping."
            )

        loaded: dict[str, PromptTemplate] = {}
        for mode, entry in prompts_section.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Prompt '{mode}' must be a mapping.")
            missing = [field for field in REQUIRED_PROMPT_FIELDS if not entry.get(field)]
            if missing:
                raise ValueError(
                    f"Prompt '{mode}' is missing required fields: {', '.join(missing)}"
                )
            loaded[str(mode)] = PromptTemplate(
                mode=str(mode),
                name=str(entry["name"]).strip(),
                version=str(entry["version"]).strip(),
                description=str(entry["description"]).strip(),
                system_instruction=str(entry["system_instruction"]).strip(),
                user_template=str(entry["user_template"]).strip(),
                internal=bool(entry.get("internal", False)),
            )

        self._prompts = loaded

    def list_prompts(self, include_internal: bool = False) -> list[PromptTemplate]:
        """Return registered prompt templates, optionally including internal prompts."""
        return [
            prompt
            for prompt in self._prompts.values()
            if include_internal or not prompt.internal
        ]

    def get_prompt(self, mode: str) -> PromptTemplate:
        """Fetch a prompt template by mode identifier."""
        if mode not in self._prompts:
            available = ", ".join(sorted(self._prompts.keys()))
            raise KeyError(
                f"Unknown prompt mode '{mode}'. Available modes: {available}"
            )
        return self._prompts[mode]

    def render_prompt(self, mode: str, **kwargs: Any) -> dict[str, str]:
        """Render the system instruction and user prompt for the given mode."""
        prompt = self.get_prompt(mode)
        try:
            rendered_user = prompt.user_template.format(**kwargs)
        except KeyError as exc:
            missing_var = exc.args[0]
            raise ValueError(
                f"Missing template variable '{missing_var}' for prompt mode '{mode}'."
            ) from exc

        return {
            "mode": prompt.mode,
            "name": prompt.name,
            "version": prompt.version,
            "system_instruction": prompt.system_instruction,
            "user_prompt": rendered_user,
        }


# Module-level singleton for convenient functional access.
_DEFAULT_MANAGER: PromptManager | None = None


def _get_default_manager() -> PromptManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = PromptManager()
    return _DEFAULT_MANAGER


def list_prompts(include_internal: bool = False) -> list[PromptTemplate]:
    """List available prompts from the default prompt library."""
    return _get_default_manager().list_prompts(include_internal=include_internal)


def get_prompt(mode: str) -> PromptTemplate:
    """Retrieve a single prompt template from the default prompt library."""
    return _get_default_manager().get_prompt(mode)


def render_prompt(mode: str, **kwargs: Any) -> dict[str, str]:
    """Render a prompt template from the default prompt library."""
    return _get_default_manager().render_prompt(mode, **kwargs)
