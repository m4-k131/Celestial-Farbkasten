"""Check configuration files and all referenced inputs before loading image data."""

import json
from pathlib import Path
from typing import Optional

from jsonschema import Draft7Validator, ValidationError

from paths import CONFIG_DIR


class ConfigError(ValueError):
    """An invalid configuration or a missing input file."""


def read_json(path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _validate(config: dict, validator: Draft7Validator, source: str) -> None:
    try:
        validator.validate(config)
    except ValidationError as exc:
        raise ConfigError(f"{source} at {exc.json_path}: {exc.message}") from exc


def _require_file(path: str, source: str) -> None:
    try:
        is_file = Path(path).is_file()
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{source}: cannot check {path}: {exc}") from exc
    if not is_file:
        raise ConfigError(f"{source}: expected an input file at {path}")


def load_extract_config(path: str) -> dict:
    """Resolve parameter files once, so extraction uses exactly the grids checked here."""
    schema = read_json(CONFIG_DIR / "schemas" / "extract_config_schema.json")
    config = read_json(path)
    _validate(config, Draft7Validator(schema), path)
    grid_validator = Draft7Validator(schema["definitions"]["processingGrid"])
    grids = {}
    for fits_path, options in config["fits_files"].items():
        _require_file(fits_path, path)
        params = options["processing_params"]
        for index, item in enumerate(params):
            if isinstance(item, str):
                if item not in grids:
                    _require_file(item, path)
                    grids[item] = read_json(item)
                    _validate(grids[item], grid_validator, item)
                params[index] = grids[item]
    return config


def validate_combine_config(config: dict, source: Optional[str] = None) -> dict:
    """Return the validated file references, keeping each layer's own options separate."""
    validator = Draft7Validator(read_json(CONFIG_DIR / "schemas" / "extract_combine_schema.json"))
    references = {}
    active = {Path(source).resolve()} if source else set()

    def check_layers(group, filename):
        for layer in group["images"]:
            if "images" in layer:
                check_layers(layer, filename)
                continue
            path = layer["path"]
            _require_file(path, filename)
            if not path.endswith(".json") or path in references:
                continue
            resolved = Path(path).resolve()
            if resolved in active:
                raise ConfigError(f"{filename}: circular reference to {path}")
            active.add(resolved)
            child = read_json(path)
            _validate(child, validator, path)
            check_layers(child, path)
            active.remove(resolved)
            references[path] = child

    # In-memory callers can also supply Python values such as BGR tuples.
    if source is not None:
        _validate(config, validator, source)
    check_layers(config, source or "combine config")
    return references
