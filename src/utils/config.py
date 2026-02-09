"""
Configuration loading utilities.

Loads YAML configuration files and merges with CLI overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        import yaml
        with open(path) as f:
            config = yaml.safe_load(f)
    except ImportError:
        # Fallback: parse simple key=value YAML without the yaml library
        logger.warning("PyYAML not installed; attempting basic parsing.")
        config = _parse_basic_yaml(path)

    logger.info("Loaded config from %s", config_path)
    return config


def _parse_basic_yaml(path: Path) -> Dict[str, Any]:
    """Minimal YAML-like parser for flat configs (no nested structures)."""
    config: Dict[str, Any] = {}
    current_section = config

    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            if line.endswith(":") and not line.startswith(" "):
                section_name = line[:-1].strip()
                config[section_name] = {}
                current_section = config[section_name]
            elif ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                # Basic type inference
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                elif value.replace(".", "").replace("-", "").isdigit():
                    value = float(value) if "." in value else int(value)
                elif value.lower() == "null" or value == "~":
                    value = None
                current_section[key] = value

    return config
