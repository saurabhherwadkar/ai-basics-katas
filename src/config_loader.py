# =============================================================================
# Configuration Loader Module
# =============================================================================
# Responsible for loading and validating application settings from YAML files.
# Provides a single access point for all configuration values.
# =============================================================================

import os  # Operating system path utilities
import yaml  # YAML file parsing library

# Compute the absolute path to the project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Default path to the settings configuration file
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.yaml")


def load_settings(config_path=None):
    """
    Load application settings from the YAML configuration file.

    Parameters
    ----------
    config_path : str, optional
        Absolute or relative path to the YAML settings file.
        Defaults to config/settings.yaml in the project root.

    Returns
    -------
    dict
        Dictionary containing all configuration key-value pairs.

    Raises
    ------
    FileNotFoundError
        If the specified configuration file does not exist.
    yaml.YAMLError
        If the configuration file contains invalid YAML syntax.
    """
    # Use default config path if none provided
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    # Validate that the configuration file exists on disk
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    # Open and parse the YAML configuration file safely
    with open(config_path, "r", encoding="utf-8") as config_file:
        # Use safe_load to prevent arbitrary code execution from YAML
        settings = yaml.safe_load(config_file)

    # Return the parsed settings dictionary
    return settings


def get_setting(settings, *keys, default=None):
    """
    Retrieve a nested setting value using dot-notation style key traversal.

    Parameters
    ----------
    settings : dict
        The root settings dictionary to search within.
    *keys : str
        Variable number of keys representing the nested path.
    default : any, optional
        Value to return if the key path does not exist.

    Returns
    -------
    any
        The value found at the specified key path, or the default value.
    """
    # Start traversal from the root settings dictionary
    current = settings

    # Iterate through each key in the path
    for key in keys:
        # Check if current level is a dictionary and contains the key
        if isinstance(current, dict) and key in current:
            # Move deeper into the nested structure
            current = current[key]
        else:
            # Key not found, return the default value
            return default

    # Return the value found at the end of the key path
    return current
