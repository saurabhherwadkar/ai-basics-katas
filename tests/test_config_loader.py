# =============================================================================
# Unit Tests for Config Loader Module
# =============================================================================
# Tests configuration file loading, nested key retrieval,
# and error handling for missing or invalid config files.
# =============================================================================

import os  # Operating system path utilities
import pytest  # Pytest testing framework

from src.config_loader import load_settings, get_setting, PROJECT_ROOT  # Module under test


class TestLoadSettings:
    """Tests for the load_settings function."""

    def test_load_settings_returns_dict(self):
        """Verify that load_settings returns a dictionary."""
        # Load settings from the default config path
        settings = load_settings()
        # Assert the result is a dictionary type
        assert isinstance(settings, dict)

    def test_load_settings_contains_logging_section(self):
        """Verify that settings contain the logging configuration section."""
        # Load settings from default path
        settings = load_settings()
        # Assert logging section exists
        assert "logging" in settings

    def test_load_settings_contains_data_section(self):
        """Verify that settings contain the data configuration section."""
        # Load settings from default path
        settings = load_settings()
        # Assert data section exists
        assert "data" in settings

    def test_load_settings_file_not_found(self):
        """Verify FileNotFoundError raised for non-existent config file."""
        # Attempt to load from a non-existent path
        with pytest.raises(FileNotFoundError):
            load_settings("/non/existent/path/settings.yaml")

    def test_load_settings_custom_path(self, tmp_path):
        """Verify settings load correctly from a custom file path."""
        # Create a temporary config file with valid YAML
        config_file = tmp_path / "test_settings.yaml"
        config_file.write_text("test_key: test_value\n", encoding="utf-8")
        # Load settings from the temporary file
        settings = load_settings(str(config_file))
        # Assert the custom key is present
        assert settings["test_key"] == "test_value"


class TestGetSetting:
    """Tests for the get_setting function."""

    def test_get_setting_single_key(self):
        """Verify retrieval of a top-level setting value."""
        # Create a simple test settings dictionary
        settings = {"level_one": "value"}
        # Retrieve the single key
        result = get_setting(settings, "level_one")
        # Assert the correct value is returned
        assert result == "value"

    def test_get_setting_nested_keys(self):
        """Verify retrieval of a deeply nested setting value."""
        # Create a nested settings dictionary
        settings = {"level_one": {"level_two": {"level_three": 42}}}
        # Retrieve the nested value
        result = get_setting(settings, "level_one", "level_two", "level_three")
        # Assert the correct nested value is returned
        assert result == 42

    def test_get_setting_missing_key_returns_default(self):
        """Verify that missing keys return the specified default value."""
        # Create a simple settings dictionary
        settings = {"existing": "value"}
        # Attempt to retrieve a non-existent key
        result = get_setting(settings, "non_existent", default="fallback")
        # Assert the default value is returned
        assert result == "fallback"

    def test_get_setting_missing_key_returns_none_by_default(self):
        """Verify that missing keys return None when no default specified."""
        # Create a simple settings dictionary
        settings = {"existing": "value"}
        # Attempt to retrieve a non-existent key without default
        result = get_setting(settings, "non_existent")
        # Assert None is returned
        assert result is None

    def test_get_setting_partial_path_missing(self):
        """Verify default returned when intermediate key is missing."""
        # Create a nested settings dictionary
        settings = {"level_one": {"level_two": "value"}}
        # Attempt to traverse a path with missing intermediate key
        result = get_setting(settings, "level_one", "missing", "level_three", default="default")
        # Assert the default value is returned
        assert result == "default"

    def test_project_root_is_valid_directory(self):
        """Verify that PROJECT_ROOT points to an existing directory."""
        # Assert PROJECT_ROOT exists on disk
        assert os.path.isdir(PROJECT_ROOT)
