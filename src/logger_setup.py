# =============================================================================
# Logger Setup Module
# =============================================================================
# Configures application-wide logging with configurable log levels.
# Supports both console and rotating file handlers.
# Log level can be controlled via config/settings.yaml.
# =============================================================================

import os  # Operating system path operations
import logging  # Python standard logging framework
from logging.handlers import RotatingFileHandler  # File rotation handler

from src.config_loader import load_settings, get_setting, PROJECT_ROOT  # Config utilities


def setup_logger(name, settings=None):
    """
    Create and configure a logger instance with console and file handlers.

    Parameters
    ----------
    name : str
        The name for the logger instance (typically __name__).
    settings : dict, optional
        Pre-loaded settings dictionary. Loads from file if not provided.

    Returns
    -------
    logging.Logger
        Configured logger instance ready for use.
    """
    # Load settings from YAML if not provided externally
    if settings is None:
        settings = load_settings()

    # Extract logging configuration values from settings
    log_level_str = get_setting(settings, "logging", "level", default="INFO")
    log_format = get_setting(
        settings, "logging", "format",
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    date_format = get_setting(
        settings, "logging", "date_format",
        default="%Y-%m-%d %H:%M:%S"
    )
    log_file = get_setting(
        settings, "logging", "file",
        default="output/application.log"
    )
    max_file_size = get_setting(
        settings, "logging", "max_file_size",
        default=5242880
    )
    backup_count = get_setting(
        settings, "logging", "backup_count",
        default=3
    )

    # Convert string log level to logging module constant
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    # Create the logger instance with the specified name
    logger = logging.getLogger(name)

    # Set the minimum log level for this logger
    logger.setLevel(log_level)

    # Avoid adding duplicate handlers if logger already configured
    if logger.handlers:
        return logger

    # Create formatter with specified format and date pattern
    formatter = logging.Formatter(log_format, datefmt=date_format)

    # --- Console Handler Setup ---
    # Create handler that outputs to standard console
    console_handler = logging.StreamHandler()
    # Set the log level for console output
    console_handler.setLevel(log_level)
    # Apply the formatter to console handler
    console_handler.setFormatter(formatter)
    # Attach console handler to the logger
    logger.addHandler(console_handler)

    # --- File Handler Setup ---
    # Construct absolute path for the log file
    log_file_path = os.path.join(PROJECT_ROOT, log_file)
    # Ensure the log output directory exists
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # Create rotating file handler with size limit and backup count
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=max_file_size,
        backupCount=backup_count,
        encoding="utf-8"
    )
    # Set the log level for file output
    file_handler.setLevel(log_level)
    # Apply the formatter to file handler
    file_handler.setFormatter(formatter)
    # Attach file handler to the logger
    logger.addHandler(file_handler)

    # Log confirmation that logger setup completed
    logger.debug("Logger '%s' initialized with level %s", name, log_level_str)

    # Return the fully configured logger
    return logger
