# =============================================================================
# Random Generator Module
# =============================================================================
# Single Responsibility: Generate random numbers using NumPy's random module.
# Supports configurable bounds and optional seed for reproducibility.
# =============================================================================

import numpy as np  # NumPy library for numerical operations

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting  # Config access

# Initialize module-level logger instance
logger = setup_logger(__name__)


class RandomGenerator:
    """
    Generates random integers using NumPy's random number generator.

    Supports configurable upper bounds and optional seeding for
    reproducible results in testing and development scenarios.
    """

    def __init__(self, settings=None):
        """
        Initialize the random generator with configuration settings.

        Parameters
        ----------
        settings : dict, optional
            Pre-loaded settings dictionary. Loads from file if not provided.
        """
        # Load settings from configuration file if not provided
        if settings is None:
            settings = load_settings()

        # Retrieve upper bound for random generation from settings
        self._upper_bound = get_setting(
            settings, "numpy", "random_upper_bound", default=100
        )

        # Retrieve optional random seed from settings
        self._random_seed = get_setting(
            settings, "numpy", "random_seed", default=None
        )

        # Set the random seed if configured for reproducibility
        if self._random_seed is not None:
            np.random.seed(self._random_seed)
            logger.info("Random seed set to: %d", self._random_seed)

        # Log successful initialization with configuration
        logger.info(
            "RandomGenerator initialized (upper_bound=%d)",
            self._upper_bound
        )

    def generate_random_integer(self, upper_bound=None):
        """
        Generate a single random integer within the configured range.

        Parameters
        ----------
        upper_bound : int, optional
            Upper bound (exclusive) for random generation.
            Uses configured default if not provided.

        Returns
        -------
        int
            A random integer in range [0, upper_bound).

        Raises
        ------
        ValueError
            If upper_bound is not a positive integer.
        """
        # Use configured default if no upper bound specified
        if upper_bound is None:
            upper_bound = self._upper_bound

        # Validate that upper bound is a positive integer
        if not isinstance(upper_bound, int) or upper_bound <= 0:
            logger.error("Invalid upper bound: %s", upper_bound)
            raise ValueError("Upper bound must be a positive integer")

        # Generate the random integer using NumPy
        random_value = np.random.randint(upper_bound)

        # Log the generated value at debug level
        logger.debug("Generated random integer: %d (bound=%d)", random_value, upper_bound)

        # Return the generated random integer
        return random_value

    def generate_random_array(self, size, upper_bound=None):
        """
        Generate an array of random integers.

        Parameters
        ----------
        size : int
            Number of random integers to generate.
        upper_bound : int, optional
            Upper bound (exclusive) for each random value.

        Returns
        -------
        numpy.ndarray
            Array of random integers with the specified size.

        Raises
        ------
        ValueError
            If size is not a positive integer.
        """
        # Use configured default if no upper bound specified
        if upper_bound is None:
            upper_bound = self._upper_bound

        # Validate that size is a positive integer
        if not isinstance(size, int) or size <= 0:
            logger.error("Invalid array size: %s", size)
            raise ValueError("Size must be a positive integer")

        # Generate the random integer array using NumPy
        random_array = np.random.randint(upper_bound, size=size)

        # Log the array generation details
        logger.debug("Generated random array of size %d", size)

        # Return the generated array
        return random_array
