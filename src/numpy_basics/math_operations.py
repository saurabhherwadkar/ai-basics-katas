# =============================================================================
# Math Operations Module
# =============================================================================
# Single Responsibility: Perform mathematical computations using NumPy.
# Includes LCM, GCD, and other fundamental numeric operations.
# =============================================================================

import numpy as np  # NumPy library for numerical operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class MathOperations:
    """
    Provides mathematical computation utilities powered by NumPy.

    Encapsulates operations like LCM, GCD, and factorial into
    a clean interface with proper validation and error handling.
    """

    def __init__(self):
        """Initialize the math operations utility."""
        # Log initialization of the math operations class
        logger.info("Initializing MathOperations")

    def compute_lcm(self, number_one, number_two):
        """
        Compute the Least Common Multiple of two integers.

        Parameters
        ----------
        number_one : int
            The first integer operand.
        number_two : int
            The second integer operand.

        Returns
        -------
        int
            The least common multiple of the two inputs.

        Raises
        ------
        TypeError
            If either input is not an integer.
        ValueError
            If either input is zero.
        """
        # Validate that both inputs are integers
        if not isinstance(number_one, int) or not isinstance(number_two, int):
            logger.error(
                "LCM requires integers, got: %s, %s",
                type(number_one).__name__,
                type(number_two).__name__
            )
            raise TypeError("Both inputs must be integers")

        # Validate that neither input is zero
        if number_one == 0 or number_two == 0:
            logger.error("LCM undefined for zero values")
            raise ValueError("LCM is undefined for zero values")

        # Compute the LCM using NumPy's built-in function
        lcm_result = int(np.lcm(number_one, number_two))

        # Log the computation result
        logger.debug("LCM(%d, %d) = %d", number_one, number_two, lcm_result)

        # Return the computed LCM value
        return lcm_result

    def compute_gcd(self, number_one, number_two):
        """
        Compute the Greatest Common Divisor of two integers.

        Parameters
        ----------
        number_one : int
            The first integer operand.
        number_two : int
            The second integer operand.

        Returns
        -------
        int
            The greatest common divisor of the two inputs.

        Raises
        ------
        TypeError
            If either input is not an integer.
        """
        # Validate that both inputs are integers
        if not isinstance(number_one, int) or not isinstance(number_two, int):
            logger.error(
                "GCD requires integers, got: %s, %s",
                type(number_one).__name__,
                type(number_two).__name__
            )
            raise TypeError("Both inputs must be integers")

        # Compute the GCD using NumPy's built-in function
        gcd_result = int(np.gcd(number_one, number_two))

        # Log the computation result
        logger.debug("GCD(%d, %d) = %d", number_one, number_two, gcd_result)

        # Return the computed GCD value
        return gcd_result

    def compute_lcm_array(self, numbers):
        """
        Compute the LCM across an array of integers.

        Parameters
        ----------
        numbers : list or numpy.ndarray
            Collection of integers to compute LCM across.

        Returns
        -------
        int
            The LCM of all numbers in the array.

        Raises
        ------
        ValueError
            If the input array is empty or contains zero.
        """
        # Validate that the input is not empty
        if len(numbers) == 0:
            logger.error("Cannot compute LCM of empty array")
            raise ValueError("Input array cannot be empty")

        # Convert input to numpy array for vectorized operations
        numbers_array = np.array(numbers, dtype=int)

        # Check for zero values in the array
        if np.any(numbers_array == 0):
            logger.error("LCM undefined when array contains zero")
            raise ValueError("Array must not contain zero values")

        # Compute the LCM across all elements using reduce
        lcm_result = int(np.lcm.reduce(numbers_array))

        # Log the array LCM computation
        logger.debug("LCM of array (length=%d) = %d", len(numbers), lcm_result)

        # Return the computed LCM value
        return lcm_result
