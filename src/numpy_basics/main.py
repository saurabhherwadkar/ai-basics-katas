# =============================================================================
# NumPy Basics - Main Entry Point
# =============================================================================
# Orchestrates the NumPy basics workflow: generate random numbers
# and perform mathematical computations like LCM.
# =============================================================================

from src.logger_setup import setup_logger  # Logging utility
from src.numpy_basics.random_generator import RandomGenerator  # Random numbers
from src.numpy_basics.math_operations import MathOperations  # Math utilities

# Initialize module-level logger instance
logger = setup_logger(__name__)


def run_numpy_basics():
    """
    Execute the complete NumPy basics demonstration workflow.

    Demonstrates random number generation and LCM computation,
    mirroring the original script's functionality.

    Returns
    -------
    tuple
        Tuple containing (random_integer, lcm_result).
    """
    # Log the start of the numpy basics workflow
    logger.info("Starting NumPy basics workflow")

    # Step 1: Initialize the random number generator
    random_gen = RandomGenerator()

    # Step 2: Generate a single random integer
    random_integer = random_gen.generate_random_integer()

    # Step 3: Display the random integer result
    print(f"Random integer: {random_integer}")

    # Step 4: Initialize the math operations utility
    math_ops = MathOperations()

    # Step 5: Define the two numbers for LCM computation
    first_number = 4
    second_number = 6

    # Step 6: Compute the LCM of the two numbers
    lcm_result = math_ops.compute_lcm(first_number, second_number)

    # Step 7: Display the LCM result
    print(f"LCM({first_number}, {second_number}) = {lcm_result}")

    # Log successful completion
    logger.info("NumPy basics workflow completed successfully")

    # Return results for potential downstream use
    return random_integer, lcm_result


# Execute when script is run directly
if __name__ == "__main__":
    run_numpy_basics()
