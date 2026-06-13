# =============================================================================
# Unit Tests for NumPy Basics Module
# =============================================================================
# Tests RandomGenerator and MathOperations for correct random number
# generation, LCM/GCD computation, and input validation.
# =============================================================================

import pytest  # Pytest testing framework
import numpy as np  # NumPy for array assertions

from src.numpy_basics.random_generator import RandomGenerator  # Random generator
from src.numpy_basics.math_operations import MathOperations  # Math operations


class TestRandomGenerator:
    """Tests for the RandomGenerator class."""

    def test_generate_random_integer_within_bounds(self):
        """Verify generated integer is within configured bounds."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate a random integer
        result = generator.generate_random_integer(upper_bound=100)
        # Assert result is within range [0, 100)
        assert 0 <= result < 100

    def test_generate_random_integer_returns_int(self):
        """Verify generate_random_integer returns an integer type."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate a random integer
        result = generator.generate_random_integer(upper_bound=50)
        # Assert result is an integer (numpy or python)
        assert isinstance(result, (int, np.integer))

    def test_generate_random_integer_custom_bound(self):
        """Verify custom upper bound is respected."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate with small bound and check range
        result = generator.generate_random_integer(upper_bound=5)
        # Assert result is within range [0, 5)
        assert 0 <= result < 5

    def test_generate_random_integer_invalid_bound_raises_error(self):
        """Verify ValueError raised for invalid upper bound."""
        # Create generator instance
        generator = RandomGenerator()
        # Assert ValueError for negative bound
        with pytest.raises(ValueError):
            generator.generate_random_integer(upper_bound=-1)

    def test_generate_random_integer_zero_bound_raises_error(self):
        """Verify ValueError raised for zero upper bound."""
        # Create generator instance
        generator = RandomGenerator()
        # Assert ValueError for zero bound
        with pytest.raises(ValueError):
            generator.generate_random_integer(upper_bound=0)

    def test_generate_random_integer_non_int_bound_raises_error(self):
        """Verify ValueError raised for non-integer upper bound."""
        # Create generator instance
        generator = RandomGenerator()
        # Assert ValueError for float bound
        with pytest.raises(ValueError):
            generator.generate_random_integer(upper_bound=3.5)

    def test_generate_random_array_correct_size(self):
        """Verify generated array has correct length."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate array of size 10
        result = generator.generate_random_array(size=10, upper_bound=100)
        # Assert array length is 10
        assert len(result) == 10

    def test_generate_random_array_values_within_bounds(self):
        """Verify all array values are within bounds."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate array of size 50
        result = generator.generate_random_array(size=50, upper_bound=20)
        # Assert all values are within range
        assert all(0 <= val < 20 for val in result)

    def test_generate_random_array_returns_ndarray(self):
        """Verify generate_random_array returns numpy ndarray."""
        # Create generator instance
        generator = RandomGenerator()
        # Generate an array
        result = generator.generate_random_array(size=5, upper_bound=10)
        # Assert result is a numpy array
        assert isinstance(result, np.ndarray)

    def test_generate_random_array_invalid_size_raises_error(self):
        """Verify ValueError raised for invalid array size."""
        # Create generator instance
        generator = RandomGenerator()
        # Assert ValueError for negative size
        with pytest.raises(ValueError):
            generator.generate_random_array(size=-1, upper_bound=10)


class TestMathOperations:
    """Tests for the MathOperations class."""

    def test_compute_lcm_basic(self):
        """Verify LCM computation for basic integer pair."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute LCM(4, 6)
        result = math_ops.compute_lcm(4, 6)
        # Assert correct LCM value
        assert result == 12

    def test_compute_lcm_same_numbers(self):
        """Verify LCM of identical numbers equals the number itself."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute LCM(7, 7)
        result = math_ops.compute_lcm(7, 7)
        # Assert LCM equals the number
        assert result == 7

    def test_compute_lcm_coprime_numbers(self):
        """Verify LCM of coprime numbers equals their product."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute LCM(3, 5) - coprime numbers
        result = math_ops.compute_lcm(3, 5)
        # Assert LCM equals product
        assert result == 15

    def test_compute_lcm_non_integer_raises_type_error(self):
        """Verify TypeError raised for non-integer inputs."""
        # Create math operations instance
        math_ops = MathOperations()
        # Assert TypeError for float input
        with pytest.raises(TypeError):
            math_ops.compute_lcm(4.5, 6)

    def test_compute_lcm_zero_raises_value_error(self):
        """Verify ValueError raised when either input is zero."""
        # Create math operations instance
        math_ops = MathOperations()
        # Assert ValueError for zero input
        with pytest.raises(ValueError):
            math_ops.compute_lcm(0, 6)

    def test_compute_gcd_basic(self):
        """Verify GCD computation for basic integer pair."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute GCD(12, 8)
        result = math_ops.compute_gcd(12, 8)
        # Assert correct GCD value
        assert result == 4

    def test_compute_gcd_coprime_returns_one(self):
        """Verify GCD of coprime numbers equals 1."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute GCD(7, 11) - coprime
        result = math_ops.compute_gcd(7, 11)
        # Assert GCD is 1
        assert result == 1

    def test_compute_gcd_non_integer_raises_type_error(self):
        """Verify TypeError raised for non-integer inputs."""
        # Create math operations instance
        math_ops = MathOperations()
        # Assert TypeError for string input
        with pytest.raises(TypeError):
            math_ops.compute_gcd("4", 6)

    def test_compute_lcm_array_basic(self):
        """Verify LCM computation across an array of integers."""
        # Create math operations instance
        math_ops = MathOperations()
        # Compute LCM of [2, 3, 4]
        result = math_ops.compute_lcm_array([2, 3, 4])
        # Assert correct LCM value (12)
        assert result == 12

    def test_compute_lcm_array_empty_raises_value_error(self):
        """Verify ValueError raised for empty array."""
        # Create math operations instance
        math_ops = MathOperations()
        # Assert ValueError for empty list
        with pytest.raises(ValueError):
            math_ops.compute_lcm_array([])

    def test_compute_lcm_array_with_zero_raises_value_error(self):
        """Verify ValueError raised when array contains zero."""
        # Create math operations instance
        math_ops = MathOperations()
        # Assert ValueError for array with zero
        with pytest.raises(ValueError):
            math_ops.compute_lcm_array([2, 0, 4])
