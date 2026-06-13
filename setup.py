# =============================================================================
# Package Setup Configuration
# =============================================================================
# Defines the package metadata and dependencies for installation.
# Run: pip install -e . (for development) or pip install . (for production)
# =============================================================================

from setuptools import setup, find_packages  # Package setup utilities

# Read the README for long description
with open("README.md", "r", encoding="utf-8") as readme_file:
    long_description = readme_file.read()

setup(
    # Package name identifier
    name="ai-basics-katas",
    # Semantic version number
    version="1.0.0",
    # Package author information
    author="Developer",
    # Short package description
    description="AI and Data Science basics katas covering pandas, numpy, and sklearn",
    # Full description from README
    long_description=long_description,
    # README content type
    long_description_content_type="text/markdown",
    # Minimum Python version required
    python_requires=">=3.11",
    # Automatically discover all packages in the project
    packages=find_packages(),
    # Runtime dependencies
    install_requires=[
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "openpyxl>=3.1.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "scikit-learn>=1.4.0",
        "pyyaml>=6.0.0",
    ],
    # Development/testing dependencies
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "pytest-cov>=4.1.0",
            "flake8>=7.0.0",
        ]
    },
)
