# =============================================================================
# Visualization Helper Module
# =============================================================================
# Single Responsibility: Generate matplotlib/seaborn plots for data analysis.
# Provides histogram comparison and distribution visualization.
# =============================================================================

import matplotlib.pyplot as plt  # Matplotlib plotting library
import seaborn as sns  # Seaborn statistical visualization

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting  # Config access

# Initialize module-level logger instance
logger = setup_logger(__name__)


class VisualizationHelper:
    """
    Creates statistical visualizations for feature analysis.

    Configures plot styles from settings and provides methods
    for generating histograms and distribution comparisons.
    """

    def __init__(self, settings=None):
        """
        Initialize the visualization helper with style configuration.

        Parameters
        ----------
        settings : dict, optional
            Pre-loaded settings dictionary. Loads from file if not provided.
        """
        # Load settings from configuration file if not provided
        if settings is None:
            settings = load_settings()

        # Store settings reference
        self._settings = settings

        # Retrieve visualization settings from config
        self._figure_width = get_setting(
            settings, "visualization", "figure_width", default=15
        )
        self._figure_height = get_setting(
            settings, "visualization", "figure_height", default=6
        )
        self._color_palette = get_setting(
            settings, "visualization", "color_palette",
            default=["#851836", "#edbd17"]
        )
        self._style = get_setting(
            settings, "visualization", "style", default="darkgrid"
        )
        self._show_plots = get_setting(
            settings, "visualization", "show_plots", default=True
        )

        # Apply seaborn theme configuration
        sns.set_theme()
        # Set the color palette from configuration
        sns.set_palette(sns.color_palette(self._color_palette))
        # Set the plot style from configuration
        sns.set_style(self._style)

        # Log successful initialization
        logger.info("VisualizationHelper initialized with style '%s'", self._style)

    def plot_histogram_comparison(self, data_one, data_two,
                                  title_one="Original", title_two="Transformed"):
        """
        Plot two histograms side by side for comparison.

        Parameters
        ----------
        data_one : pandas.Series or array-like
            Data for the left histogram.
        data_two : pandas.Series or array-like
            Data for the right histogram.
        title_one : str, optional
            Title for the left plot. Default "Original".
        title_two : str, optional
            Title for the right plot. Default "Transformed".

        Returns
        -------
        matplotlib.figure.Figure
            The created figure object.
        """
        # Log the histogram comparison creation
        logger.info("Creating histogram comparison plot")

        # Create figure with two subplot axes
        figure, (axis_left, axis_right) = plt.subplots(
            1, 2, figsize=(self._figure_width, self._figure_height)
        )

        # Plot the first histogram on the left axis
        sns.histplot(data_one, ax=axis_left, kde=True)
        # Set the title for the left subplot
        axis_left.set_title(title_one)

        # Plot the second histogram on the right axis
        sns.histplot(data_two, ax=axis_right, kde=True)
        # Set the title for the right subplot
        axis_right.set_title(title_two)

        # Apply tight layout to prevent overlap
        plt.tight_layout()

        # Display the plot if configured to show
        if self._show_plots:
            plt.show()
            logger.debug("Plot displayed to user")

        # Return the figure object for potential saving
        return figure

    def plot_single_histogram(self, data, title="Distribution"):
        """
        Plot a single histogram with KDE overlay.

        Parameters
        ----------
        data : pandas.Series or array-like
            Data to plot.
        title : str, optional
            Title for the plot. Default "Distribution".

        Returns
        -------
        matplotlib.figure.Figure
            The created figure object.
        """
        # Log the single histogram creation
        logger.info("Creating single histogram plot: %s", title)

        # Create a figure with single axis
        figure, axis = plt.subplots(
            figsize=(self._figure_width // 2, self._figure_height)
        )

        # Plot the histogram with KDE overlay
        sns.histplot(data, ax=axis, kde=True)

        # Set the plot title
        axis.set_title(title)

        # Apply tight layout
        plt.tight_layout()

        # Display if configured
        if self._show_plots:
            plt.show()

        # Return the figure object
        return figure
