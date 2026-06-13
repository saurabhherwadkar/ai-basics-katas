# =============================================================================
# Country Data Provider Module
# =============================================================================
# Single Responsibility: Provide raw country-level data as a dictionary.
# This class encapsulates the data source and offers a clean interface
# for retrieving structured country information.
# =============================================================================

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class CountryDataProvider:
    """
    Provides structured country data including population, area, GDP,
    continent, and independence day information.

    This class acts as the single source of truth for country data,
    separating data definition from data processing logic.
    """

    def __init__(self):
        """Initialize the country data provider with the raw dataset."""
        # Log the initialization of the data provider
        logger.info("Initializing CountryDataProvider")
        # Store the raw country data dictionary as a private attribute
        self._country_data = self._build_country_data()
        # Log the total number of countries loaded
        logger.debug("Loaded data for %d countries", len(self._country_data))

    def _build_country_data(self):
        """
        Build and return the complete country data dictionary.

        Returns
        -------
        dict
            Dictionary keyed by ISO country code with nested attribute dicts.
        """
        # Construct the country data dictionary with ISO code keys
        country_data = {
            'CHN': {
                'COUNTRY': 'China',
                'POP': 1_398.72,
                'AREA': 9_596.96,
                'GDP': 12_234.78,
                'CONT': 'Asia'
            },
            'IND': {
                'COUNTRY': 'India',
                'POP': 1_351.16,
                'AREA': 3_287.26,
                'GDP': 2_575.67,
                'CONT': 'Asia',
                'IND_DAY': '1947-08-15'
            },
            'USA': {
                'COUNTRY': 'US',
                'POP': 329.74,
                'AREA': 9_833.52,
                'GDP': 19_485.39,
                'CONT': 'N.America',
                'IND_DAY': '1776-07-04'
            },
            'IDN': {
                'COUNTRY': 'Indonesia',
                'POP': 268.07,
                'AREA': 1_910.93,
                'GDP': 1_015.54,
                'CONT': 'Asia',
                'IND_DAY': '1945-08-17'
            },
            'BRA': {
                'COUNTRY': 'Brazil',
                'POP': 210.32,
                'AREA': 8_515.77,
                'GDP': 2_055.51,
                'CONT': 'S.America',
                'IND_DAY': '1822-09-07'
            },
            'PAK': {
                'COUNTRY': 'Pakistan',
                'POP': 205.71,
                'AREA': 881.91,
                'GDP': 302.14,
                'CONT': 'Asia',
                'IND_DAY': '1947-08-14'
            },
            'NGA': {
                'COUNTRY': 'Nigeria',
                'POP': 200.96,
                'AREA': 923.77,
                'GDP': 375.77,
                'CONT': 'Africa',
                'IND_DAY': '1960-10-01'
            },
            'BGD': {
                'COUNTRY': 'Bangladesh',
                'POP': 167.09,
                'AREA': 147.57,
                'GDP': 245.63,
                'CONT': 'Asia',
                'IND_DAY': '1971-03-26'
            },
            'RUS': {
                'COUNTRY': 'Russia',
                'POP': 146.79,
                'AREA': 17_098.25,
                'GDP': 1_530.75,
                'IND_DAY': '1992-06-12'
            },
            'MEX': {
                'COUNTRY': 'Mexico',
                'POP': 126.58,
                'AREA': 1_964.38,
                'GDP': 1_158.23,
                'CONT': 'N.America',
                'IND_DAY': '1810-09-16'
            },
            'JPN': {
                'COUNTRY': 'Japan',
                'POP': 126.22,
                'AREA': 377.97,
                'GDP': 4_872.42,
                'CONT': 'Asia'
            },
            'DEU': {
                'COUNTRY': 'Germany',
                'POP': 83.02,
                'AREA': 357.11,
                'GDP': 3_693.20,
                'CONT': 'Europe'
            },
            'FRA': {
                'COUNTRY': 'France',
                'POP': 67.02,
                'AREA': 640.68,
                'GDP': 2_582.49,
                'CONT': 'Europe',
                'IND_DAY': '1789-07-14'
            },
            'GBR': {
                'COUNTRY': 'UK',
                'POP': 66.44,
                'AREA': 242.50,
                'GDP': 2_631.23,
                'CONT': 'Europe'
            },
            'ITA': {
                'COUNTRY': 'Italy',
                'POP': 60.36,
                'AREA': 301.34,
                'GDP': 1_943.84,
                'CONT': 'Europe'
            },
            'ARG': {
                'COUNTRY': 'Argentina',
                'POP': 44.94,
                'AREA': 2_780.40,
                'GDP': 637.49,
                'CONT': 'S.America',
                'IND_DAY': '1816-07-09'
            },
            'DZA': {
                'COUNTRY': 'Algeria',
                'POP': 43.38,
                'AREA': 2_381.74,
                'GDP': 167.56,
                'CONT': 'Africa',
                'IND_DAY': '1962-07-05'
            },
            'CAN': {
                'COUNTRY': 'Canada',
                'POP': 37.59,
                'AREA': 9_984.67,
                'GDP': 1_647.12,
                'CONT': 'N.America',
                'IND_DAY': '1867-07-01'
            },
            'AUS': {
                'COUNTRY': 'Australia',
                'POP': 25.47,
                'AREA': 7_692.02,
                'GDP': 1_408.68,
                'CONT': 'Oceania'
            },
            'KAZ': {
                'COUNTRY': 'Kazakhstan',
                'POP': 18.53,
                'AREA': 2_724.90,
                'GDP': 159.41,
                'CONT': 'Asia',
                'IND_DAY': '1991-12-16'
            }
        }
        # Log successful data construction
        logger.debug("Country data dictionary built successfully")
        # Return the complete data dictionary
        return country_data

    def get_data(self):
        """
        Retrieve the complete country data dictionary.

        Returns
        -------
        dict
            Full country data dictionary with ISO code keys.
        """
        # Log data retrieval request
        logger.debug("Retrieving complete country dataset")
        # Return the stored country data
        return self._country_data

    def get_country_codes(self):
        """
        Retrieve a list of all ISO country codes in the dataset.

        Returns
        -------
        list
            List of string ISO 3-letter country codes.
        """
        # Extract and return all dictionary keys as a list
        return list(self._country_data.keys())

    def get_country_by_code(self, country_code):
        """
        Retrieve data for a single country by its ISO code.

        Parameters
        ----------
        country_code : str
            The ISO 3-letter country code to look up.

        Returns
        -------
        dict or None
            Country data dictionary, or None if code not found.
        """
        # Validate that the country code is a non-empty string
        if not isinstance(country_code, str) or not country_code.strip():
            logger.warning("Invalid country code provided: %s", country_code)
            return None
        # Convert to uppercase for consistent lookup
        normalized_code = country_code.upper().strip()
        # Attempt to retrieve the country data
        result = self._country_data.get(normalized_code)
        # Log warning if country code not found
        if result is None:
            logger.warning("Country code not found: %s", normalized_code)
        # Return the country data or None
        return result

    def get_column_names(self):
        """
        Retrieve the column names used across country data entries.

        Returns
        -------
        tuple
            Tuple of string column names.
        """
        # Define the standard column names for the dataset
        return ('COUNTRY', 'POP', 'AREA', 'GDP', 'CONT', 'IND_DAY')
