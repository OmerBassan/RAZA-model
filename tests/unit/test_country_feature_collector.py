"""
Unit tests for CountryFeatureCollector.
"""
import pytest
import pandas as pd
from unittest.mock import Mock, patch, MagicMock
from src.country.country_feature_collector import CountryFeatureCollector
from src.utils.exceptions import DataFetchError


class TestCountryFeatureCollector:
    """Test cases for CountryFeatureCollector."""
    
    def test_init_with_valid_country(self):
        """Test initialization with valid country name."""
        collector = CountryFeatureCollector(country="United States", iso3="USA", iso2="US")
        assert collector.country == "United States"
        assert collector._iso3 == "USA"
        assert collector._iso2 == "US"
    
    def test_init_strips_whitespace(self):
        """Test that country name is stripped of whitespace."""
        collector = CountryFeatureCollector(country="  Canada  ", iso3="CAN")
        assert collector.country == "Canada"
    
    def test_init_raises_on_empty_country(self):
        """Test that empty country name raises assertion error."""
        with pytest.raises(AssertionError):
            CountryFeatureCollector(country="")
    
    def test_init_raises_on_non_string_country(self):
        """Test that non-string country raises assertion error."""
        with pytest.raises(AssertionError):
            CountryFeatureCollector(country=123)
    
    @patch('src.country.country_feature_collector.requests.get')
    def test_load_restcountries_success(self, mock_get):
        """Test successful loading of RestCountries data."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = [{
            "name": {"common": "United States"},
            "cca2": "US",
            "cca3": "USA",
            "population": 331000000,
            "currencies": {"USD": {"name": "US Dollar"}}
        }]
        mock_get.return_value = mock_response
        
        collector = CountryFeatureCollector(country="United States")
        collector._load_restcountries()
        
        assert collector._restcountries is not None
        assert collector._iso2 == "US"
        assert collector._iso3 == "USA"
        assert collector.currency == "USD"
    
    @patch('src.country.country_feature_collector.requests.get')
    def test_load_restcountries_http_error(self, mock_get):
        """Test handling of HTTP errors from RestCountries API."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response
        
        collector = CountryFeatureCollector(country="Nonexistent")
        collector._load_restcountries()
        
        assert collector._restcountries == {}
    
    def test_add_population_with_data(self):
        """Test adding population when data is available."""
        collector = CountryFeatureCollector(country="Test")
        collector._restcountries = {"population": 1000000}
        collector.add_population()
        assert collector.data["population"] == 1000000
    
    def test_add_population_no_data(self):
        """Test adding population when no data is available."""
        collector = CountryFeatureCollector(country="Test")
        collector._restcountries = {}
        collector.add_population()
        assert collector.data["population"] == 0
    
    def test_add_credit_rating_with_data(self):
        """Test adding credit rating when data is available."""
        credit_df = pd.DataFrame({
            "country": ["United States"],
            "CreditRating_SPGlobalRatings": ["AA+"],
            "CreditRating_Outlook": ["Stable"]
        })
        collector = CountryFeatureCollector(country="United States", credit_df=credit_df)
        collector.add_credit_rating()
        assert collector.data["credit_rating"] > 0
        assert collector.data["credit_outlook"] == 0  # Stable
    
    def test_add_credit_rating_no_data(self):
        """Test adding credit rating when no data is available."""
        credit_df = pd.DataFrame({
            "country": ["Other Country"],
            "CreditRating_SPGlobalRatings": ["AA+"],
            "CreditRating_Outlook": ["Stable"]
        })
        collector = CountryFeatureCollector(country="United States", credit_df=credit_df)
        collector.add_credit_rating()
        assert collector.data["credit_rating"] == 0
        assert collector.data["credit_outlook"] == 0

