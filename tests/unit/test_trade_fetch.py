"""
Unit tests for trade_fetch module.
"""
import pytest
import pandas as pd
import requests
from unittest.mock import Mock, patch
from src.country.trade_fetch import (
    _chunked,
    _build_url,
    _fetch_indicator,
    _parse_sdmx_json,
    build_trade_edges_csv,
)


class TestTradeFetch:
    """Test cases for trade_fetch module."""
    
    def test_chunked(self):
        """Test chunking of sequences."""
        seq = ["A", "B", "C", "D", "E"]
        result = _chunked(seq, size=2)
        assert result == [["A", "B"], ["C", "D"], ["E"]]
    
    def test_chunked_empty(self):
        """Test chunking empty sequence."""
        assert _chunked([], size=2) == []
    
    def test_build_url(self):
        """Test URL building for trade API."""
        reporters = ["USA", "CAN"]
        indicator = "MPRT-PRTNR-SHR"
        url = _build_url(reporters, indicator, year="2022")
        assert "reporter/USA;CAN" in url
        assert indicator in url
        assert "year/2022" in url
    
    @patch('src.country.trade_fetch.requests.get')
    def test_fetch_indicator_success(self, mock_get):
        """Test successful indicator fetch."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": "test"}
        mock_get.return_value = mock_response
        
        result = _fetch_indicator(["USA"], "MPRT-PRTNR-SHR")
        assert len(result) == 1
        assert result[0] == {"data": "test"}
    
    @patch('src.country.trade_fetch.requests.get')
    def test_fetch_indicator_404(self, mock_get):
        """Test handling of 404 errors."""
        mock_response = Mock()
        mock_response.status_code = 404
        
        # Create the exception with the response attached
        error = requests.exceptions.HTTPError("404 Error")
        error.response = mock_response
        
        mock_response.raise_for_status.side_effect = error
        mock_get.return_value = mock_response
        
        result = _fetch_indicator(["XXX"], "MPRT-PRTNR-SHR")
        assert len(result) == 0
    
    def test_parse_sdmx_json_valid(self):
        """Test parsing valid SDMX JSON."""
        json_data = {
            "dataSets": [{
                "series": {
                    "0:0:0": {
                        "observations": {
                            "0": [100.0]
                        }
                    }
                }
            }],
            "structure": {
                "dimensions": {
                    "series": [
                        {
                            "id": "REPORTER",
                            "values": [{"id": "USA"}]
                        },
                        {
                            "id": "PARTNER",
                            "values": [{"id": "CAN"}]
                        },
                        {
                            "id": "INDICATOR",
                            "values": [{"id": "MPRT-PRTNR-SHR"}]
                        }
                    ],
                    "observation": [
                        {
                            "id": "TIME_PERIOD",
                            "values": [{"id": "2022"}]
                        }
                    ]
                }
            }
        }
        result = _parse_sdmx_json(json_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
    
    def test_parse_sdmx_json_invalid(self):
        """Test parsing invalid SDMX JSON."""
        invalid_json = {"invalid": "data"}
        result = _parse_sdmx_json(invalid_json)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
