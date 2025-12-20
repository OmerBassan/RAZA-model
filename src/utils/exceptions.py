"""
Custom exceptions for the RAZA project.
Provides clear exception hierarchy for better error handling and debugging.
"""


class RAZAError(Exception):
    """Base exception for all RAZA-related errors."""
    pass


class DataFetchError(RAZAError):
    """Raised when data fetching from external APIs fails."""
    pass


class NoDataAvailableError(RAZAError):
    """Raised when no data exists (not necessarily an error condition)."""
    pass


class ConfigurationError(RAZAError):
    """Raised when configuration is invalid or missing."""
    pass


class DataValidationError(RAZAError):
    """Raised when data validation fails."""
    pass


class ModelError(RAZAError):
    """Raised when model operations fail."""
    pass

