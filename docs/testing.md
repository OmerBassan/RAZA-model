# Testing Guide

This document describes the testing infrastructure for the RAZA project.

## Test Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures and pytest configuration
├── unit/                    # Unit tests for individual modules
│   ├── __init__.py
│   ├── test_country_feature_collector.py
│   └── test_trade_fetch.py
└── integration/             # Integration tests
    └── __init__.py
```

## Running Tests

### Install Test Dependencies

```bash
pip install pytest pytest-cov pytest-mock
```

### Run All Tests

```bash
pytest
```

### Run with Coverage

```bash
pytest --cov=src --cov-report=html
```

### Run Specific Test File

```bash
pytest tests/unit/test_country_feature_collector.py
```

### Run Specific Test

```bash
pytest tests/unit/test_country_feature_collector.py::TestCountryFeatureCollector::test_init_with_valid_country
```

## Writing Tests

### Unit Tests

Unit tests should:
- Test individual functions/methods in isolation
- Use mocks for external dependencies (APIs, file I/O)
- Be fast and deterministic
- Have clear, descriptive names

### Integration Tests

Integration tests should:
- Test multiple components working together
- Use real data files (in `tests/fixtures/`)
- Verify end-to-end workflows
- May be slower than unit tests

## Fixtures

Common fixtures are defined in `tests/conftest.py`:
- `temp_data_dir`: Temporary directory for test data
- `sample_countries_df`: Sample countries DataFrame
- `sample_trade_edges_df`: Sample trade edges DataFrame
- `sample_weekly_returns_df`: Sample weekly returns DataFrame

## Best Practices

1. **Isolation**: Each test should be independent
2. **Naming**: Use descriptive test names that explain what is being tested
3. **Arrange-Act-Assert**: Structure tests clearly
4. **Mock External Dependencies**: Don't make real API calls in unit tests
5. **Test Edge Cases**: Include tests for error conditions and boundary cases

## Coverage Goals

- Aim for 80%+ coverage on core modules
- Focus on business logic, not trivial getters/setters
- Test error handling paths

