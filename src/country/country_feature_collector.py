import pandas as pd
import requests
import logging
from collections import defaultdict
from typing import Optional
from src.config.settings import settings
from src.utils.exceptions import DataFetchError, NoDataAvailableError, DataValidationError

logger = logging.getLogger(__name__)

class CountryFeatureCollector:
    def __init__(self, country, ef_df=None, continent=None,
                 has_sea_access=None, currency=None,
                 credit_df=None, hf_df=None,
                 iso3=None, iso2=None):

        assert isinstance(country, str) and country.strip(), "Country must be a non-empty string"
        self.country = country.strip()
        self.currency = currency
        self._restcountries = None
        self._iso2 = (iso2 or "").upper() if iso2 else None
        self._iso3 = (iso3 or "").upper() if iso3 else None

        self.data = {
            "country": self.country,
            "iso2": self._iso2,
            "iso3": self._iso3,
            "continent": continent,
            "has_sea_access": int(has_sea_access) if has_sea_access is not None else None,
            "currency": self.currency,
            "organizations": []  # Kept external to GEO_GROUPS
        }

        self.ef_df = ef_df
        self.credit_df = credit_df
        self.hf_df = hf_df

    # ====================================================
    # MAIN COLLECTION LOGIC
    # ====================================================

    def collect_all(self):
        """
        Collect all features for the country.
        
        Returns:
            Dictionary containing country features and metadata.
        """
        self._load_restcountries()
        self.add_population()
        self.add_gdp_per_capita()
        self.add_inflation()
        self.add_credit_rating()
        self.add_economic_freedom()
        self.add_human_freedom()
        self.add_currency_info()

        # Update ISO after loading
        self.data["iso2"] = self._iso2
        self.data["iso3"] = self._iso3
        return self.data

    # ====================================================
    # REST COUNTRIES FETCH
    # ====================================================

    def _load_restcountries(self):
        """Fetch base data to `self._restcountries` from RestCountries API (lazy load)."""
        if self._restcountries is not None:
            return
        try:
            res = requests.get(f"https://restcountries.com/v3.1/name/{self.country}", timeout=20)
            if res.status_code == 200:
                items = res.json()
                if isinstance(items, list) and items:
                    self._restcountries = items[0]

                    # Update ISO codes if missing
                    if not self._iso2:
                        self._iso2 = self._restcountries.get("cca2", None)
                    if not self._iso3:
                        self._iso3 = self._restcountries.get("cca3", None)

                    # Update currency if missing
                    if not self.currency:
                        currencies = self._restcountries.get("currencies", {})
                        if isinstance(currencies, dict) and currencies:
                            self.currency = next(iter(currencies.keys()))
                else:
                    self._restcountries = {}
                    logger.warning(f"RestCountries: no data found for '{self.country}' (check spelling)")
            else:
                self._restcountries = {}
                logger.warning(f"RestCountries: HTTP {res.status_code} for '{self.country}'")
        except Exception as e:
            self._restcountries = {}
            logger.error(f"RestCountries error for '{self.country}': {e}")

    # ====================================================
    # FEATURE EXTRACTION FUNCTIONS
    # ====================================================

    def add_population(self):
        """Add population data from RestCountries API."""
        try:
            self._load_restcountries()
            if isinstance(self._restcountries, dict):
                population = self._restcountries.get("population", 0)
                self.data["population"] = population if population else 0
            else:
                logger.warning(f"No RestCountries data available for {self.country}, setting population to 0")
                self.data["population"] = 0
        except requests.RequestException as e:
            logger.warning(f"Network error fetching population for {self.country}: {e}")
            self.data["population"] = 0
        except Exception as e:
            logger.error(f"Unexpected error fetching population for {self.country}: {e}", exc_info=True)
            self.data["population"] = 0

    def add_gdp_per_capita(self):
        """Add GDP per capita data from World Bank API."""
        if not self._iso3:
            logger.warning(f"No ISO3 code for {self.country}, cannot fetch GDP per capita")
            self.data["gdp_per_capita"] = 0.0
            return
            
        try:
            iso3 = self._iso3.upper()
            url = f"https://api.worldbank.org/v2/country/{iso3}/indicator/NY.GDP.PCAP.CD?format=json"
            res = requests.get(url, timeout=20)  # TODO: Add API_TIMEOUT to settings
            res.raise_for_status()
            data = res.json()
            
            if isinstance(data, list) and len(data) > 1 and data[1]:
                valid = [d for d in data[1] if d.get("value") is not None]
                if valid:
                    latest = sorted(valid, key=lambda x: int(x.get("date", 0)), reverse=True)[0]
                    self.data["gdp_per_capita"] = float(latest.get("value", 0))
                else:
                    logger.info(f"No GDP per capita data available for {self.country} (ISO3: {iso3})")
                    self.data["gdp_per_capita"] = 0.0
            else:
                logger.info(f"Invalid response format for GDP per capita for {self.country}")
                self.data["gdp_per_capita"] = 0.0
        except requests.RequestException as e:
            logger.warning(f"Network error fetching GDP per capita for {self.country}: {e}")
            self.data["gdp_per_capita"] = 0.0
        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"Data parsing error for GDP per capita for {self.country}: {e}")
            self.data["gdp_per_capita"] = 0.0
        except Exception as e:
            logger.error(f"Unexpected error fetching GDP per capita for {self.country}: {e}", exc_info=True)
            self.data["gdp_per_capita"] = 0.0

    def add_inflation(self):
        """Add inflation data from World Bank API."""
        if not self._iso3:
            logger.warning(f"No ISO3 code for {self.country}, cannot fetch inflation")
            self.data["inflation"] = 0.0
            return
            
        try:
            iso3 = self._iso3.lower()
            url = f"https://api.worldbank.org/v2/country/{iso3}/indicator/FP.CPI.TOTL.ZG?format=json"
            res = requests.get(url, timeout=20)  # TODO: Add API_TIMEOUT to settings
            res.raise_for_status()
            data = res.json()
            
            if isinstance(data, list) and len(data) > 1 and data[1]:
                valid = [d for d in data[1] if d.get("value") is not None]
                if valid:
                    latest = sorted(valid, key=lambda x: int(x.get("date", 0)), reverse=True)[0]
                    self.data["inflation"] = float(latest.get("value", 0))
                else:
                    logger.info(f"No inflation data available for {self.country} (ISO3: {iso3})")
                    self.data["inflation"] = 0.0
            else:
                logger.info(f"Invalid response format for inflation for {self.country}")
                self.data["inflation"] = 0.0
        except requests.RequestException as e:
            logger.warning(f"Network error fetching inflation for {self.country}: {e}")
            self.data["inflation"] = 0.0
        except (ValueError, KeyError, TypeError) as e:
            logger.error(f"Data parsing error for inflation for {self.country}: {e}")
            self.data["inflation"] = 0.0
        except Exception as e:
            logger.error(f"Unexpected error fetching inflation for {self.country}: {e}", exc_info=True)
            self.data["inflation"] = 0.0

    def add_credit_rating(self):
        """Add credit rating and outlook from CSV data (mapped to numeric)."""
        rating_order = [
            "SD", "D", "C", "CC", "CCC-", "CCC", "CCC+",
            "B-", "B", "B+", "BB-", "BB", "BB+", "BBB-", "BBB", "BBB+",
            "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"
        ]
        rating_map = defaultdict(lambda: 0, {r: i for i, r in enumerate(rating_order)})
        outlook_map = defaultdict(lambda: 0, {"Negative": -1, "Positive": 1, "Stable": 0})

        try:
            df = self.credit_df if isinstance(self.credit_df, pd.DataFrame) else pd.read_csv(self.credit_df)
            row = df[df["country"].str.lower() == self.country.lower()]
            if not row.empty:
                raw_rating = str(row.iloc[0]["CreditRating_SPGlobalRatings"]).strip()
                raw_outlook = str(row.iloc[0]["CreditRating_Outlook"]).strip()
                self.data["credit_rating"] = rating_map[raw_rating]
                self.data["credit_outlook"] = outlook_map[raw_outlook]
            else:
                self.data["credit_rating"] = 0
                self.data["credit_outlook"] = 0
        except FileNotFoundError as e:
            logger.error(f"Credit ratings file not found: {e}")
            self.data["credit_rating"] = 0
            self.data["credit_outlook"] = 0
        except (KeyError, IndexError) as e:
            logger.error(f"Missing required columns in credit ratings data for {self.country}: {e}")
            self.data["credit_rating"] = 0
            self.data["credit_outlook"] = 0
        except Exception as e:
            logger.error(f"Unexpected error reading credit rating for {self.country}: {e}", exc_info=True)
            self.data["credit_rating"] = 0
            self.data["credit_outlook"] = 0

    def add_human_freedom(self):
        """Add human freedom index from CSV data."""
        if self.hf_df is None:
            logger.warning(f"No human freedom data provided for {self.country}")
            self.data["human_freedom"] = 0.0
            return
            
        try:
            df = self.hf_df if isinstance(self.hf_df, pd.DataFrame) else pd.read_csv(self.hf_df)
            row = df[df["Country"].str.strip().str.lower() == self.country.lower()]
            if not row.empty:
                self.data["human_freedom"] = float(row.iloc[0]["Human Freedom Index"])
            else:
                logger.info(f"No human freedom data found for {self.country}")
                self.data["human_freedom"] = 0.0
        except FileNotFoundError as e:
            logger.error(f"Human freedom file not found: {e}")
            self.data["human_freedom"] = 0.0
        except (KeyError, IndexError, ValueError) as e:
            logger.error(f"Error parsing human freedom data for {self.country}: {e}")
            self.data["human_freedom"] = 0.0
        except Exception as e:
            logger.error(f"Unexpected error reading human freedom for {self.country}: {e}", exc_info=True)
            self.data["human_freedom"] = 0.0

    def add_economic_freedom(self):
        """Add economic freedom index and sub-indices from CSV data."""
        if self.ef_df is None:
            logger.warning(f"No economic freedom data provided for {self.country}")
            self.data["economic_freedom"] = 0.0
            return
            
        try:
            df = self.ef_df if isinstance(self.ef_df, pd.DataFrame) else pd.read_csv(self.ef_df)
            row = df[df["Country"].str.strip().str.lower() == self.country.lower()]
            if not row.empty:
                val = row.iloc[0]["Overall Score"]
                self.data["economic_freedom"] = float(val) if pd.notna(val) else 0.0
                for col in [
                    "Property Rights","Tax Burden","Fiscal Health","Business Freedom",
                    "Monetary Freedom","Trade Freedom","Investment Freedom","Financial Freedom"
                ]:
                    val = row.iloc[0][col]
                    self.data[col.lower().replace(" ", "_")] = float(val) if pd.notna(val) else 0.0
            else:
                logger.info(f"No economic freedom data found for {self.country}")
                self.data["economic_freedom"] = 0.0
        except FileNotFoundError as e:
            logger.error(f"Economic freedom file not found: {e}")
            self.data["economic_freedom"] = 0.0
        except (KeyError, IndexError, ValueError) as e:
            logger.error(f"Error parsing economic freedom data for {self.country}: {e}")
            self.data["economic_freedom"] = 0.0
        except Exception as e:
            logger.error(f"Unexpected error reading economic freedom for {self.country}: {e}", exc_info=True)
            self.data["economic_freedom"] = 0.0

    def add_currency_info(self):
        """Fetch FX rate (to USD) and 30-day change from yfinance."""
        if not self.currency:
            self._load_restcountries()
            if not self.currency:
                self.data["fx_usd"] = 0.0
                self.data["fx_30d_change_pct"] = 0.0
                return
        try:
            import yfinance as yf
            pair = f"{self.currency}USD=X"
            if self.currency.upper() == "USD":
                self.data["fx_usd"] = 1.0
                self.data["fx_30d_change_pct"] = 0.0
                return
            ticker = yf.Ticker(pair)
            hist = ticker.history(period="35d", interval="1d")["Close"]
            if len(hist) >= 30:
                self.data["fx_usd"] = float(hist.iloc[-1])
                self.data["fx_30d_change_pct"] = round(((hist.iloc[-1] - hist.iloc[-30]) / hist.iloc[-30]) * 100, 2)
            else:
                self.data["fx_usd"] = 0.0
                self.data["fx_30d_change_pct"] = 0.0
        except Exception as e:
            logger.warning(f"Failed to fetch currency info for {self.currency}: {e}")
            self.data["fx_usd"] = 0.0
            self.data["fx_30d_change_pct"] = 0.0


# -----------------------------
# TEST MAIN
# -----------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    countries = ["Czechia", "Canada"]
    # Testing with paths from settings
    ef_path = settings.ECONOMIC_FREEDOM_RAW
    credit_path = settings.CREDIT_RATINGS_RAW
    hf_path = settings.HUMAN_FREEDOM_RAW

    for c in countries:
        collector = CountryFeatureCollector(
            country=c,
            ef_df=pd.read_csv(ef_path), # Pass DF directly to test logic
            credit_df=pd.read_csv(credit_path),
            hf_df=pd.read_csv(hf_path)
        )
        features = collector.collect_all()
        print(f"\n=== Features for {c} ===")
        for k, v in features.items():
            print(f"{k}: {v}")
