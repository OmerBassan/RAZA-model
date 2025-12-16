import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from src.country.country_feature_collector import CountryFeatureCollector
from src.config.settings import settings

logger = logging.getLogger(__name__)

def add_pca_embeddings(df: pd.DataFrame, n_components: int = 12) -> pd.DataFrame:
    """
    Adds num_pca_* columns to DataFrame based on PCA of numeric features.
    Original features are kept.
    """
    # Identify numeric columns automatically, excluding IDs or metadata
    exclude_cols = {"country", "iso2", "iso3", "continent", "currency", "organizations"}
    numeric_df = df.select_dtypes(include=[np.number])
    feature_cols = [c for c in numeric_df.columns if c not in exclude_cols]
    
    if not feature_cols:
        logger.warning("No numeric columns found for PCA.")
        return df

    X = df[feature_cols].fillna(0.0).values

    # Standardization + PCA
    Xs = StandardScaler().fit_transform(X)
    n_eff = min(n_components, Xs.shape[1])
    Z = PCA(n_components=n_eff, random_state=42).fit_transform(Xs)

    # Add PCA components as new columns
    for i in range(n_eff):
        df[f"num_pca_{i+1}"] = Z[:, i]

    # Compute gdp_estimate
    df["gdp_estimate"] = (
        df.get("population", pd.Series(0, index=df.index)).fillna(0).astype(float)
        * df.get("gdp_per_capita", pd.Series(0, index=df.index)).fillna(0).astype(float)
    )

    # Compute importance_score
    df["importance_score"] = (
        np.log(1 + df.get("population", pd.Series(1, index=df.index)).fillna(1).clip(lower=1))
        + np.log(1 + df.get("gdp_estimate", pd.Series(1, index=df.index)).fillna(1).clip(lower=1))
    )

    return df


def run_country_feature_pipeline():
    """
    Pipeline to collect and enrich country features.
    Reads raw files, uses CountryFeatureCollector, adds PCA, and saves to processed data.
    """
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Country Feature Pipeline...")

    # --- Load Files ---
    try:
        countries_df = pd.read_csv(settings.COUNTRIES_RAW)
        ef_df = pd.read_csv(settings.ECONOMIC_FREEDOM_RAW)
        hf_df = pd.read_csv(settings.HUMAN_FREEDOM_RAW)
        credit_df = pd.read_csv(settings.CREDIT_RATINGS_RAW)
    except FileNotFoundError as e:
        logger.error(f"Failed to load raw data: {e}")
        raise

    # --- Normalize Country IDs ---
    rename_map = {"Name": "country", "ISO2": "iso2", "ISO3": "iso3"}
    countries_df = countries_df.rename(
        columns={k: v for k, v in rename_map.items() if k in countries_df.columns}
    )

    countries_df["country"] = countries_df["country"].astype(str).str.strip()
    if "iso2" in countries_df.columns:
        countries_df["iso2"] = countries_df["iso2"].astype(str).str.upper().str.strip()
    if "iso3" in countries_df.columns:
        countries_df["iso3"] = countries_df["iso3"].astype(str).str.upper().str.strip()

    required_cols = {"country", "iso2", "iso3"}
    missing = required_cols - set(countries_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in Countries.csv: {missing}")

    # --- Collection & Enrichment ---
    enriched = []
    for _, row in countries_df.iterrows():
        country = row.get("country")
        iso3 = row.get("iso3")
        iso2 = row.get("iso2")
        logger.info(f"Collecting: {country}")
        try:
            collector = CountryFeatureCollector(
                country=country,
                iso3=iso3,
                iso2=iso2,
                ef_df=ef_df,
                continent=row.get("continent"),
                has_sea_access=row.get("has_sea_access"),
                currency=row.get("currency"),
                credit_df=credit_df,
                hf_df=hf_df,
            )
            enriched.append(collector.collect_all())
        except Exception as e:
            logger.error(f"Failed for {country}: {e}")

    # --- Build DataFrame ---
    enriched_df = pd.DataFrame(enriched)

    # --- Add PCA ---
    enriched_df = add_pca_embeddings(enriched_df)

    # --- Check & Reorder ---
    if not {"country", "iso2", "iso3"}.issubset(enriched_df.columns):
        raise ValueError("enriched_df missing ID columns (country/iso2/iso3)")

    cols_first = ["country", "iso2", "iso3"]
    other_cols = [c for c in enriched_df.columns if c not in cols_first]
    enriched_df = enriched_df[cols_first + other_cols]

    # --- Save ---
    output_path = settings.COUNTRIES_FEATURES
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(output_path, index=False)

    logger.info(f"Saved enriched data to: {output_path}")
    logger.info(f"Columns: {list(enriched_df.columns)[:10]} ... (+{len(enriched_df.columns)} total)")
    return enriched_df


# -----------------------------
# MAIN TEST
# -----------------------------
if __name__ == "__main__":
    run_country_feature_pipeline()
