# scripts/main_prepare_all.py
from __future__ import annotations
import os
import sys
import argparse
import runpy
from importlib import import_module
import pandas as pd

def _import(primary: str, fallback: str | None = None):
    try:
        return import_module(primary)
    except Exception as e:
        if fallback:
            return import_module(fallback)
        raise

# Paths / Config
paths = _import("config.paths")
cfg = _import("config.configuration", "config")

def clean_outputs():
    to_delete = [
        getattr(paths, "COUNTRY_EDGES", "data/processed/country_edges.csv"),
        getattr(paths, "INDICES_PROCESSED", "data/processed/indices_embeddings.csv"),
        os.path.join(getattr(paths, "DATA_PROCESSED", "data/processed"), "country_embeddings.csv"),
        getattr(paths, "COUNTRIES_FEATURES", "data/processed/countries_features.csv"),
        getattr(paths, "WEEKLY_RETURNS_RAW", "data/raw/weekly_returns.csv"),
        getattr(paths, "TRADE_RAW", "data/raw/bilateral_trade.csv"),
    ]
    for p in to_delete:
        try:
            if os.path.exists(p):
                os.remove(p)
                print(f"🧹 removed: {p}")
        except Exception as e:
            print(f"⚠️ failed to remove {p}: {e}")

def step_1_country_features():
    mod = _import("src.pipelines.country_feature_pipeline", "country_feature_pipeline")
    if not hasattr(mod, "run_country_feature_pipeline"):
        raise RuntimeError("run_country_feature_pipeline() not found")
    print("\n[1/7] Building countries_features.csv ...")
    mod.run_country_feature_pipeline()
    out = getattr(paths, "COUNTRIES_FEATURES", "data/processed/countries_features.csv")
    assert os.path.exists(out), f"countries_features not created at {out}"
    print(f"✅ countries_features -> {out}")

def step_2_trade_edges():
    tf = _import("src.country.trade_fetch", "trade_fetch")
    out_csv = getattr(paths, "TRADE_RAW", "data/raw/bilateral_trade.csv")
    cpath = getattr(paths, "COUNTRIES_FEATURES", "data/processed/countries_features.csv")
    print("\n[2/7] Fetching bilateral trade to RAW ...")
    cdf = pd.read_csv(cpath)
    iso3 = cdf["iso3"].astype(str).str.upper().dropna().unique().tolist()
    tf.build_trade_edges_csv(reporters_iso3=iso3, out_csv=out_csv, countries_features_csv=cpath)
    assert os.path.exists(out_csv), f"trade raw not created at {out_csv}"
    print(f"✅ bilateral_trade -> {out_csv}")

def step_3_country_graph():
    mod = _import("src.pipelines.country_graph_pipeline", "country_graph_pipeline")
    print("\n[3/7] Building country graph + edges (ISO3) ...")
    mod.run_country_graph_pipeline(force_rebuild_edges=True, persist_edges=True)
    out = getattr(paths, "COUNTRY_EDGES", "data/processed/country_edges.csv")
    assert os.path.exists(out), f"country_edges not created at {out}"
    print(f"✅ country_edges -> {out}")

def step_4_country_gnn():
    # country_gnn.py משמש כסקрипט __main__ ששומר country_embeddings.csv
    print("\n[4/7] Running CountryGNN to produce country_embeddings.csv ...")
    try:
        runpy.run_module("src.models.country_gnn", run_name="__main__")
    except ModuleNotFoundError:
        # fallback למסלול ללא 'src.'
        runpy.run_module("country_gnn", run_name="__main__")
    out = os.path.join(getattr(paths, "DATA_PROCESSED", "data/processed"), "country_embeddings.csv")
    assert os.path.exists(out), f"country_embeddings not created at {out}"
    print(f"✅ country_embeddings -> {out}")

def step_5_weekly_returns():
    io = _import("src.indices.indices_io", "indices_io")
    print("\n[5/7] Preparing weekly_returns.csv via Yahoo Finance ...")
    base_df = io._load_indices_list()
    if base_df is None:
        raise RuntimeError("indices list missing/invalid (INDICES_RAW)")
    tickers = base_df["ticker"].tolist()
    weeks = int(getattr(cfg, "INDEX_HISTORY_WEEKS", 52))

    # Fetch history and initialize file
    hist = io.fetch_returns(tickers, weeks=weeks, mode="history")
    io.initialize_weekly_returns(hist, weeks=weeks, save_path=getattr(paths, "WEEKLY_RETURNS_RAW", None))

    # Fetch latest and update (FIFO)
    latest = io.fetch_returns(tickers, weeks=weeks, mode="latest")
    io.update_weekly_returns(latest, save_path=getattr(paths, "WEEKLY_RETURNS_RAW", None))
    out = getattr(paths, "WEEKLY_RETURNS_RAW", "data/raw/weekly_returns.csv")
    assert os.path.exists(out), f"weekly_returns not created at {out}"
    print(f"✅ weekly_returns -> {out}")

def step_6_index_embeddings():
    mod = _import("src.pipelines.index_embedding_pipeline", "index_embedding_pipeline")
    print("\n[6/7] Building indices_embeddings.csv from weekly_returns.csv ...")
    mod.run_index_embedding_pipeline(getattr(paths, "WEEKLY_RETURNS_RAW", "data/raw/weekly_returns.csv"))
    out = getattr(paths, "INDICES_PROCESSED", "data/processed/indices_embeddings.csv")
    assert os.path.exists(out), f"indices_embeddings not created at {out}"
    print(f"✅ indices_embeddings -> {out}")

def step_7_integration_checks():
    try:
        checks = _import("scripts.integration_checks")
        print("\n[7/7] Running integration checks ...")
        checks.run_all_checks()
    except Exception as e:
        print(f"⚠️ integration checks failed: {e}")
        raise

def main():
    import argparse, runpy

    parser = argparse.ArgumentParser(description="Prepare all tables (full or partial rebuild)")
    parser.add_argument("--clean", action="store_true", help="delete existing outputs before rebuild")
    parser.add_argument("--skip-checks", action="store_true", help="skip integration checks at the end")
    parser.add_argument("--start-step", type=int, default=1, choices=range(1, 8),
                        help="step number to start from (1–7). Default=1")
    args = parser.parse_args()

    steps = [
        ("Building countries_features.csv", step_1_country_features),
        ("Fetching bilateral trade to RAW", step_2_trade_edges),
        ("Building country graph + edges (ISO3)", step_3_country_graph),
        ("Running CountryGNN to produce country_embeddings.csv", step_4_country_gnn),
        ("Building weekly returns table", step_5_weekly_returns),
        ("Running index embeddings pipeline", step_6_index_embeddings),
        ("Integration checks", step_7_integration_checks),
    ]

    if args.clean and args.start_step == 1:
        print("🧹 Cleaning old outputs ...")
        clean_outputs()

    print(f"\n🚀 Starting preparation pipeline from step {args.start_step}/7 ...\n")

    for i, (desc, func) in enumerate(steps, start=1):
        if i < args.start_step:
            print(f"⏭️  Skipping step {i}: {desc}")
            continue
        print(f"[{i}/7] {desc} ...")
        try:
            func()
        except Exception as e:
            print(f"❌ Step {i} failed: {e}")
            raise

    if not args.skip_checks and args.start_step <= 7:
        print("\n✅ Integration checks completed.")

    print("\n🎉 All preparation steps completed successfully.")

if __name__ == "__main__":
    main()
