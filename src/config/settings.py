from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # --- Project Paths ---
    # Assuming this file is in src/config/settings.py, so root is ../../
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
    
    DATA_DIR: Path = PROJECT_ROOT / "data"
    DATA_RAW: Path = DATA_DIR / "raw"
    DATA_PROCESSED: Path = DATA_DIR / "processed"
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
    
    # Raw Files
    COUNTRIES_RAW: Path = DATA_RAW / "Countries.csv"
    ECONOMIC_FREEDOM_RAW: Path = DATA_RAW / "economic_freedom.csv"
    HUMAN_FREEDOM_RAW: Path = DATA_RAW / "human_freedom.csv"
    CREDIT_RATINGS_RAW: Path = DATA_RAW / "credit_ratings.csv"
    INDICES_RAW: Path = DATA_RAW / "indices_list.csv"
    WEEKLY_RETURNS_RAW: Path = DATA_RAW / "weekly_returns.csv"
    TRADE_RAW: Path = DATA_RAW / "bilateral_trade.csv"
    
    # Processed Files
    COUNTRIES_FEATURES: Path = DATA_PROCESSED / "countries_features.csv"
    COUNTRY_EDGES: Path = DATA_PROCESSED / "country_edges.csv"
    INDICES_PROCESSED: Path = DATA_PROCESSED / "indices_embeddings.csv"
    COUNTRY_PROCESSED: Path = DATA_PROCESSED / "country_embeddings"
    
    # Checkpoints
    CHECKPOINT_FILE: Path = CHECKPOINTS_DIR / "country_gnn.pt"

    # --- Data / Training Parameters ---
    INDEX_HISTORY_WEEKS: int = 52
    INDEX_TARGET_HORIZON: int = 1
    DECAY_ENABLED: bool = True
    DECAY_N: int = 8
    DECAY_ALPHA: float = 0.7
    NORMALIZE_RETURNS: bool = True
    FILLNA_METHOD: str = "forward"  # forward | backward | zero

    PCA_USE_FOR_STATES: bool = True
    PCA_USE_FOR_INDICES: bool = True
    PCA_N_COMPONENTS_STATES: int = 16
    PCA_N_COMPONENTS_INDICES: int = 32
    PCA_INCREMENTAL: bool = True
    PCA_BATCH_SIZE: int = 256

    TRAIN_SEED: int = 42
    TRAIN_DEVICE: str = "cpu"
    TRAIN_BATCH_SIZE: int = 32
    TRAIN_NUM_WORKERS: int = 0
    TRAIN_EPOCHS: int = 50
    TRAIN_LR: float = 1e-3
    TRAIN_WEIGHT_DECAY: float = 0.01
    TRAIN_SCHEDULER: str = "cosine"  # cosine | reduce_on_plateau | none
    EARLY_STOPPING_PATIENCE: int = 7
    HUBER_DELTA: float = 1.0
    EMA_ENABLED: bool = False
    EMA_DECAY: float = 0.999

    EVAL_WALKFORWARD_ENABLED: bool = True
    EVAL_TRAIN_WINDOW_WEEKS: int = 156
    EVAL_TEST_STRIDE_WEEKS: int = 1
    EVAL_METRICS: List[str] = ["rmse", "mae", "ic", "r2"]
    EVAL_TOPK: int = 10

    class Config:
        env_file = ".env"

settings = Settings()
