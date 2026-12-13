from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

POSTGRES_USER = (os.getenv("POSTGRES_USER") or "retail_user").strip()
POSTGRES_PASSWORD = (os.getenv("POSTGRES_PASSWORD") or "retail_pass").strip()
POSTGRES_DB = (os.getenv("POSTGRES_DB") or "retail_dw").strip()
POSTGRES_HOST = (os.getenv("POSTGRES_HOST") or "127.0.0.1").strip()
POSTGRES_PORT = (os.getenv("POSTGRES_PORT") or "5432").strip()


def get_psycopg_conninfo() -> str:
    return (
        f"host={POSTGRES_HOST} port={POSTGRES_PORT} "
        f"dbname={POSTGRES_DB} user={POSTGRES_USER} password={POSTGRES_PASSWORD}"
    )