"""Shared SQLAlchemy engine factory and the few SQL dialect differences (SQLite locally, Postgres in Docker)."""
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from app.config import settings

IS_SQLITE = settings.database_url.startswith("sqlite")
AUTO_PK = "INTEGER PRIMARY KEY AUTOINCREMENT" if IS_SQLITE else "SERIAL PRIMARY KEY"


def make_engine() -> Engine:
    # pool_pre_ping: the api may start before Postgres is ready, or outlive a database restart
    return create_engine(settings.database_url, pool_pre_ping=True)
