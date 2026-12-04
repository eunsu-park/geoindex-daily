"""Read-only PostgreSQL access to the data server's source databases (`swpy_data`, `swpy_header`).

Credentials come from the SWPY_DB_* env vars in ~/.research_env (the read-only role). Nothing here writes.
Time columns there are timestamptz; queries return them as naive UTC (`at time zone 'UTC'`).
"""
import os

import psycopg2


def _env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise KeyError(f"{name} is not set (source ~/.research_env)")
    return v


def connect(dbname: str = "swpy_data", timeout: int = 10):
    """Connection to one of the source databases with the read-only role."""
    return psycopg2.connect(
        host=_env("SWPY_DB_HOST"),
        port=int(_env("SWPY_DB_PORT")),
        user=_env("SWPY_DB_USER"),
        password=_env("SWPY_DB_PASSWORD"),
        dbname=dbname,
        connect_timeout=timeout,
    )
