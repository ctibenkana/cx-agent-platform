"""cx-backend: run the fictional Acme Wallet support API.

cx-backend --dev                      # ./cx-dev.db, dev tokens, port 8100
cx-backend --db sqlite+aiosqlite:///cx.db --callers-file callers.json
"""

import argparse
import asyncio
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import uvicorn
from sqlalchemy import func, select

from cx.backend.app import create_app
from cx.backend.auth import DEV_TOKENS, Callers
from cx.backend.db import Base, Customer, create_schema, make_engine, make_sessionmaker
from cx.backend.seed import seed

log = logging.getLogger("cx.backend")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="cx-backend", description=__doc__.splitlines()[0])
    p.add_argument(
        "--db",
        default="sqlite+aiosqlite:///cx-dev.db",
        help="SQLAlchemy URL (default: a SQLite file in the current directory)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--callers-file", type=Path, help="JSON file of callers and token hashes")
    p.add_argument("--dev", action="store_true", help="accept the well-known dev tokens")
    p.add_argument("--seed", type=int, default=42, help="seed for synthetic data")
    p.add_argument(
        "--as-of",
        type=datetime.fromisoformat,
        help="date the synthetic data is generated relative to (default: now), e.g. "
        "2026-11-01T12:00:00+00:00",
    )
    p.add_argument(
        "--freeze-time",
        action="store_true",
        help="make the API's clock always return --as-of (repeatable evaluations)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    if not args.dev and not args.callers_file:
        sys.exit("cx-backend: give --callers-file, or --dev for the development tokens")
    as_of: datetime = args.as_of or datetime.now(UTC)
    if as_of.tzinfo is None:
        sys.exit("cx-backend: --as-of needs a timezone, e.g. +00:00")

    callers = Callers.from_file(args.callers_file) if args.callers_file else Callers({})
    if args.dev:
        log.warning("dev mode: accepting the well-known dev tokens; never expose this server")
        callers = callers.merge(Callers.from_tokens(DEV_TOKENS))

    engine = make_engine(args.db)
    sessionmaker = make_sessionmaker(engine)

    async def prepare() -> None:
        await create_schema(engine)
        async with sessionmaker() as s:
            empty = (await s.scalar(select(func.count()).select_from(Customer))) == 0
        if empty:
            await seed(sessionmaker, as_of, args.seed)
            log.info("seeded synthetic data (seed %d, as of %s)", args.seed, as_of.isoformat())

    async def reset() -> None:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await create_schema(engine)
        await seed(sessionmaker, as_of, args.seed)
        log.info("re-seeded synthetic data (dev reset)")

    clock = (lambda: as_of) if args.freeze_time else (lambda: datetime.now(UTC))
    app = create_app(sessionmaker, callers, clock, reset=reset if args.dev else None)

    async def serve() -> None:
        await prepare()
        server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port))
        await server.serve()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
