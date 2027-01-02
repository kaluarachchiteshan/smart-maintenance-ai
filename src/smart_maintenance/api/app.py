"""FastAPI application factory."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from smart_maintenance import __version__
from smart_maintenance.api.errors import install_error_handlers
from smart_maintenance.api.middleware import REQUEST_ID_HEADER, RequestIDMiddleware
from smart_maintenance.api.routers import copilot, fleet, planning, system, work_orders
from smart_maintenance.platform import MaintenancePlatform

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = ("http://localhost:8501", "http://127.0.0.1:8501")

TAGS = [
    {"name": "system", "description": "Health checks and the served model."},
    {
        "name": "fleet",
        "description": "Remaining-useful-life intervals, risk, failure modes, explanations "
        "and maintenance economics per engine.",
    },
    {
        "name": "work orders",
        "description": "CMMS work orders: lifecycle transitions and automatic creation from "
        "predictions.",
    },
    {"name": "planning", "description": "Optimised technician schedule and maintenance KPIs."},
    {"name": "model", "description": "Model monitoring: input data drift."},
    {"name": "copilot", "description": "Maintenance assistant grounded in fleet data and manuals."},
]

DESCRIPTION = """\
Predictive maintenance for NASA C-MAPSS turbofan engines, closed-loop with a CMMS.

* **Fleet** - RUL prediction intervals, risk levels, failure modes and top factors.
* **Work orders** - AI-generated predictive work orders and their lifecycle.
* **Planning** - skill- and parts-aware technician schedule, reliability KPIs.
* **Copilot** - grounded answers with citations to the maintenance manuals.
"""


def _cors_origins(origins: Sequence[str] | None) -> list[str]:
    if origins is not None:
        return list(origins)
    env = os.environ.get("SM_CORS_ORIGINS", "").strip()
    if env:
        return [o.strip() for o in env.split(",") if o.strip()]
    return list(DEFAULT_CORS_ORIGINS)


def create_app(
    platform: MaintenancePlatform | None = None,
    *,
    platform_factory: Callable[[], MaintenancePlatform] | None = None,
    subset: str | None = None,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Build the API.

    Args:
        platform: Ready platform to serve (tests inject a synthetic one here).
        platform_factory: Called at startup when ``platform`` is not given. Defaults to
            :meth:`MaintenancePlatform.from_settings` for ``subset`` (or ``SM_SUBSET``,
            default ``FD001``).
        subset: C-MAPSS subset for the default factory.
        cors_origins: Allowed browser origins (default ``SM_CORS_ORIGINS`` or the local
            Streamlit dashboard). ``["*"]`` allows any origin.
    """
    chosen = (subset or os.environ.get("SM_SUBSET") or "FD001").upper()
    factory = platform_factory or (lambda: MaintenancePlatform.from_settings(chosen))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "platform", None) is None:
            logger.info("Starting maintenance platform")
            app.state.platform = factory()
        yield

    app = FastAPI(
        title="Smart Maintenance AI",
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    app.state.platform = platform

    origins = _cors_origins(cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestIDMiddleware)
    install_error_handlers(app)

    for module in (system, fleet, work_orders, planning, copilot):
        app.include_router(module.router)
    return app
