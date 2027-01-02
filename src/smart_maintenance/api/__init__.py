"""REST API over :class:`~smart_maintenance.platform.MaintenancePlatform`.

Run it with ``python -m smart_maintenance.api`` or
``uvicorn smart_maintenance.api:create_app --factory``.
"""

from smart_maintenance.api.app import create_app

__all__ = ["create_app"]
