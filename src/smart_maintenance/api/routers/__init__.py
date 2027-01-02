"""Route modules of the REST API, one per OpenAPI tag."""

from smart_maintenance.api.routers import copilot, fleet, planning, system, work_orders

__all__ = ["copilot", "fleet", "planning", "system", "work_orders"]
