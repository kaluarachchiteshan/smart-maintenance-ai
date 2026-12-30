"""Computerised maintenance management system (CMMS).

The package models an ISA-95 style asset hierarchy, technicians, spare parts and
work orders, and closes the loop between remaining-useful-life predictions and
maintenance execution:

* :mod:`~smart_maintenance.cmms.db` - engine, session and schema helpers.
* :mod:`~smart_maintenance.cmms.models` - typed ORM entities.
* :mod:`~smart_maintenance.cmms.inventory` - spare-part reservation and replenishment.
* :mod:`~smart_maintenance.cmms.workorders` - work-order lifecycle services.
* :mod:`~smart_maintenance.cmms.auto` - risk classification and automatic work orders.
* :mod:`~smart_maintenance.cmms.kpis` - reliability and maintenance KPIs.
* :mod:`~smart_maintenance.cmms.seed` - deterministic demo plant.
"""
