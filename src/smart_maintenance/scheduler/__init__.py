"""Maintenance planning: cost economics, data model, optimiser and reporting.

The package is deliberately independent of any persistence layer. Callers build
plain dataclasses (:mod:`smart_maintenance.scheduler.model`), hand them to
:func:`smart_maintenance.scheduler.optimizer.solve` and receive a
:class:`~smart_maintenance.scheduler.model.Schedule` back.

Submodules:

* :mod:`~smart_maintenance.scheduler.costs` - expected-cost model for choosing *when* to
  maintain an asset given a probabilistic remaining-useful-life estimate.
* :mod:`~smart_maintenance.scheduler.model` - jobs, technicians, problems and schedules.
* :mod:`~smart_maintenance.scheduler.optimizer` - CP-SAT model plus a greedy fallback.
* :mod:`~smart_maintenance.scheduler.report` - tabular and text views of a schedule.
"""
