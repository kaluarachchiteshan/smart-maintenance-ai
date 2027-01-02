"""AI maintenance copilot grounded in fleet predictions and maintenance manuals.

Modules:
    retrieval - TF-IDF search over the markdown manuals in ``docs/manuals``.
    context   - compact fleet context (asset predictions and work orders).
    providers - Anthropic, Ollama and offline back-ends.
    assistant - :class:`~smart_maintenance.copilot.assistant.MaintenanceCopilot`.
"""
