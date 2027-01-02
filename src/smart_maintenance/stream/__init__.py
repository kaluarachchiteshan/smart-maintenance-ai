"""Real-time IIoT telemetry: MQTT transport, fleet simulator and stream processor.

Modules:

* :mod:`~smart_maintenance.stream.messages` - versioned payloads and UNS topic scheme
* :mod:`~smart_maintenance.stream.transport` - MQTT and in-memory transports
* :mod:`~smart_maintenance.stream.simulator` - replays C-MAPSS engines as live telemetry
* :mod:`~smart_maintenance.stream.consumer` - rolling buffers, predictions and alerts
* :mod:`~smart_maintenance.stream.run` - command-line entry points
"""
