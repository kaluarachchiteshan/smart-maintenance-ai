# Architecture

Smart Maintenance AI turns raw engine telemetry into scheduled, explained
maintenance work. The system is organised in layers that mirror an industrial
predictive-maintenance stack (ISO 13374 condition monitoring: data acquisition
→ data manipulation → state detection → health assessment → prognostics →
advisory generation).

```mermaid
flowchart LR
    subgraph Edge["Plant floor (ISA-95 L1-L2)"]
        SIM[Fleet simulator<br/>C-MAPSS replay] -->|MQTT telemetry| BROKER[(Mosquitto<br/>Unified Namespace)]
    end
    subgraph AI["AI layer"]
        PROC[Stream processor] --> BUNDLE[Model bundle]
        BUNDLE --> FP[Feature pipeline<br/>regime norm + windows]
        BUNDLE --> RUL[RUL model<br/>XGBoost / LSTM]
        BUNDLE --> CONF[Cross-conformal<br/>90% intervals]
        BUNDLE --> FM[Failure-mode<br/>classifier]
        BUNDLE --> SHAP[SHAP explainer]
        BUNDLE --> DRIFT[Drift monitor]
    end
    subgraph Ops["Maintenance operations (ISA-95 L3)"]
        CMMS[(CMMS<br/>assets, work orders,<br/>spare parts)]
        SCHED[CP-SAT scheduler]
        COP[Maintenance copilot<br/>LLM + RAG]
    end
    BROKER --> PROC
    PROC -->|predictions / alerts| BROKER
    BUNDLE -->|risk + RUL interval| CMMS
    CMMS --> SCHED
    CMMS --> COP
    BUNDLE --> COP
    API[FastAPI] --- CMMS
    API --- BUNDLE
    UI[Streamlit dashboard] --- API
```

## Layers

| Layer | Package | Responsibility |
|---|---|---|
| Data | `smart_maintenance.data` | Verified download, loaders, sensor metadata, RUL labels |
| Features | `smart_maintenance.features` | Regime normalisation, trend-based sensor selection, leakage-free window features |
| Models | `smart_maintenance.models` | Linear, XGBoost and LSTM regressors, conformal intervals, failure-mode diagnosis, metrics |
| Explainability | `smart_maintenance.explain` | SHAP contributions aggregated per physical sensor |
| MLOps | `smart_maintenance.mlops` | MLflow tracking, champion/challenger registry, PSI/KS drift |
| Training & serving | `training.py`, `serving.py` | Cross-validated training, model bundles used by every consumer |
| CMMS | `smart_maintenance.cmms` | ISA-95 asset hierarchy, work-order lifecycle, inventory, auto work orders, KPIs |
| Scheduling | `smart_maintenance.scheduler` | Maintenance economics and CP-SAT technician scheduling |
| Streaming | `smart_maintenance.stream` | UNS topics, MQTT transport, simulator, real-time processor |
| Copilot | `smart_maintenance.copilot` | Manual retrieval, fleet context, LLM providers, grounded answers |

## Key design decisions

- **Engine-level splits everywhere.** Cross-validation, calibration and
  failure-mode evaluation never split one engine across train and test, so
  reported metrics reflect performance on unseen engines.
- **Decisions use the lower bound.** Risk and work-order due dates come from
  the 90 % lower RUL bound, not the point estimate, because a late repair
  costs far more than an early one (the asymmetric PHM08 score encodes this).
- **One bundle, many consumers.** The API, dashboard and stream processor all
  load the same serialised bundle, so a prediction is identical wherever it is
  shown.
- **Works offline.** The copilot falls back to a deterministic responder and
  MQTT has an in-memory transport, so the full demo runs without API keys or
  a broker.
