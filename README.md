# Smart Maintenance AI

[![CI](https://github.com/kaluarachchiteshan/smart-maintenance-ai/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/kaluarachchiteshan/smart-maintenance-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**AI-powered predictive maintenance and CMMS platform for industrial assets.**

Smart Maintenance AI predicts the Remaining Useful Life (RUL) of turbofan engines
using the NASA C-MAPSS dataset, explains *why* an asset is degrading, and turns
those predictions into prioritised, scheduled maintenance work orders.

> 🚧 Under active development. See the [roadmap](#roadmap).

## Roadmap

- [ ] Data pipeline for NASA C-MAPSS (FD001–FD004)
- [ ] RUL models: baseline, gradient boosting, LSTM
- [ ] Prediction intervals and failure-mode classification
- [ ] Explainability (SHAP) and experiment tracking (MLflow)
- [ ] CMMS: assets, work orders, technicians, spare parts
- [ ] Maintenance schedule optimisation (OR-Tools)
- [ ] Real-time MQTT streaming inference
- [ ] AI maintenance copilot (LLM + RAG)
- [ ] Fleet dashboard
- [ ] Docker deployment
- [x] CI pipeline (lint + tests)

## License

[MIT](LICENSE)
