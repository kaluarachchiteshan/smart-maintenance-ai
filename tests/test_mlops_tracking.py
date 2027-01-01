from smart_maintenance.mlops import tracking


def test_noop_run_records_locally():
    with tracking.start_run("exp", enabled=False) as run:
        run.log_params({"model": {"name": "xgb", "depth": 5}, "subset": "FD001"})
        run.log_metrics({"rmse": 11.5})
    assert run.params == {"model.name": "xgb", "model.depth": 5, "subset": "FD001"}
    assert run.metrics == {"rmse": 11.5}
    assert run.run_id is None


def test_mlflow_run_writes_to_database(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.chdir(tmp_path)  # default artefact root is relative to the cwd
    with tracking.start_run("unit-test", run_name="r1", tracking_uri=uri) as run:
        run.log_params({"alpha": 1.0})
        run.log_metrics({"rmse": 12.0})
        run_id = run.run_id
    assert run_id
    assert (tmp_path / "mlflow.db").exists()
