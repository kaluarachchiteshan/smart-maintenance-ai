from smart_maintenance.mlops.registry import ModelRegistry


def test_versions_increment_per_name(tmp_path):
    reg = ModelRegistry(tmp_path)
    assert reg.register("fd001", tmp_path / "a", {"rmse": 15}).version == 1
    assert reg.register("fd001", tmp_path / "b", {"rmse": 12}).version == 2
    assert reg.register("fd002", tmp_path / "c", {"rmse": 14}).version == 1
    assert len(reg.versions("fd001")) == 2


def test_first_version_becomes_champion(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.register("fd001", tmp_path / "a", {"rmse": 15})
    assert reg.promote_if_better("fd001", 1)
    assert reg.champion("fd001").version == 1


def test_worse_challenger_is_not_promoted(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.register("fd001", tmp_path / "a", {"rmse": 12})
    reg.promote_if_better("fd001", 1)
    reg.register("fd001", tmp_path / "b", {"rmse": 13})
    assert not reg.promote_if_better("fd001", 2)
    assert reg.champion("fd001").version == 1


def test_better_challenger_replaces_and_archives(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.register("fd001", tmp_path / "a", {"rmse": 12})
    reg.promote_if_better("fd001", 1)
    reg.register("fd001", tmp_path / "b", {"rmse": 11})
    assert reg.promote_if_better("fd001", 2)
    stages = {v.version: v.stage for v in reg.versions("fd001")}
    assert stages == {1: "archived", 2: "production"}


def test_registry_persists(tmp_path):
    ModelRegistry(tmp_path).register("m", tmp_path / "a", {"rmse": 1}, run_id="abc")
    assert ModelRegistry(tmp_path).versions("m")[0].run_id == "abc"
