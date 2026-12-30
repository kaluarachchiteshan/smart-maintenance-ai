from smart_maintenance import __version__
from smart_maintenance.cli import main
from smart_maintenance.config import get_settings


def test_version_is_semver():
    assert len(__version__.split(".")) == 3


def test_settings_paths():
    settings = get_settings()
    assert settings.raw_dir.name == "raw"
    assert settings.processed_dir.parent == settings.data_dir


def test_cli_runs_without_command(capsys):
    assert main([]) == 0
    assert "smart-maintenance" in capsys.readouterr().out
