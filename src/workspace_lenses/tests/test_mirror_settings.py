"""The mirror's bucket and base URL are settings: flag first, then the environment, else an error."""

from __future__ import annotations

from pathlib import Path

import pytest

from workspace_lenses.mirror import purge, settings


def test_flag_beats_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(settings.BUCKET_ENV, "from-env")
    monkeypatch.setenv(settings.BASE_URL_ENV, "https://env.example/models/hf/")
    assert settings.bucket_name() == "from-env"
    assert settings.bucket_name("from-flag") == "from-flag"
    assert settings.base_url() == "https://env.example/models/hf"
    assert settings.base_url("https://flag.example/hf") == "https://flag.example/hf"


def test_missing_settings_say_how_to_set_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(settings.BUCKET_ENV, raising=False)
    monkeypatch.delenv(settings.BASE_URL_ENV, raising=False)
    with pytest.raises(SystemExit, match="MIRROR_BUCKET"):
        settings.bucket_name()
    with pytest.raises(SystemExit, match="MIRROR_BASE_URL"):
        purge.mirror_index_urls("org/repo")


def test_env_file_from_flag_or_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / "mirror.env"
    env.write_text("# keys\nMIRROR_BUCKET='file-bucket'\nR2_S3_ENDPOINT=https://r2.example\n")
    monkeypatch.delenv(settings.BUCKET_ENV, raising=False)
    monkeypatch.delenv("R2_S3_ENDPOINT", raising=False)
    monkeypatch.setenv(settings.ENV_FILE_ENV, str(env))
    assert settings.env_file() == env
    assert settings.env_file(tmp_path / "other.env") == tmp_path / "other.env"
    settings.load_env(env)
    assert settings.bucket_name() == "file-bucket"


def test_no_internal_hosts_in_the_mirror_code() -> None:
    mirror_dir = Path(settings.__file__).parent
    for path in mirror_dir.glob("*.py"):
        text = path.read_text()
        assert "openaudit" not in text.lower(), path.name
        assert "models-public" not in text, path.name
