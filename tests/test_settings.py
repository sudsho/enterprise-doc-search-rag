from pathlib import Path

from src.settings import load_config


def test_load_default_config():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.embed.provider in {"openai", "local"}
    assert cfg.retrieve.final_k > 0


def test_load_config_with_overrides(tmp_path):
    cfg = load_config(
        Path("configs/default.yaml"),
        overrides={"retrieve": {"final_k": 99}},
    )
    assert cfg.retrieve.final_k == 99
