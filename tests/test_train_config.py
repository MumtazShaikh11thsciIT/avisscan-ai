"""Unit tests for aviscan.train.config."""

import json

import pytest

from aviscan.train.config import TrainConfig, TrainConfigError


class TestDefaults:
    def test_defaults_valid(self):
        cfg = TrainConfig()
        assert cfg.seed == 42
        assert cfg.epochs == 50
        assert cfg.lambda_aux == pytest.approx(0.1)
        assert cfg.device == "cpu"
        assert cfg.threshold is None

    def test_model_kwargs(self):
        cfg = TrainConfig()
        assert cfg.model_kwargs() == {
            "pretrained": False,
            "attention_hidden": 64,
            "classifier_dropout": 0.0,
            "normalize_input": True,
        }


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"epochs": 0},
            {"batch_size": 0},
            {"lr": 0.0},
            {"lr": -1.0},
            {"weight_decay": -1.0},
            {"grad_clip_norm": -1.0},
            {"lambda_aux": -1.0},
            {"classifier_dropout": 1.0},
            {"classifier_dropout": -0.1},
            {"val_frac": 0.0},
            {"val_frac": 1.0},
            {"img_size": 0},
            {"threshold": 1.5},
            {"threshold": -0.1},
            {"early_stop_patience": -1},
            {"scheduler_factor": 0.0},
            {"scheduler_factor": 1.5},
        ],
    )
    def test_invalid_raises(self, kwargs):
        with pytest.raises(TrainConfigError):
            TrainConfig(**kwargs)

    def test_valid_edge_cases(self):
        TrainConfig(threshold=0.5, scheduler_factor=1.0, grad_clip_norm=0.0, early_stop_patience=0)


class TestSerialization:
    def test_dict_roundtrip(self):
        cfg = TrainConfig(seed=7, epochs=3, batch_size=4, lambda_aux=0.2, run_dir="x")
        assert TrainConfig.from_dict(cfg.to_dict()) == cfg

    def test_json_roundtrip(self, tmp_path):
        cfg = TrainConfig(seed=7, epochs=3)
        p = tmp_path / "cfg.json"
        cfg.to_json(p)
        assert json.loads(p.read_text())["epochs"] == 3
        assert TrainConfig.from_json(p) == cfg
