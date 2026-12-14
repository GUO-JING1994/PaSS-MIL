import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from core.runner import _regularization_kwargs
from models.estimators.structural_signal_estimator import StructuralSignalEstimator
from models.passmil import PaSSMIL
from models.registry import ModelRegistry
from utils.checkpoint import load_model_state_dict
from utils.config_loader import ConfigLoader


class PaSSMILTest(unittest.TestCase):
    def test_canonical_model_and_estimator_interfaces(self) -> None:
        self.assertTrue(ModelRegistry.is_registered("passmil"))
        self.assertTrue(issubclass(PaSSMIL, nn.Module))
        self.assertTrue(issubclass(StructuralSignalEstimator, nn.Module))

    def test_ddp_checkpoint_prefix_loads_strictly(self) -> None:
        torch.manual_seed(2026)
        source = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        expected = {key: value.detach().clone() for key, value in source.state_dict().items()}
        wrapped = {f"module.{key}": value for key, value in expected.items()}

        torch.manual_seed(7)
        target = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        load_model_state_dict(target, {"model": wrapped}, strict=True)

        for key, value in target.state_dict().items():
            torch.testing.assert_close(value, expected[key])

    def test_portable_data_root_preserves_config_contract(self) -> None:
        with patch.dict(os.environ, {"PASSMIL_DATA_ROOT": "/tmp/passmil-data"}, clear=False):
            cfg = ConfigLoader.load("configs/base.yaml")
        self.assertEqual(str(cfg.data.roots.pyg_dir), "/tmp/passmil-data")
        self.assertEqual(cfg.model.name, "passmil")
        self.assertEqual(cfg.model.estimator.signal_source, "structural")

    def test_retired_sparse_loss_is_explicitly_rejected(self) -> None:
        disabled = SimpleNamespace(lambda_sparse=0.0)
        self.assertEqual(_regularization_kwargs(disabled)["lambda_entropy"], 0.0)

        with self.assertRaisesRegex(ValueError, "retired compatibility field"):
            _regularization_kwargs(SimpleNamespace(lambda_sparse=1e-4))


if __name__ == "__main__":
    unittest.main()
