import unittest
from pathlib import Path

from data.splits import build_kfold_splits, fit_survival_labels_from_training


def _patient_id(path: Path) -> str:
    return "-".join(path.stem.split("-")[:3])


class SurvivalCvProtocolTest(unittest.TestCase):
    def test_fold_bins_use_training_events_only(self) -> None:
        time_map = {
            "train_a": 10.0,
            "train_b": 20.0,
            "train_c": 30.0,
            "train_d": 40.0,
            "val_extreme": 1000.0,
        }
        censorship_map = {sample_id: 0.0 for sample_id in time_map}
        fit_ids = ["train_a", "train_b", "train_c", "train_d"]

        first = fit_survival_labels_from_training(
            time_map=time_map,
            censorship_map=censorship_map,
            fit_slide_ids=fit_ids,
            n_bins=2,
        )
        time_map["val_extreme"] = 1_000_000.0
        second = fit_survival_labels_from_training(
            time_map=time_map,
            censorship_map=censorship_map,
            fit_slide_ids=fit_ids,
            n_bins=2,
        )

        self.assertEqual(first.bins, second.bins)
        self.assertEqual(first.bins[1], 25.0)

    def test_joint_strata_keep_tcga_patients_isolated(self) -> None:
        paths = []
        strata = {}
        for stratum in range(8):
            for patient_idx in range(5):
                patient = stratum * 10 + patient_idx
                for slide_idx in range(2 if patient_idx == 0 else 1):
                    path = Path(
                        f"TCGA-AA-{patient:04d}-01Z-00-DX{slide_idx + 1}.pt"
                    )
                    paths.append(path)
                    strata[path.stem] = stratum

        folds = build_kfold_splits(
            paths=paths,
            label_map=strata,
            n_splits=5,
            seed=2026,
            strategy="stratified_group",
            shuffle=True,
        )

        for fold in folds:
            train_groups = {_patient_id(path) for path in fold["train_paths"]}
            val_groups = {_patient_id(path) for path in fold["val_paths"]}
            self.assertTrue(train_groups.isdisjoint(val_groups))
            self.assertEqual(
                {strata[path.stem] for path in fold["val_paths"]},
                set(range(8)),
            )


if __name__ == "__main__":
    unittest.main()
