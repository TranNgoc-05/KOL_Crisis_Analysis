import tempfile
import unittest
from pathlib import Path
import pandas as pd
import yaml
from src.config import PROJECT_ROOT, load_config
from src.evaluation.metrics import evaluate_predictions, load_train_validation, verify_branch_alignment
from src.models.baseline_svm import run_svm_baselines

class BaselineTests(unittest.TestCase):
    def test_unknown_label(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(["neutral"], ["bad"], "test")

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config()
            cfg["paths"].update(splits_dir=str(root), audit_file="audit.json",
                sc1_svm_dir="svm", sc1_phobert_dir="pb")
            for key in ("models_dir", "reports_tables_dir", "reports_figures_dir", "reports_predictions_dir"):
                cfg["paths"][key] = str(root / key)
            (root / "audit.json").write_text('{"checks":"PASS"}')
            labels = cfg["labels"]["order"]
            for branch, text_col in [("svm", "text_svm"), ("pb", "text_phobert")]:
                d = root / branch
                d.mkdir()
                for split, offset in [("train", 0), ("validation", 100)]:
                    pd.DataFrame({"sample_uid": [str(offset+i).zfill(4) for i in range(9)],
                                  text_col: ["ghét tệ", "bình thường", "rất tốt"]*3,
                                  "label": labels*3}).to_csv(d / f"{split}.csv", index=False)
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            summary, _, _ = run_svm_baselines(path)
            self.assertEqual(len(summary), 3)
            self.assertTrue((root / "models_dir/sc1_linear_svm_default.joblib").is_file())
            self.assertTrue((root / "reports_figures_dir/baseline_confusion_matrices.png").is_file())
            a = load_train_validation(root / "svm", {}, labels, "svm")
            b = load_train_validation(root / "pb", {}, labels, "phobert")
            verify_branch_alignment(a, b)
            df = pd.read_csv(root / "svm/validation.csv", dtype=str)
            df.loc[0, "sample_uid"] = "0000"
            df.to_csv(root / "svm/validation.csv", index=False)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_train_validation(root / "svm", {}, labels, "svm")

if __name__ == "__main__":
    unittest.main()
