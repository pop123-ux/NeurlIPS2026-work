"""Synthetic software-format tests. These are NOT EST/TFN/MACE research measurements."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("est_table5_report",ROOT/"scripts"/"est_table5_report.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class FormatTests(unittest.TestCase):
    def test_bad_accuracy_rejected(self):
        with self.assertRaises(ValueError):
            mod.ensure_number(101.0,"accuracy",0,100)

    def test_zip_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"duplicate.zip"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("a.json","{}")
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",UserWarning)
                    z.writestr("a.json","{}")
            with self.assertRaises(ValueError):
                mod.Archive(path)

    def test_est_missing_raw_results_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"est-synthetic.zip"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("not_raw.json","{}")
            with self.assertRaises(ValueError):
                mod.est_audit(path)

    def test_grouping_is_in_sample_only(self):
        synthetic=[
            {"fold":3,"model":"EST","seed":0,"accuracy_pct":100.0,"minimum_logit_margin":1.0},
            {"fold":3,"model":"TFN","seed":0,"accuracy_pct":50.0,"minimum_logit_margin":0.0},
            {"fold":3,"model":"MACE","seed":0,"accuracy_pct":50.0,"minimum_logit_margin":0.0},
        ]
        got=mod.grouped(synthetic)
        self.assertEqual(len(got),3)
        self.assertEqual(got[0]["n"],1)

    def test_missing_audit_cannot_claim_verification(self):
        est=[{"fold":3,"accuracy_pct":100.0}]
        baseline=[{"fold":3,"accuracy_pct":50.0,"minimum_logit_margin":0.0}]
        result=mod.verdict(est,baseline,{"checks_sufficient_for_est_run_acceptance":False},
                           {"evidence_complete":False})
        self.assertIn("INCONCLUSIVE",result)


if __name__=="__main__":unittest.main()