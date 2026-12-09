"""Synthetic software unit tests; not ARFP observations."""
import importlib.util
import pathlib
import unittest

PATH=pathlib.Path(__file__).resolve().parents[1]/"tasks"/"arfp_evidence.py"
spec=importlib.util.spec_from_file_location("arfp_evidence",PATH)
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class ARFPEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows=[
          {"sample_id":f"p{i}","identity_id":f"anonymous-{i}","seed":0,
           "attack":"restorer","class":"restoration",
           "protected_similarity":0.1,"post_attack_similarity":0.7,
           "authorized_similarity":0.9,"nonce_ber":0.49}
          for i in range(5)]

    def test_paired_score_and_nonce(self):
        r=audit.analyze(self.rows,0.4,0.2,200)[0]
        self.assertEqual(r["proxy_psr_before"],1)
        self.assertEqual(r["proxy_psr_after"],0)
        self.assertEqual(r["proxy_psr_change"],-1)
        self.assertEqual(r["authorized_accept_rate"],1)
        self.assertEqual(r["tamper_flag_rate"],1)

    def test_reject_private_payload(self):
        with self.assertRaises(ValueError):
            audit.validate([dict(r,image_path="private.png") for r in self.rows])

    def test_duplicate_measurements(self):
        with self.assertRaises(ValueError):
            audit.validate(self.rows+[self.rows[0]])

    def test_not_enough_independent_subjects(self):
        self.assertIsNone(audit.cluster_ci(self.rows[:1],lambda r:1.,200))

    def test_bad_ber(self):
        with self.assertRaises(ValueError):
            audit.validate([dict(self.rows[0],nonce_ber=1.5)])

if __name__=="__main__":
    unittest.main()
