"""Unit tests are software checks ONLY and never evidence for paper PSR."""
from pathlib import Path
import importlib.util
import unittest
try:
    import torch
except ModuleNotFoundError as e:
    if e.name != 'torch':
        raise
    raise unittest.SkipTest('ARFP reconstruction tests require optional PyTorch; run in a torch-enabled environment') from e

ROOT=Path(__file__).resolve().parents[1]
def mod(path, name):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
ref=mod('tasks/arfp_reference.py','arfp_recon_reference')
audit=mod('tasks/arfp_table3.py','arfp_recon_table3')
class Reference(unittest.TestCase):
    def test_batch_shapes_and_alpha(self):
        x=torch.zeros(1,3,112,112)
        k=torch.ones(1,256)
        n=torch.zeros(1,64)
        p,r,d,a=ref.model_set(alpha=.05,channels=4,depth=1)
        z=p(x,k,n)
        self.assertEqual(z.shape,x.shape)
        self.assertLessEqual(float((z-x).detach().abs().max()),.0500001)
        self.assertEqual(r(z,k,n).shape,x.shape)
        self.assertEqual(tuple(d(z).shape),(1,64))
        self.assertEqual(a(z).shape,x.shape)

    def test_bad_key_is_rejected(self):
        p,_,_,_=ref.model_set(channels=4,depth=1)
        with self.assertRaises(ValueError):
            p(torch.zeros(1,3,112,112),torch.zeros(1,255),torch.zeros(1,64))

class Table3(unittest.TestCase):
    def setUp(self):
        self.rows=[{'sample_id':f's{i}','identity_id':f'p{i}', 'evaluation_id':'FR-1',
                    'method':m,'restorer':'BINN','correct_after':(i%2==0)}
                   for m in ['ARFP','Chameleon','Fawkes'] for i in range(6)]
    def test_psr_and_comparison(self):
        measurements,parity=audit.audit(self.rows)
        self.assertEqual(len(measurements),3)
        self.assertEqual(measurements[0]['psr_pct'],50)
        self.assertTrue(parity[0]['sample_and_evaluator_parity'])
    def test_rejects_nonboolean_correctness(self):
        self.rows[0]['correct_after']='False'
        with self.assertRaises(ValueError):audit.audit(self.rows)
    def test_rejects_duplicate(self):
        with self.assertRaises(ValueError):audit.audit(self.rows+[self.rows[0]])
    def test_unmatched_evaluation_is_flagged(self):
        self.rows[0]['evaluation_id']='FR-2'
        _,parity=audit.audit(self.rows)
        self.assertFalse(parity[0]['sample_and_evaluator_parity'])

if __name__=='__main__': unittest.main()