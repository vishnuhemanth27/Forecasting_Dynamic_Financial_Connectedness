import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dy_diagnostics.analysis import (
    tci,connectedness,validate_matrices,intensity_allocation,
    circular_block_bootstrap_mean_ci,fdr_bh,run_diagnostics,
)


def rows(n=30, k=4, seed=1):
    r=np.random.default_rng(seed)
    x=r.uniform(.1,1,(n,k,k))
    return x/x.sum(-1,keepdims=True)


class DiagnosticsTests(unittest.TestCase):
    def test_diagonal_identity(self):
        s=rows()
        self.assertTrue(np.allclose(tci(s),100*(1-np.trace(s,axis1=1,axis2=2)/4)))
        f,tt,net=connectedness(s)
        self.assertTrue(np.allclose(f,1-np.diagonal(s,axis1=1,axis2=2)))
        self.assertTrue(np.allclose(tt.sum(-1),f.sum(-1)))
        self.assertTrue(np.allclose(net.sum(-1),0))

    def test_counterfactual_identity(self):
        b=rows(seed=3);r=rows(seed=6)
        a,c=intensity_allocation(b,r)
        self.assertTrue(np.allclose(a.sum(-1),1))
        self.assertTrue(np.allclose(c.sum(-1),1))
        self.assertTrue(np.allclose(tci(a),tci(r)))
        self.assertTrue(np.allclose(tci(c),tci(b)))
        self.assertTrue(np.allclose(connectedness(a)[0],connectedness(r)[0]))
        self.assertTrue(np.allclose(connectedness(c)[0],connectedness(b)[0]))

    def test_all_own_variance_fallback(self):
        eye=np.repeat(np.eye(4)[None],30,axis=0)
        a,c=intensity_allocation(eye,rows(seed=7))
        self.assertTrue(np.allclose(c,eye))
        validate_matrices(a)

    def test_reject_broken_inputs(self):
        b=rows(); b[0,0,0]=-1
        with self.assertRaises(ValueError):validate_matrices(b)
        with self.assertRaises(ValueError):intensity_allocation(b,rows(seed=2))

    def test_bootstrap_constant(self):
        d=np.repeat(.4,97)
        for length in [1,11,168]:
            c=circular_block_bootstrap_mean_ci(d, length, 99, seed=8)
            self.assertAlmostEqual(c['bootstrap_low'],.4,places=9)
            self.assertAlmostEqual(c['bootstrap_high'],.4,places=9)

    def test_fdr(self):
        got=fdr_bh(np.array([.03,.001,.1,.02]))
        self.assertTrue(np.allclose(got,[.04,.004,.1,.04]))

    def test_small_contiguous_end_to_end(self):
        b=rows(140,seed=3);rr=rows(140,seed=4);actual=rows(140,seed=5)
        # Make RR close to truth but preserve stoch.
        rr=.9*actual+.1*rr
        tr=rows(140,seed=9)
        art={(2,720,10,'residual'):{
            'actual_test':actual,'sw0_test':b,'current_test':rows(140,seed=10),
            'actual_train':tr,'sw0_train':rows(140,seed=8),
            'predictions':{'ResidualRaw':rr},'test_origins':np.arange(4000,4140,dtype=int)
        }}
        with tempfile.TemporaryDirectory() as tmp:
            status=run_diagnostics(art,tmp,bootstrap_replications=30,selected_blocks=(72,168,336))
            self.assertEqual(status['configurations_evaluated'],1)
            self.assertFalse(status['grid_complete_72'])
            self.assertTrue((Path(tmp)/'fig1_RR_vs_training_median.pdf').exists())
            self.assertTrue((Path(tmp)/'intensity_allocation_counterfactuals.csv').exists())
            inf=pd.read_csv(Path(tmp)/'RR_vs_training_median_paired_inference.csv')
            self.assertIn('BH_adjusted_p_partial_TCI_family',inf.columns)
            self.assertNotIn('BH_adjusted_p_72_TCI_family',inf.columns)

if __name__=='__main__': unittest.main()
