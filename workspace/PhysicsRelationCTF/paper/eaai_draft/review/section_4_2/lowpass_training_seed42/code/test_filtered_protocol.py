"""Data-protocol and native-backbone regression checks, without training."""
import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from filtered_data import DATA, CACHE, fit_scalers, load_filtered
from run_experiment import make_model
from physics import config

torch.set_num_threads(2)


class FilteredProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets,cls.graph,cls.meta,cls.selection,cls.scalers = load_filtered()

    def test_train_val_test_share_filtered_source(self):
        raw = np.load(DATA/'raw_values.npy')
        mean,scale = np.asarray(self.scalers['raw_mean']),np.asarray(self.scalers['raw_scale'])
        for split,dataset in self.datasets.items():
            x,y = dataset[0]
            _,t = dataset.origins[0]
            np.testing.assert_allclose(x.numpy()*scale+mean,raw[t-96:t],rtol=2e-6,atol=2e-3)
            np.testing.assert_allclose(y.numpy()*scale+mean,raw[t:t+96],rtol=2e-6,atol=2e-3)
        self.assertEqual(self.meta['input_and_target'],'both causal low-pass filtered')

    def test_time_splits_and_origins_unchanged(self):
        self.assertEqual(self.selection['windows'],dict(train=14349,val=50,test=50))
        for split,dataset in self.datasets.items():
            np.testing.assert_array_equal(dataset.origins,np.load(CACHE/f'{split}_origins.npy'))

    def test_empirical_scalers_never_read_future(self):
        raw = np.load(DATA/'raw_values.npy')
        altered = raw.copy()
        altered[14540:] += 987654.
        a = fit_scalers(raw,14540,self.meta['channels'],self.graph)
        b = fit_scalers(altered,14540,self.meta['channels'],self.graph)
        self.assertEqual(a,b)

    def test_fixed_graph_and_stationary_exclusion(self):
        self.assertEqual(len(self.meta['channels']),56)
        self.assertEqual(len(self.meta['exclusions']),5)
        self.assertEqual(len(self.graph['edges']),73)
        self.assertEqual(self.graph['channels'],self.meta['channels'])

    def test_shared_initial_backbone_and_zero_strength_equivalence(self):
        cfg = config(56)
        cfg.update(d_model=32,n_heads=4,d_ff=64,dropout=0.)
        ctf = make_model('CTF',cfg,self.graph,self.scalers,42,{}).eval()
        pr = make_model('Physics',cfg,self.graph,self.scalers,42,
                        dict(beta=.05,gamma=.75,rho=.001,representation='centered',lag_mode='physical')).eval()
        for key,value in ctf.state_dict().items():
            torch.testing.assert_close(value,pr.state_dict()[key],rtol=0,atol=0)
        pr.set_strengths(0.,0.,0.)
        x = torch.stack([self.datasets['train'][200][0],self.datasets['train'][1000][0]])
        with torch.no_grad():
            torch.testing.assert_close(ctf(x,None,None,None),pr(x,None,None,None),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
