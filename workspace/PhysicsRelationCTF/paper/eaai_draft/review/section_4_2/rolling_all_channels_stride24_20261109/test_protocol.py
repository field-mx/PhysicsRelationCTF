import unittest
import numpy as np
from run_analysis import common_weights, fuse, mse_by_lead


class ProtocolTests(unittest.TestCase):
    def test_weights_positive_monotone_and_identical_rule(self):
        mse=np.tile(np.linspace(1,4,96)[:,None],(1,56))
        mse[20:30]=.1
        weights,_=common_weights(mse)
        self.assertTrue((weights>0).all())
        self.assertTrue((np.diff(weights,axis=0)<=1e-12).all())
        np.testing.assert_allclose(weights.sum(0),1)

    def test_fusion_uses_only_available_forecasts(self):
        origins=np.array([96,120]);targets=np.arange(96,124)
        prediction=np.stack([np.ones((96,56)),np.full((96,56),3)])
        weights=np.tile(np.arange(96,0,-1)[:,None],(1,56)).astype(float)
        result,lead,last=fuse(prediction,origins,targets,weights)
        self.assertEqual(result[23,0],1)
        self.assertAlmostEqual(result[24,0],(72+3*96)/(72+96))
        self.assertTrue((last<targets).all())
        self.assertTrue((lead>=1).all())

    def test_validation_weights_cannot_read_test_labels(self):
        origins=np.array([96,120]);pred=np.zeros((2,96,56))
        values=np.arange(300*56,dtype=float).reshape(300,56)
        before=mse_by_lead(pred,origins,values,96,210)
        values[210:]=1e20
        after=mse_by_lead(pred,origins,values,96,210)
        np.testing.assert_array_equal(before,after)


if __name__=='__main__':unittest.main()
