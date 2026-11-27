import unittest
import numpy as np
from run_analysis import fuse_exact,fit_precision


class ExactPanelCTests(unittest.TestCase):
    def test_short_leads_are_never_fused(self):
        origins=np.array([96,108,120]);targets=np.arange(96,192)
        prediction=np.ones((3,96,56));prediction[:,:23]=1e20
        result=fuse_exact(prediction,origins,targets,np.ones((96,56)))
        self.assertTrue(np.isnan(result['prediction'][:23]).all())
        np.testing.assert_array_equal(result['prediction'][23:],1)
        self.assertTrue(np.all(result['last_input_row'][23:]<=targets[23:,None]-24))

    def test_weights_are_own_model_raw_inverse_error(self):
        origins=np.array([96,108]);values=np.zeros((300,56),dtype=np.float32)
        prediction=np.tile(np.arange(1,97,dtype=np.float32)[None,:,None],(2,1,56))
        mse,precision=fit_precision(prediction,origins,values,96,210)
        np.testing.assert_allclose(mse[:,0],np.arange(1,97)**2)
        np.testing.assert_allclose(precision[:,0],1/(np.arange(1,97)**2+1e-8))

    def test_validation_weights_do_not_read_test_targets(self):
        values=np.arange(300*56,dtype=float).reshape(300,56)
        pred=np.zeros((2,96,56));origins=np.array([96,108])
        _,before=fit_precision(pred,origins,values,96,210)
        values[210:]=1e30
        _,after=fit_precision(pred,origins,values,96,210)
        np.testing.assert_array_equal(before,after)


if __name__=='__main__':unittest.main()
