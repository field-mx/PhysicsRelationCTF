"""Kernel fixtures only: no simulated observations enter the experiment."""
import importlib.util
import unittest
import numpy as np


class CausalLowpassTests(unittest.TestCase):
    def kernel(self):
        self.assertIsNotNone(importlib.util.find_spec('causal_lowpass'),
                             'Causal low-pass preprocessing is not implemented yet')
        from causal_lowpass import causal_lowpass
        return causal_lowpass

    def test_future_changes_cannot_modify_past_outputs(self):
        kernel=self.kernel()
        t=np.arange(512)
        x=np.sin(.03*t)[:,None]
        changed=x.copy();changed[256:]+=10
        a,_=kernel(x);b,_=kernel(changed)
        np.testing.assert_array_equal(a[:256],b[:256])

    def test_slow_component_preserved_and_fast_component_attenuated(self):
        kernel=self.kernel()
        t=np.arange(8192)
        for frequency,lower,upper in ((.005,.99,1.01),(.2,0.,.06)):
            x=np.sin(2*np.pi*frequency*t)[:,None]
            y,_=kernel(x)
            gain=np.std(y[2048:])/np.std(x[2048:])
            self.assertGreaterEqual(gain,lower)
            self.assertLess(gain,upper)

    def test_split_processing_preserves_continuous_filter_state(self):
        kernel=self.kernel()
        x=np.arange(1000,dtype=float)[:,None]/1000
        full,_=kernel(x)
        left,state=kernel(x[:500]);right,_=kernel(x[500:],zi=state)
        np.testing.assert_array_equal(full,np.concatenate([left,right]))

    def test_constant_channels_are_preserved_without_startup_padding(self):
        kernel=self.kernel()
        x=np.tile([0.,3.,-2.],(256,1))
        y,_=kernel(x)
        self.assertEqual(y.shape,x.shape)
        np.testing.assert_allclose(y,x,rtol=1e-12,atol=1e-12)


if __name__=='__main__':unittest.main()
