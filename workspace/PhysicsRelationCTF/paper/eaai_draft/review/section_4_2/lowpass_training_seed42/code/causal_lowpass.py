"""Fixed causal low-pass preprocessing; no backward pass or time realignment."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

SAMPLE_HZ=1.
CUTOFF_HZ=.05
ORDER=2


def filter_sos():
    return butter(ORDER,CUTOFF_HZ,btype='lowpass',fs=SAMPLE_HZ,output='sos')


def causal_lowpass(values,zi=None):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError('Expected a finite, nonempty time-by-channel matrix')
    sos=filter_sos()
    if zi is None:
        # Initialize internal state at the first actual observation. No rows
        # are added, repeated, reflected, or backfilled to initialize the filter.
        zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:]
    return sosfilt(sos,x,axis=0,zi=zi)
