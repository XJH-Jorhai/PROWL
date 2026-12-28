"""Passive leading-edge power. Input is centered CFR, with no geometry or ray metadata."""
import numpy as np
from scipy.fft import ifft

SPACING_HZ = 312500
OS = 8


def extract(cfr):
    """Return first/total dBm and thresholded RMS spread in ns for a 15 dBm transmitter.

    Time zero is the CFR phase reference. Circular taps near the end can contribute
    energy to a near-zero peak, but cannot precede positive-delay candidates.
    """
    h = np.asarray(cfr)
    n = h.shape[-1]
    if n not in (64,512,1024) or not np.iscomplexobj(h) or not np.isfinite(h).all():
        raise ValueError("Expected finite centered complex CFR")
    h = h.reshape(-1,n).astype(np.complex128)
    window = np.hanning(n+1)[:-1]
    # Zero filling after the ordered bins shifts phase only, leaving PDP unchanged.
    length = n*OS
    pdp = abs(ifft(h*window,n=length,axis=-1))**2 * (length/(window@window))
    peak = pdp.max(1,keepdims=True)
    if (peak<=0).any():
        raise ValueError("Unpowered link")
    floor = np.median(pdp,axis=1,keepdims=True)
    threshold = np.maximum(peak*10**(-22/10),floor*12)
    local = (pdp>=np.roll(pdp,1,1)) & (pdp>np.roll(pdp,-1,1))
    leading = local & (pdp>=threshold)
    if not leading.any(1).all():
        raise ValueError("No detectable first peak")
    idx = leading.argmax(1)
    offsets = np.arange(-2*OS,2*OS+1)
    taps = (idx[:,None]+offsets)%length
    energy = np.take_along_axis(pdp,taps,axis=1)
    # Stop at the midpoint if another resolved peak shares the main lobe.
    following = np.take_along_axis(leading,(idx[:,None]+np.arange(1,4*OS+1))%length,axis=1)
    right = np.where(following.any(1),(following.argmax(1)+1)//2,2*OS)
    first = (energy*(offsets<=right[:,None])).sum(1)
    total = (abs(h)**2).mean(1)
    weights = np.where(pdp>=np.maximum(peak*10**(-35/10),floor*10),pdp,0)
    weights /= weights.sum(1,keepdims=True)
    time = np.fft.fftfreq(length)*1e9/SPACING_HZ
    mean = (weights*time).sum(1)
    rms = np.sqrt((weights*(time-mean[:,None])**2).sum(1))
    shape = np.shape(cfr)[:-1]
    return tuple(a.reshape(shape) for a in (15+10*np.log10(first),15+10*np.log10(total),rms))
