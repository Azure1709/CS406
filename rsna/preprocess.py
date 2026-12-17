import cv2
import numpy as np

METHODS = ('raw',)  # prepare.py materializes only the common raw dataset

def read_gray(path):
    from pathlib import Path
    if Path(path).suffix.lower() == '.dcm':
        import pydicom
        from pydicom.pixels import apply_modality_lut
        d = pydicom.dcmread(path)
        a = np.asarray(apply_modality_lut(d.pixel_array, d), dtype=np.float32)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError(f'Unsupported DICOM: {path}')
        lo, hi = a.min(), a.max()
        a = np.clip((a-lo)*255/max(float(hi-lo), 1e-6), 0, 255)
        if d.PhotometricInterpretation == 'MONOCHROME1':
            a = 255-a
        return a.astype(np.uint8)
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f'Cannot read {path}')
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY if a.shape[2]==3 else cv2.COLOR_BGRA2GRAY)
    if a.dtype != np.uint8:
        lo, hi = float(a.min()), float(a.max())
        a = np.clip((a.astype(np.float32)-lo)*255/max(hi-lo,1e-6),0,255).astype(np.uint8)
    return a

def transform(a, method):
    """A step dict or an ordered list of steps; no geometric transformations."""
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError('Expected uint8 grayscale')
    if isinstance(method, list):
        x = a.copy()
        for step in method:
            x = transform(x, step)
        return x
    if isinstance(method, str):
        method = {'name': method}
    name = method['name']
    if name == 'raw': return a.copy()
    if name == 'he': return cv2.equalizeHist(a)
    if name == 'clahe':
        n = int(method.get('tile', 8))
        return cv2.createCLAHE(clipLimit=float(method.get('clip', 2)), tileGridSize=(n,n)).apply(a)
    if name == 'gamma':
        g = float(method['gamma'])
        if g <= 0: raise ValueError('gamma must be positive')
        return cv2.LUT(a, np.rint(255*(np.arange(256)/255)**g).astype(np.uint8))
    if name == 'wavelet':
        wave = method.get('family', 'haar'); level = int(method.get('level', 1)); gain = float(method.get('gain', 1.2))
        if wave == 'haar' and level == 1:
            h,w=a.shape
            x=np.pad(a.astype(np.float32),((0,h%2),(0,w%2)),mode='edge')
            low=(x[::2,::2]+x[1::2,::2]+x[::2,1::2]+x[1::2,1::2])/4
            low=low.repeat(2,0).repeat(2,1)
            return np.rint(np.clip((low+gain*(x-low))[:h,:w],0,255)).astype(np.uint8)
        import pywt
        if level < 1 or level > pywt.dwtn_max_level(a.shape, wave):
            raise ValueError(f'Image {a.shape} too small for {wave} level {level}')
        coeffs = pywt.wavedec2(a.astype(np.float32), wave, mode='symmetric', level=level)
        coeffs = [coeffs[0]] + [tuple(gain*c for c in detail) for detail in coeffs[1:]]
        x = pywt.waverec2(coeffs, wave, mode='symmetric')[:a.shape[0], :a.shape[1]]
        return np.rint(np.clip(x,0,255)).astype(np.uint8)
    if name == 'homomorphic':
        # Cutoff in cycles/pixel (isotropic spatial frequencies).
        # Reflect padding reduces periodic boundary artifacts.
        # No per-image min-max stretch; retain the specified DC gain.
        lo=float(method['low']); hi=float(method['high']); cutoff=float(method['cutoff']); c=float(method.get('c',1))
        if not (0 < lo <= 1 <= hi and cutoff > 0 and c > 0): raise ValueError('Invalid homomorphic parameters')
        h,w=a.shape; ph=max(1,h//4); pw=max(1,w//4)
        x=np.log1p(np.pad(a.astype(np.float64)/255, ((ph,ph),(pw,pw)),mode='reflect'))
        H,W=x.shape; fy=np.fft.fftfreq(H)*H; fx=np.fft.fftfreq(W)*W
        d2=(fy[:,None]/H)**2+(fx[None,:]/W)**2
        filt=lo+(hi-lo)*(-np.expm1(-c*d2/(cutoff**2)))
        y=np.fft.ifft2(np.fft.fft2(x)*filt).real
        # Retain the specified low-frequency gain, including DC.
        y=y[ph:ph+h,pw:pw+w]
        return np.rint(255*np.clip(np.expm1(np.clip(y,-20,20)),0,1)).astype(np.uint8)
    raise ValueError(name)
