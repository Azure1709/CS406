"""Pre-registered validation-only candidate grids and deterministic selection."""
from itertools import product

VARIANTS = dict(M0='raw', M1='he', M2='clahe', M3='gamma', M4='wavelet', M5='homomorphic', M6='combination')
COMBINATIONS = [('M2','M3'),('M2','M4'),('M5','M2'),('M5','M3'),('M5','M4')]

def grids(profile):
    if profile not in ('full','quick'): raise ValueError(profile)
    full=profile=='full'
    return {
        'M0': [[dict(name='raw')]],
        'M1': [[dict(name='he')]],
        'M2': [[dict(name='clahe',clip=c,tile=t)] for c,t in product([1.,2.,3.,4.] if full else [2.], [4,8,16] if full else [8])],
        'M3': [[dict(name='gamma',gamma=g)] for g in ([.5,.7,.9,1.1,1.3,1.5] if full else [.7,1.3])],
        'M4': [[dict(name='wavelet',family=f,level=l,gain=g)] for f,l,g in product(['haar','db2','db4'] if full else ['haar'],[1,2] if full else [1],[.8,1.2,1.5,2.] if full else [1.2])],
        'M5': [[dict(name='homomorphic',low=l,high=h,cutoff=d,c=1.)] for l,h,d in product([.6,.8] if full else [.8],[1.2,1.5] if full else [1.2],[.03,.06,.12] if full else [.06])],
    }

def combinations(winners):
    return [(list(pair), winners[pair[0]]+winners[pair[1]]) for pair in COMBINATIONS]
