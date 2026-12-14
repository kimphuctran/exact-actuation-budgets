"""Exact contraction-contract calculations for coupled linear plants.

All statements refer to box state information and diagonal input gains.
Floating point routines reproduce mathematics; they are not certified numerics.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from functools import lru_cache
import numpy as np


@dataclass
class Contract:
    A: np.ndarray
    b: np.ndarray
    X: np.ndarray
    W: np.ndarray
    rho: np.ndarray
    eta: np.ndarray
    rbar: np.ndarray
    gamma: np.ndarray
    U: np.ndarray | None = None

    def __post_init__(self):
        for name in ('A','b','X','W','rho','eta','rbar','gamma'):
            setattr(self,name,np.asarray(getattr(self,name),dtype=float))
        self.n=len(self.b)
        assert self.A.shape==(self.n,self.n)
        assert all(getattr(self,k).shape==(self.n,) for k in ('b','X','W','rho','eta','rbar','gamma'))
        assert all(np.all(np.isfinite(getattr(self,k))) for k in ('A','b','X','W','rho','eta','rbar','gamma'))
        assert np.all(np.diag(self.A)>=self.rho)
        assert np.all((self.rho>=0)&(self.rho<1))
        assert np.all((self.b>0)&(self.gamma>0)&(self.X>0))
        assert np.all((self.W>=0)&(self.eta>=0)&(self.rbar>=0)&(self.rbar<=self.X))
        if self.U is not None:
            self.U=np.asarray(self.U,dtype=float)
            assert self.U.shape==(self.n,) and np.all(self.U>=0)

    @property
    def precision_requirement(self):
        return self.W+np.abs(self.A)@self.rbar-self.rho*self.rbar

    @property
    def row_requirements(self):
        return np.maximum(np.abs(self.A)@self.X-self.rho*self.X+self.W-self.eta,0)/self.b

    def valid_precision(self,tol=1e-12):
        return np.all(self.eta+tol>=self.precision_requirement)

    def interval(self,m,r,apply_caps=True):
        m=np.asarray(m);r=np.asarray(r)
        assert m.shape==(self.n,) and r.shape==(self.n,)
        L,H=m-r,m+r
        ar=np.abs(self.A)@r
        am=self.A@m
        lo=(-am+ar-self.rho*np.abs(L)-self.eta+self.W)/self.b
        hi=(-am-ar+self.rho*np.abs(H)+self.eta-self.W)/self.b
        if apply_caps and self.U is not None:
            lo=np.maximum(lo,-self.U);hi=np.minimum(hi,self.U)
        return lo,hi

    def minimum_magnitudes(self,m,r):
        lo,hi=self.interval(m,r,False)
        return np.maximum.reduce([np.zeros(self.n),lo,-hi])


@lru_cache(maxsize=20)
def branches(n):
    return np.array(list(product((-1.,0.,1.),repeat=n)))


def exact_budget(c: Contract):
    """Finite 3^n branch formula, with a maximising information box."""
    if not c.valid_precision():
        raise ValueError('Uniform common-action feasibility fails before resource allocation')
    if c.U is not None and np.any(c.row_requirements>c.U+1e-12):
        raise ValueError('Individual input cap is insufficient')
    sigma=branches(c.n)
    weight=c.gamma/c.b
    active=np.abs(sigma)
    D=np.abs(c.A)@c.rbar+c.W-c.eta
    M=c.X-c.rbar
    coeff=(sigma*weight)@c.A
    penalty=active*weight*c.rho
    kink=-sigma*c.rbar
    left=-coeff*M-penalty*np.abs(-M+sigma*c.rbar)
    right=coeff*M-penalty*np.abs(M+sigma*c.rbar)
    middle=np.where(np.abs(kink)<=M+1e-14,coeff*kink,-np.inf)
    values=np.stack([left,right,middle],axis=2)
    best=np.argmax(values,axis=2)
    scores=(active*weight)@D+np.max(values,axis=2).sum(axis=1)
    k=int(np.argmax(scores))
    centre=np.where(best[k]==0,-M,np.where(best[k]==1,M,kink[k]))
    p=c.minimum_magnitudes(centre,c.rbar)
    return {'budget':float(scores[k]),'centre':centre,'radius':c.rbar.copy(),
            'branch':sigma[k].copy(),'magnitudes':p,
            'witness_budget':float(c.gamma@p),'branches':len(sigma)}


def vertex_budget(c: Contract):
    """Independent geometric enumeration of the centre sign cells."""
    M=c.X-c.rbar
    candidates=[]
    for j in range(c.n):
        vals=[-M[j],M[j]]
        vals += [s*c.rbar[j] for s in (-1,1) if c.rbar[j]<=M[j]+1e-14]
        candidates.append(sorted(set(vals)))
    grid=np.array(list(product(*candidates)))
    ar=np.abs(c.A)@c.rbar;am=grid@c.A.T
    lo=(-am+ar-c.rho*np.abs(grid-c.rbar)-c.eta+c.W)/c.b
    hi=(-am-ar+c.rho*np.abs(grid+c.rbar)+c.eta-c.W)/c.b
    p=np.maximum.reduce([np.zeros_like(lo),lo,-hi])
    val=p@c.gamma
    k=int(np.argmax(val))
    return float(val[k]),grid[k],len(grid)


def project(v,lo,hi,gamma,budget,iterations=32):
    """Fixed-iteration feasible-upper-endpoint weighted-L1 box projection."""
    v=np.asarray(v,dtype=float)
    if not np.all(np.isfinite(v)):
        v=np.zeros_like(v)
    if np.any(lo>hi+1e-11):raise ValueError('Empty contraction interval')
    fallback=np.clip(np.zeros_like(v),lo,hi)
    if gamma@np.abs(fallback)>budget+1e-10:raise ValueError('Insufficient shared budget')
    def candidate(lam):
        return np.clip(np.sign(v)*np.maximum(abs(v)-lam*gamma,0),lo,hi)
    u=candidate(0.)
    if gamma@abs(u)<=budget:return u
    low,high=0.,float(np.max(abs(v)/gamma)+1.)
    for _ in range(iterations):
        mid=(low+high)/2
        if gamma@abs(candidate(mid))>budget:low=mid
        else:high=mid
    return candidate(high)


def serialise(c):
    return {k:(None if getattr(c,k) is None else getattr(c,k).tolist())
            for k in ('A','b','X','W','rho','eta','rbar','gamma','U')}


def random_contract(rng,n,kind='signed'):
    off=rng.uniform(.03,.25,(n,n))/max(1,n-1)
    np.fill_diagonal(off,0)
    if kind=='signed':
        off*=rng.choice([-1,1],(n,n))
    elif kind=='balanced':
        s=rng.choice([-1,1],n);off*=s[:,None]*s[None,:]
    A=off+np.diag(rng.uniform(1.02,1.20,n))
    b=rng.uniform(.2,.6,n);X=np.ones(n);W=rng.uniform(.002,.01,n)
    rho=rng.uniform(.65,.85,n);rbar=rng.uniform(.015,.10,n)
    eta=W+np.abs(A)@rbar-rho*rbar+rng.uniform(.005,.02,n)
    assert np.all(eta<(1-rho)*X)
    U=1.05*np.maximum(np.abs(A)@X-rho*X+W-eta,0)/b
    return Contract(A,b,X,W,rho,eta,rbar,rng.uniform(.5,1.5,n),U)
