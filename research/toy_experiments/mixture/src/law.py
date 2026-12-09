"""Exact forward observation law and Bayes features (balanced sign encoded +/-1)."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, ndtr, entr


@dataclass
class Law:
    m2: float
    tau2: float

    def params(self, a):
        return np.sqrt(a * self.m2), 1 - a + a * self.tau2

    def component(self, y, a, b):
        u, v = self.params(a)
        return np.exp(-((y-b*u)**2)/(2*v)) / np.sqrt(2*np.pi*v)

    def pdf(self, y, a):
        return (self.component(y,a,-1) + self.component(y,a,1))/2

    def gain(self, a, h):
        u, v = self.params(a)
        return 0.5 - (ndtr((-h-u)/np.sqrt(v)) + ndtr((-h+u)/np.sqrt(v)))/2

    def probability(self, y, a):
        u, v = self.params(a)
        return expit(2*u*y/v)

    def score(self, y, a):
        u, v = self.params(a)
        return (u*np.tanh(u*y/v)-y)/v

    def clean(self, y, a):
        u, v = self.params(a)
        return (np.sqrt(a)*self.tau2*y + (1-a)*np.sqrt(self.m2)*np.tanh(u*y/v))/v

    def sign_probability(self, y, a):
        if a == 1:
            return float(y > 0)
        u, v = self.params(a)
        p = self.probability(y,a)
        slope = np.sqrt(a)*self.tau2/v
        offset = np.sqrt(self.m2)*(1-a)/v
        sd = np.sqrt(self.tau2*(1-a)/v)
        return p*ndtr((slope*y+offset)/sd)+(1-p)*ndtr((slope*y-offset)/sd)

    def features(self, a):
        def expectation(fn):
            return 2*quad(lambda y: self.pdf(y,a)*fn(y),0,np.inf,epsabs=2e-11)[0]
        p = lambda y: self.probability(y,a)
        entropy = expectation(lambda y: entr(p(y))+entr(1-p(y)))
        return dict(entropy=entropy if self.m2 else np.nan,
                    component_R=expectation(lambda y:(2*p(y)-1)**2) if self.m2 else np.nan,
                    sign_R=expectation(lambda y:(2*self.sign_probability(y,a)-1)**2))

