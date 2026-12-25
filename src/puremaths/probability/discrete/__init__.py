"""Discrete distributions, from the Bernoulli trial to sampling without replacement."""

from puremaths.probability.discrete.bernoulli import Bernoulli
from puremaths.probability.discrete.binomial import Binomial
from puremaths.probability.discrete.discrete_uniform import DiscreteUniform
from puremaths.probability.discrete.geometric import Geometric
from puremaths.probability.discrete.hypergeometric import Hypergeometric
from puremaths.probability.discrete.pascal import Pascal
from puremaths.probability.discrete.poisson import Poisson


__all__ = [
    "Bernoulli",
    "Binomial",
    "DiscreteUniform",
    "Geometric",
    "Hypergeometric",
    "Pascal",
    "Poisson",
]
