from itertools import product

import chaospy as cp
import numpy as np
from easyvvuq.analysis.sc_analysis import SCAnalysis, lagrange_poly


class DiscreteSCAnalysis(SCAnalysis):
    """SCAnalysis subclass that integrates DiscreteUniform parameters over their full discrete support."""

    def SC2PCE(self, samples, qoi, verbose=True, **kwargs):
        pce_coefs = {}
        l_norm = kwargs.get("l_norm", self.l_norm)
        xi_d = kwargs.get("xi_d", self.xi_d)

        for l in l_norm:
            l_key = tuple(l)
            if l_key in self.pce_coefs[qoi]:
                pce_coefs[l_key] = self.pce_coefs[qoi][l_key]
                continue

            pce_coefs[l_key] = {}
            x_1d = [self.xi_1d[n][l[n]] for n in range(self.N)]
            x_l = np.array(list(product(*x_1d)))
            k_norm = list(product(*[np.arange(1, l[n] + 1) for n in range(self.N)]))

            for k in k_norm:
                phi_k = [
                    cp.expansion.stieltjes(
                        k[n] - 1,
                        dist=self.sampler.params_distribution[n],
                        normed=True,
                    )[-1]
                    for n in range(self.N)
                ]
                orders = [(k[n] - 1) + (self.xi_1d[n][l[n]].size - 1) for n in range(self.N)]
                cross_prod = []

                for n in range(self.N):
                    dist = self.sampler.params_distribution[n]
                    if isinstance(dist, cp.DiscreteUniform):
                        low = int(np.ceil(np.asarray(dist.lower).item()))
                        high = int(np.floor(np.asarray(dist.upper).item()))
                        xi = np.arange(low, high + 1)
                        wi = np.full(xi.size, 1.0 / xi.size)
                    else:
                        n_quad_points = int(np.ceil((orders[n] + 1) / 2))
                        xi_q, wi = cp.generate_quadrature(n_quad_points - 1, dist, rule="G")
                        xi = xi_q[0]

                    phi_vals = phi_k[n](xi)
                    if isinstance(dist, cp.DiscreteUniform):
                        norm = float(np.sqrt(np.sum((phi_vals ** 2) * wi)))
                        if norm > 0:
                            phi_vals = phi_vals / norm

                    n_lagrange = int(self.xi_1d[n][l[n]].size)
                    v_coefs_n = [
                        np.sum(
                            np.array([lagrange_poly(xi[i], self.xi_1d[n][l[n]], j) for i in range(xi.size)])
                            * phi_vals
                            * wi
                        )
                        for j in range(n_lagrange)
                    ]
                    cross_prod.append(v_coefs_n)

                integrals = np.array(list(product(*cross_prod)))
                v_prod = np.prod(integrals, axis=1).reshape([-1, 1])
                f_k = np.array([samples[np.where((x == xi_d).all(axis=1))[0][0]] for x in x_l])
                pce_coefs[l_key][tuple(k)] = np.sum(f_k * v_prod, axis=0).T

        return pce_coefs
