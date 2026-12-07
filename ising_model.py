"""
Ising Model Hamiltonian Formulation for Portfolio Optimization.
Maps Markowitz mean-variance optimization with cardinality constraints into an Ising spin glass Hamiltonian.
"""

import numpy as np
from typing import Tuple, Dict

class IsingPortfolioModel:
    """
    Constructs and evaluates the Ising Hamiltonian for a universe of N assets.
    
    Variables:
        sigma_i in {-1, +1} (Ising spins)
        s_i = (sigma_i + 1) / 2 in {0, 1} (binary inclusion variables)
    """
    def __init__(self, expected_returns: np.ndarray, cov_matrix: np.ndarray, 
                 risk_aversion: float = 1.0, cardinality: int = 10, penalty_gamma: float = 2.0):
        """
        Parameters:
            expected_returns: array of length N (annualized expected returns mu_i)
            cov_matrix: N x N array (annualized covariance matrix Sigma_ij)
            risk_aversion: lambda, weighting the penalty on portfolio variance
            cardinality: K, target number of assets to select in the portfolio
            penalty_gamma: gamma, penalty weight for deviating from target cardinality K
        """
        self.mu = np.array(expected_returns)
        self.cov = np.array(cov_matrix)
        self.N = len(self.mu)
        self.lmbda = risk_aversion
        self.K = cardinality
        self.gamma = penalty_gamma
        
        # Build coupling matrix J and local magnetic field h
        self.J, self.h, self.offset = self._construct_ising_parameters()
        
    def _construct_ising_parameters(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Derives Ising couplings J_ij and magnetic field h_i from financial parameters.
        H(sigma) = - sum_i h_i * sigma_i + sum_{i < j} J_ij * sigma_i * sigma_j + E_0
        """
        N = self.N
        # J_ij = (lambda / 4) * Sigma_ij + (gamma / 2)
        # Note: symmetric interaction for i != j
        J = (self.lmbda / 4.0) * self.cov + (self.gamma / 2.0)
        np.fill_diagonal(J, 0.0) # diagonal is absorbed into constant/h
        
        # h_i = mu_i / 2 - (lambda / 4) * sum_j(Sigma_ij) - gamma * (N/2 - K)
        row_sum_cov = np.sum(self.cov, axis=1)
        h = (self.mu / 2.0) - (self.lmbda / 4.0) * row_sum_cov - self.gamma * (N / 2.0 - self.K)
        
        # Offset constant E_0
        diag_cov = np.diag(self.cov)
        offset = (
            - 0.5 * np.sum(self.mu)
            + (self.lmbda / 8.0) * (np.sum(self.cov) + np.sum(diag_cov))
            + self.gamma * ( (N / 4.0) + (N / 2.0 - self.K)**2 )
        )
        return J, h, float(offset)
        
    def energy(self, sigma: np.ndarray) -> float:
        """
        Computes the total Ising energy for a given spin configuration sigma in {-1, +1}^N.
        """
        linear = -np.dot(self.h, sigma)
        # Interaction: sum_{i < j} J_ij * sigma_i * sigma_j = 0.5 * sigma^T * J * sigma (since J is symmetric and diag(J)=0)
        interaction = 0.5 * np.dot(sigma, np.dot(self.J, sigma))
        return float(linear + interaction + self.offset)
        
    def delta_energy(self, sigma: np.ndarray, flip_idx: int) -> float:
        """
        Calculates the change in energy Delta E when flipping spin at flip_idx (sigma_k -> -sigma_k).
        O(N) computation instead of O(N^2) for ultra-fast Monte Carlo steps.
        
        Delta E = E(sigma_new) - E(sigma_old)
               = 2 * sigma_k * (h_k - sum_{j != k} J_kj * sigma_j)
        """
        sigma_k = sigma[flip_idx]
        interaction_term = np.dot(self.J[flip_idx], sigma) # J[flip_idx, flip_idx] is 0
        delta_E = 2.0 * sigma_k * (self.h[flip_idx] - interaction_term)
        return float(delta_E)
        
    def binary_to_spins(self, s: np.ndarray) -> np.ndarray:
        """Converts binary inclusion s in {0, 1} to Ising spins sigma in {-1, +1}."""
        return 2 * s - 1
        
    def spins_to_binary(self, sigma: np.ndarray) -> np.ndarray:
        """Converts Ising spins sigma in {-1, +1} to binary inclusion s in {0, 1}."""
        return ((sigma + 1) // 2).astype(int)

    def qubo_energy(self, s: np.ndarray) -> float:
        """
        Computes the direct financial QUBO energy for validation:
        E(s) = - mu^T s + (lambda / 2) * s^T Sigma s + gamma * (sum(s) - K)^2
        """
        ret_term = -np.dot(self.mu, s)
        risk_term = 0.5 * self.lmbda * np.dot(s, np.dot(self.cov, s))
        penalty_term = self.gamma * (np.sum(s) - self.K)**2
        return float(ret_term + risk_term + penalty_term)
