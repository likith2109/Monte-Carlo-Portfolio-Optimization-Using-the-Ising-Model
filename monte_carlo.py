"""
Monte Carlo Simulation using the Metropolis-Hastings Algorithm and Simulated Annealing.
Searches for the ground state (minimum energy configuration) of the Ising portfolio Hamiltonian.
"""

import numpy as np
from typing import Dict, Tuple, List
from .ising_model import IsingPortfolioModel

class MetropolisMonteCarlo:
    """
    Implements Metropolis Monte Carlo simulation with simulated annealing.
    """
    def __init__(self, model: IsingPortfolioModel, initial_temp: float = 5.0, 
                 cooling_rate: float = 0.999, min_temp: float = 0.001, seed: int = 42):
        self.model = model
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
        self.seed = seed
        np.random.seed(seed)
        
    def run_simulation(self, iterations: int = 10000, sample_interval: int = 10) -> Dict:
        """
        Runs the Metropolis Monte Carlo simulation.
        
        Returns:
            Dictionary containing:
                best_spins: np.ndarray in {-1, +1}^N
                best_binary: np.ndarray in {0, 1}^N
                best_energy: float
                energy_history: List[float]
                temp_history: List[float]
                acceptance_rate_history: List[float]
                step_history: List[int]
        """
        N = self.model.N
        K = self.model.K
        
        # 1. Initialize configuration: start with random K stocks selected
        sigma = -np.ones(N, dtype=int)
        init_selected = np.random.choice(N, size=K, replace=False)
        sigma[init_selected] = 1
        
        # 2. Calculate initial energy
        current_energy = self.model.energy(sigma)
        
        best_sigma = sigma.copy()
        best_energy = current_energy
        
        temp = self.initial_temp
        
        energy_history = []
        temp_history = []
        acceptance_history = []
        step_history = []
        
        accepted_in_window = 0
        window_size = 100
        
        for step in range(1, iterations + 1):
            # 3. Randomly select a stock's spin to flip
            flip_idx = np.random.randint(0, N)
            
            # 4. Calculate change in energy (Delta E)
            delta_E = self.model.delta_energy(sigma, flip_idx)
            
            # 5. Metropolis acceptance probability: P = min(1, exp(-Delta E / T))
            accept = False
            if delta_E < 0:
                accept = True
            else:
                prob = np.exp(-delta_E / max(temp, 1e-8))
                if np.random.rand() < prob:
                    accept = True
                    
            if accept:
                sigma[flip_idx] *= -1
                current_energy += delta_E
                accepted_in_window += 1
                
                # Check for global ground state
                if current_energy < best_energy:
                    best_energy = current_energy
                    best_sigma = sigma.copy()
                    
            # Cool temperature (Simulated Annealing)
            temp = max(self.min_temp, temp * self.cooling_rate)
            
            # Record tracking metrics
            if step % sample_interval == 0 or step == 1:
                energy_history.append(current_energy)
                temp_history.append(temp)
                step_history.append(step)
                
            if step % window_size == 0:
                acceptance_history.append(accepted_in_window / float(window_size))
                accepted_in_window = 0
                
        best_binary = self.model.spins_to_binary(best_sigma)
        
        return {
            'best_spins': best_sigma,
            'best_binary': best_binary,
            'best_energy': best_energy,
            'final_energy': current_energy,
            'energy_history': energy_history,
            'temp_history': temp_history,
            'acceptance_history': acceptance_history,
            'step_history': step_history,
            'selected_count': int(np.sum(best_binary))
        }
