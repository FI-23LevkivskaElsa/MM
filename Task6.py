import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
rho = 0.8
mean = np.array([0.0, 0.0])
cov = np.array([[1, rho], [rho, 1]])
n_samples = 2000
proposal_sd = 0.5

inv_cov = np.linalg.inv(cov)
det_cov = np.linalg.det(cov)
def log_pdf(x):
    """Логарифм щільності двовимірного нормального N(0, Σ)."""
    diff = x - mean
    return -0.5 * diff @ inv_cov @ diff - 0.5 * np.log((2 * np.pi)**2 * det_cov)

samples = np.zeros((n_samples, 2))
x_curr = np.array([0.0, 0.0])
accepted = 0

for i in range(1, n_samples):
    proposal = x_curr + np.random.normal(0, proposal_sd, size=2)
    log_alpha = log_pdf(proposal) - log_pdf(x_curr)

    if np.log(np.random.rand()) < log_alpha:
        x_curr = proposal
        accepted += 1

    samples[i] = x_curr

accept_rate = accepted / n_samples

x, y = samples[:, 0], samples[:, 1]

plt.figure(figsize=(5, 5))
plt.scatter(x, y, alpha=0.5, s=15)
plt.title(f"Діаграма розсіяння (МСМС, ρ={rho})")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.axis('equal')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.hist(x, bins=30, alpha=0.7, label="X")
plt.hist(y, bins=30, alpha=0.7, label="Y")
plt.title("Гістограми вибірок X та Y (МСМС)")
plt.xlabel("Значення")
plt.ylabel("Частота")
plt.legend()
plt.tight_layout()
plt.show()