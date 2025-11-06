import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd

a = 2.0
b = 5.0
N_bins = 20
m_burn = 1000
n_samples = 10000
sigma_prop = 0.1
seed = 12345

np.random.seed(seed)

def beta_logpdf(x, a, b):
    """Логарифм щільності Beta(a,b)."""
    if x <= 0 or x >= 1:
        return -np.inf
    return (a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - (
            math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    )


def beta_pdf(x, a, b):
    """Щільність Beta(a,b)."""
    if x <= 0 or x >= 1:
        return 0.0
    B = math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    return (x ** (a - 1)) * ((1 - x) ** (b - 1)) / B


def reflect(x):
    """Відбиття для збереження точки в межах [0,1]."""
    if x < 0:
        x = -x
    if x > 1:
        x = 2 - x
    return min(max(x, 0), 1)


total_iters = m_burn + n_samples
x = np.random.rand()
chain = []
accepted = 0

for it in range(total_iters):
    prop = x + np.random.normal(0, sigma_prop)
    prop = reflect(prop)
    log_alpha = beta_logpdf(prop, a, b) - beta_logpdf(x, a, b)

    if math.log(np.random.rand()) < log_alpha:
        x = prop
        if it >= m_burn:
            accepted += 1

    if it >= m_burn:
        chain.append(x)

accept_rate = accepted / n_samples
chain = np.array(chain)

bins = np.linspace(0, 1, N_bins + 1)
counts, _ = np.histogram(chain, bins=bins)
emp_freq = counts / n_samples  # 1/n ∑ І(X_i ∈ C_j)

true_probs = []
points_per_bin = 200
for j in range(N_bins):
    x0, x1 = bins[j], bins[j + 1]
    xs = np.linspace(x0, x1, points_per_bin)
    ys = np.array([beta_pdf(xx, a, b) for xx in xs])
    integral = np.trapz(ys, xs)
    true_probs.append(integral)
true_probs = np.array(true_probs)

bin_centers = 0.5 * (bins[:-1] + bins[1:])
df = pd.DataFrame({
    "Номер біна": np.arange(1, N_bins + 1),
    "Центр біна": bin_centers,
    "Емпірична частота": emp_freq,
    "Істинна ймовірність": true_probs,
    "Різниця (емпір - істин)": emp_freq - true_probs
})

print("Beta-розподіл", df)

plt.figure(figsize=(8, 4))
width = bins[1] - bins[0]
plt.bar(bin_centers, emp_freq, width=width * 0.9, alpha=0.7, label="Емпірична (МCМС)")
plt.plot(bin_centers, true_probs, "o-", label="Істинна Beta-гістограма", linewidth=1.5)
plt.xlabel("x (центр біна)")
plt.ylabel("Ймовірність у біні")
plt.title(f"Порівняння Beta({a}, {b}) з МСМС-оцінкою (m={m_burn}, n={n_samples})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Коефіцієнт прийняття (acceptance rate): {accept_rate:.3f}")
print(f"Сума емпіричних частот: {emp_freq.sum():.6f}")
print(f"Сума істинних ймовірностей: {true_probs.sum():.6f}")