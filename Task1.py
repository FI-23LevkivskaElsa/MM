import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)
n = 1000000

#Пропозиція нового стану (випадковий крок ±1)
def propose(current):
    if current == 1:
        return 2 if np.random.rand() < 0.5 else 1
    return current + (1 if np.random.rand() < 0.5 else -1)

#Ненормалізована цільова функція π(i)
def unnorm_pi(i):
    return i ** (-1.5) / 0.01

samples = np.empty(n, dtype=np.int32)
state = 1
accepted = 0

#Алгоритм Метрополіса–Гастінгса
for t in range(n):
    proposal = propose(state)
    alpha = unnorm_pi(proposal) / unnorm_pi(state)
    if np.random.rand() < min(1.0, alpha):
        state = proposal
        accepted += 1
    samples[t] = state

accept_rate = accepted / n

M = 1000000
arr = np.arange(1, M + 1, dtype=np.float64)
zeta_approx = np.sum(arr ** (-1.5))

#Порівняння зі "справжнім" розподілом
K = 200
indices = np.arange(1, K + 1)
pi_true = indices ** (-1.5) / zeta_approx

counts = np.bincount(samples)
counts = np.pad(counts, (0, max(0, K + 1 - counts.size)), constant_values=0)
pi_empirical = counts[1:K + 1] / n

#Обчислення похибок
L1_error = np.sum(np.abs(pi_empirical - pi_true))
max_abs_error = np.max(np.abs(pi_empirical - pi_true))

print(f"Кількість ітерацій n = {n}")
print(f"Частка прийняття (acceptance rate): {accept_rate:.4f}")
print(f"Наближене значення ζ(3/2) (M = {M}): {zeta_approx:.6f}")
print(f"L1-помилка на інтервалі i = 1..{K}: {L1_error:.6e}")
print(f"Максимальна абсолютна помилка: {max_abs_error:.6e}")

plt.figure(figsize=(8, 4))
plt.plot(indices, pi_true, label='істинна π (наближено)')
plt.plot(indices, pi_empirical, label='емпірична (вибірки MH)')
plt.xlabel('i')
plt.ylabel('Ймовірність')
plt.title('Порівняння емпіричного та істинного розподілу (i = 1..200)')
plt.legend()
plt.tight_layout()
plt.show()
