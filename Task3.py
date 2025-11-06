import numpy as np
import matplotlib.pyplot as plt

L = 50              # розмір ґратки
J = 1.0             # константа зв’язку
h = 0.0             # зовнішнє поле
T = 100_000         # кількість кроків МСМС
betas = [0.1, 0.4, 0.8, 1.0, 1.5]  # різні значення β

def energy_change(lattice, i, j, J=1.0, h=0.0):
    """Обчислює зміну енергії при перевороті спіну lattice[i,j]."""
    L = lattice.shape[0]
    s = lattice[i, j]
    neighbors = lattice[(i+1)%L, j] + lattice[(i-1)%L, j] + lattice[i, (j+1)%L] + lattice[i, (j-1)%L]
    dE = 2 * s * (J * neighbors + h)
    return dE

def metropolis_ising(L=20, beta=0.5, T=10_000, J=1.0, h=0.0):
    """Виконує алгоритм Метрополіса для моделі Ізінга."""
    lattice = np.random.choice([-1, 1], size=(L, L))
    magnetizations = []

    for step in range(T):
        #вибір випадкового вузла
        i, j = np.random.randint(0, L, 2)
        dE = energy_change(lattice, i, j, J, h)
        #рішення прийняти переворот
        if dE <= 0 or np.random.rand() < np.exp(-beta * dE):
            lattice[i, j] *= -1
        #зберігаємо магнітизацію (усереднену)
        if step % 100 == 0:
            magnetizations.append(np.mean(lattice))
    return lattice, np.array(magnetizations)

results = {}
for beta in betas:
    lattice_final, mags = metropolis_ising(L=L, beta=beta, T=T)
    results[beta] = (lattice_final, mags)
    print(f"β={beta}: середня магнітизація = {np.mean(mags):.3f}")

fig, axes = plt.subplots(1, len(betas), figsize=(15, 3))
for ax, beta in zip(axes, betas):
    ax.imshow(results[beta][0], cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_title(f"β={beta}")
    ax.axis('off')
plt.suptitle("Стан ґратки Ізінга після T=10⁵ кроків")
plt.show()

plt.figure(figsize=(8, 5))
for beta in betas:
    plt.plot(results[beta][1], label=f"β={beta}")
plt.xlabel("Monte Carlo крок / 100")
plt.ylabel("Середня магнітизація")
plt.title("Еволюція магнітизації при різних β")
plt.legend()
plt.grid(True)
plt.show()
