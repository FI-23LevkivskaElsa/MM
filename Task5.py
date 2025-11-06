import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

y = 3.0            #спостережене значення
sigma2 = 1.0       #дисперсія похибки спостереження
tau2 = 4.0         #апріорна дисперсія θ
prior_mean = 0.0   #апріорне математичне сподівання

#Теоретичні значення апостеріору (для перевірки)
post_var = 1.0 / (1.0 / sigma2 + 1.0 / tau2)     #0.8
post_mean = (y / sigma2 + prior_mean / tau2) * post_var  #2.4

d_values = [0.01, 1.0, 100.0]   #дисперсії пропозиції (впливають на розмір кроку)
n_iters = 10000                 #кількість ітерацій
burn_in = 1000                  #довжина "розігріву" (початкові відкидаємо)
start_theta = 0.0               #початкове значення
np.random.seed(42)              #фіксуємо генератор для відтворюваності

def log_posterior(theta):
    """
    Обчислює log(p(θ | y)) до нормувального коефіцієнта.
    Формула:
        log p(θ | y) ∝ -0.5*((y - θ)^2 / σ²) - 0.5*((θ - 0)^2 / τ²)
    """
    return -0.5 * (y - theta)**2 / sigma2 - 0.5 * (theta - prior_mean)**2 / tau2

def metropolis(d, n_iters=n_iters, start=start_theta):
    """
    Реалізація алгоритму Метрополіса для вибірки з апостеріорного розподілу.

    Параметри:
      d — дисперсія пропозиції (чим більша, тим більші кроки, але менше прийняття)
      n_iters — кількість ітерацій
      start — початкове значення θ₀
    """
    theta = start
    samples = np.empty(n_iters)
    accepted = 0
    proposal_sd = math.sqrt(d)  #стандартне відхилення пропозиції

    for i in range(n_iters):
        #Пропонуємо нове значення
        proposal = theta + np.random.normal(0, proposal_sd)

        #Обчислюємо log-імовірність прийняття
        log_alpha = log_posterior(proposal) - log_posterior(theta)

        #Приймаємо або відкидаємо пропозицію
        if log_alpha >= 0 or math.log(np.random.rand()) < log_alpha:
            theta = proposal
            accepted += 1

        samples[i] = theta

    acceptance_rate = accepted / n_iters
    return samples, acceptance_rate

def effective_sample_size(samples):
    """
    Груба оцінка ефективної кількості незалежних спостережень (ESS)
    через автокореляційну функцію.
    """
    x = np.asarray(samples)
    n = len(x)
    x = x - np.mean(x)
    var = np.var(x)
    acf_full = np.correlate(x, x, mode='full')
    acf = acf_full[n-1:] / (var * n)

    tau = 1.0
    for k in range(1, len(acf)):
        if acf[k] <= 0:
            break
        tau += 2.0 * acf[k]
    ess = max(1.0, n / tau)
    return ess

results = {}
for d in d_values:
    samples, acc_rate = metropolis(d)
    results[d] = {"samples": samples, "accept_rate": acc_rate}
    print(f"✅ d={d}, коеф. прийняття = {acc_rate:.3f}")

summary = []
for d in d_values:
    s = results[d]["samples"][burn_in:]  #відкидаємо початок
    emp_mean = np.mean(s)
    emp_var = np.var(s, ddof=1)
    ess = effective_sample_size(s)
    summary.append({
        "d": d,
        "Мат. сподівання": emp_mean,
        "Дисперсія": emp_var
    })

df = pd.DataFrame(summary)
print("\nПідсумкова таблиця після burn-in:")
print(df.to_string(index=False))
print(f"\nТеоретично: M(θ|y=3) = {post_mean:.3f}, D(θ|y=3) = {post_var:.3f}")

for d in d_values:
    plt.figure(figsize=(10, 3))
    plt.plot(results[d]["samples"], lw=0.6)
    plt.title(f"Траєкторія θ (d={d}, коеф. прийняття={results[d]['accept_rate']:.3f})")
    plt.xlabel("Ітерація")
    plt.ylabel("θ")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

x_vals = np.linspace(post_mean - 4*math.sqrt(post_var),
                     post_mean + 4*math.sqrt(post_var), 400)
true_pdf = norm.pdf(x_vals, loc=post_mean, scale=math.sqrt(post_var))

for d in d_values:
    s = results[d]["samples"][burn_in:]
    plt.figure(figsize=(6, 4))
    plt.hist(s, bins=50, density=True, alpha=0.6, color='orange', label='MCMC')
    plt.plot(x_vals, true_pdf, 'b--', lw=2, label='Теоретичний N(2.4, 0.8)')
    plt.title(f"Розподіл вибірки (d={d}) vs теоретичний")
    plt.xlabel("θ")
    plt.ylabel("Щільність")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(9, 4))
colors = {0.01: 'C0', 1.0: 'C1', 100.0: 'C2'}
for d in d_values:
    plt.plot(results[d]["samples"][:200], label=f"d={d}", color=colors[d])
plt.xlabel("Ітерація (перші 200)")
plt.ylabel("θ")
plt.title("Порівняння траєкторій θₙ при різних d")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()