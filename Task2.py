import numpy as np
import math
import random
import string

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
path_to_corpus_file = "harry_large.txt"
path_to_test_file = "harry_test.txt"
n_iters = 200000
seed = 42

random.seed(seed)
np.random.seed(seed)

def preprocess_text(s):
    """Перетворює текст у великі літери, відкидає все, крім A-Z."""
    s = s.upper()
    allowed = set(ALPHABET)
    return ''.join(ch for ch in s if ch in allowed)


def build_bigram_count_matrix(text):
    """Повертає матрицю кількостей біграм 26x26 (у порядку ALPHABET)."""
    idx = {ch: i for i, ch in enumerate(ALPHABET)}
    counts = np.zeros((26, 26), dtype=np.int64)
    for a, b in zip(text[:-1], text[1:]):
        if a in idx and b in idx:
            counts[idx[a], idx[b]] += 1
    return counts


def print_bigram_matrix(counts):
    """Друкує матрицю біграм з підписами рядків і стовпців."""
    header = "     " + " ".join(f"{ch:>5}" for ch in ALPHABET)
    print(header)
    print("    " + "-" * (6 * len(ALPHABET)))
    for i, row_ch in enumerate(ALPHABET):
        row_values = " ".join(f"{counts[i, j]:>5}" for j in range(26))
        print(f"{row_ch} | {row_values}")


def random_key():
    """Випадкова перестановка: cipher_letter -> plain_letter."""
    perm = list(ALPHABET)
    random.shuffle(perm)
    return dict(zip(ALPHABET, perm))


def apply_key(ciphertext, key):
    """Декодування ciphertext за допомогою key (cipher->plain)."""
    return ''.join(key.get(ch, ch) for ch in ciphertext)


def encrypt_with_random_key(plaintext):
    """Шифрує plaintext випадковою підстановкою."""
    letters = list(ALPHABET)
    perm = letters.copy()
    random.shuffle(perm)
    plain2cipher = dict(zip(ALPHABET, perm))
    cipher2plain = dict(zip(perm, ALPHABET))
    ciphertext = ''.join(plain2cipher.get(ch, ch) for ch in plaintext)
    return ciphertext, cipher2plain


def log_likelihood(decoded, log_bigram):
    """Лог-правдоподібність decoded за біграмами (логарифми)."""
    idx = {ch: i for i, ch in enumerate(ALPHABET)}
    total = 0.0
    for a, b in zip(decoded[:-1], decoded[1:]):
        total += log_bigram[idx[a], idx[b]]
    return total


def propose_swap(key):
    """Пропозиція: поміняти місцями два символи у ключі."""
    new_key = key.copy()
    a, b = random.sample(ALPHABET, 2)
    new_key[a], new_key[b] = new_key[b], new_key[a]
    return new_key


def mcmc_decrypt(ciphertext, log_bigram, n_iters=100000, verbose=False, true_plain=None):
    """Metropolis-Hastings для дешифрування без рестартів."""
    current_key = random_key()
    current_decoded = apply_key(ciphertext, current_key)
    current_score = log_likelihood(current_decoded, log_bigram)

    best_key = current_key.copy()
    best_score = current_score
    best_decoded = current_decoded

    for it in range(1, n_iters + 1):
        proposal_key = propose_swap(current_key)
        proposal_decoded = apply_key(ciphertext, proposal_key)
        proposal_score = log_likelihood(proposal_decoded, log_bigram)
        delta = proposal_score - current_score

        if delta >= 0 or math.log(random.random()) < delta:
            current_key = proposal_key
            current_score = proposal_score
            current_decoded = proposal_decoded

        if current_score > best_score:
            best_score = current_score
            best_key = current_key.copy()
            best_decoded = current_decoded

        if verbose and it % 50000 == 0:
            print(f"Ітерація {it}/{n_iters}: найкращий результат ={best_score:.2f}")

        if true_plain is not None and current_decoded == true_plain:
            print(f"Розшифровано на ітерації {it}")
            break

    return best_decoded, best_key, best_score

def main():
    with open(path_to_corpus_file, "r", encoding="utf-8") as f:
        corpus_raw = f.read()
    corpus = preprocess_text(corpus_raw)
    print(f"Довжина корпусу: {len(corpus)} символів\n")

    # Матриця кількостей біграм
    bigram_counts = build_bigram_count_matrix(corpus)
    print("=== Матриця кількостей біграм (A–Z × A–Z) ===")
    print_bigram_matrix(bigram_counts)
    print("--------------------------------------------------\n")

    alpha = 0.5
    smoothed = bigram_counts + alpha
    log_bigram = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))

    with open(path_to_test_file, "r", encoding="utf-8") as f:
        test_raw = f.read()
    test_plain = preprocess_text(test_raw)
    print(f"Тестовий текст довжиною {len(test_plain)}\n")

    ciphertext, true_cipher2plain = encrypt_with_random_key(test_plain)
    print("Оригінал тексту:", test_plain)
    print("Зашифрований текст:", ciphertext)
    print("--------------------------------------------------")

    best_decoded, best_key, best_score = mcmc_decrypt(
        ciphertext,
        log_bigram,
        n_iters=n_iters,
        verbose=True,
        true_plain=test_plain
    )

    print("\n=== Результат дешифрування ===")
    print("Розшифрований текст:")
    print(best_decoded)
    print("Ключ:", list(best_key.items()))


if __name__ == "__main__":
    main()