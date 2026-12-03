"""Improved multivariable symbolic regression with Gene Expression Programming."""
import random
import numpy as np

# --- Problem definition ---
def target_function(x0, x1):
    return 2.0 * x0 + x1**2

# --- GEP configuration ---
FUNCTIONS = {'+': np.add, '-': np.subtract, '*': np.multiply}
TERMINALS = ['x0', 'x1', '1', '2']
HEAD_LEN = 5
GENE_LEN = 2 * HEAD_LEN + 1      # head + tail (tail = head + 1)
NUM_GENES = 2                    # genes are linked by addition
POP_SIZE = 100
GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.7
TRANSPOSITION_RATE = 0.1
TOURNAMENT_SIZE = 3
TOLERANCE = 1e-10                # training MSE treated as an exact fit

def random_symbol(i):
    if i % GENE_LEN < HEAD_LEN:
        return random.choice(list(FUNCTIONS) + TERMINALS)
    return random.choice(TERMINALS)

def random_chromosome():
    return [random_symbol(i) for i in range(GENE_LEN * NUM_GENES)]

# --- Decoding ---
def decode(gene):
    """Breadth-first (Karva) decoding into nested tuples or a terminal string."""
    children, nxt, i = {}, 1, 0
    while i < nxt:
        if gene[i] in FUNCTIONS:
            children[i] = (nxt, nxt + 1)
            nxt += 2
        i += 1
    def build(n):
        if n not in children:
            return gene[n]
        left, right = children[n]
        return (gene[n], build(left), build(right))
    return build(0)

def trees(chrom):
    return [decode(chrom[i:i + GENE_LEN]) for i in range(0, len(chrom), GENE_LEN)]

def evaluate_tree(tree, X):
    if isinstance(tree, tuple):
        op, a, b = tree
        return FUNCTIONS[op](evaluate_tree(a, X), evaluate_tree(b, X))
    if tree in ('x0', 'x1'):
        return X[:, int(tree[1])]
    return np.full(len(X), float(tree))

def predict(chrom, X):
    return sum(evaluate_tree(t, X) for t in trees(chrom))

def mse(chrom, X, y):
    return float(np.mean((predict(chrom, X) - y) ** 2))

def to_text(tree):
    if isinstance(tree, tuple):
        return f"({to_text(tree[1])} {tree[0]} {to_text(tree[2])})"
    return tree

def formula(chrom):
    return " + ".join(to_text(t) for t in trees(chrom))

# --- Genetic operators ---
def select(population, errors):
    picks = random.sample(range(len(population)), TOURNAMENT_SIZE)
    return population[min(picks, key=lambda i: errors[i])]

def mutate(chrom):
    return [random_symbol(i) if random.random() < MUTATION_RATE else s
            for i, s in enumerate(chrom)]

def crossover(a, b):
    """One-point, two-point or whole-gene recombination."""
    kind = random.choice(['one', 'two', 'gene'])
    if kind == 'gene':
        i = random.randrange(NUM_GENES) * GENE_LEN
        j = i + GENE_LEN
    else:
        i, j = sorted(random.sample(range(len(a)), 2))
        if kind == 'one':
            j = len(a)
    return a[:i] + b[i:j] + a[j:], b[:i] + a[i:j] + b[j:]

def transpose(chrom):
    """IS transposition (insert into head) or RIS (move a function to the root)."""
    c = list(chrom)
    start = random.randrange(NUM_GENES) * GENE_LEN
    head = c[start:start + HEAD_LEN]
    length = random.randint(1, 3)
    if random.random() < 0.5:                     # IS
        src = random.randrange(len(c) - length)
        at = random.randint(1, HEAD_LEN - 1)
    else:                                         # RIS
        roots = [i for i in range(start, start + HEAD_LEN) if c[i] in FUNCTIONS]
        if not roots:
            return c
        src, at = random.choice(roots), 0
    segment = c[src:min(src + length, start + HEAD_LEN) if at == 0 else src + length]
    c[start:start + HEAD_LEN] = (head[:at] + segment + head[at:])[:HEAD_LEN]
    return c

# --- Evolution ---
def evolve(X, y, verbose=False):
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best, best_error = None, float('inf')
    for gen in range(GENERATIONS):
        errors = [mse(c, X, y) for c in population]
        i = int(np.argmin(errors))
        if errors[i] < best_error:
            best, best_error = population[i], errors[i]
        done = best_error < TOLERANCE
        if verbose and (gen % 10 == 0 or done):
            print(f"Generation {gen:02d} | Train MSE: {best_error:.6f} | {formula(best)}")
        if done:
            break
        next_population = [best]                  # elitism
        while len(next_population) < POP_SIZE:
            a, b = select(population, errors), select(population, errors)
            if random.random() < CROSSOVER_RATE:
                a, b = crossover(a, b)
            for child in (a, b):
                child = mutate(child)
                if random.random() < TRANSPOSITION_RATE:
                    child = transpose(child)
                next_population.append(child)
        population = next_population[:POP_SIZE]
    return best, best_error, gen

def make_data(seed=42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-5, 5, (100, 2))
    X_test = rng.uniform(-8, 8, (100, 2))         # unseen, wider range
    return X, target_function(*X.T), X_test, target_function(*X_test.T)

def main(seed=42):
    random.seed(seed)
    X, y, X_test, y_test = make_data()
    best, error, _ = evolve(X, y, verbose=True)

    A = np.column_stack([np.ones(len(X)), X])
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    A_test = np.column_stack([np.ones(len(X_test)), X_test])

    print("\nTarget : 2*x0 + x1^2")
    print("Evolved:", formula(best))
    print(f"\n{'Method':20s}{'train MSE':>12s}{'test MSE':>12s}")
    print(f"{'GEP':20s}{error:12.4f}{mse(best, X_test, y_test):12.4f}")
    print(f"{'Linear regression':20s}{np.mean((A @ w - y)**2):12.4f}"
          f"{np.mean((A_test @ w - y_test)**2):12.4f}")

if __name__ == "__main__":
    main()