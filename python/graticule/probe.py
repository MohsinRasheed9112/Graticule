"""Shared single-hidden-layer ListNet probe. Inputs come from the native candidate generator."""
import numpy as np


def groups(path):
    with open(path) as file:
        x, y = [], []
        for line in file:
            fields = line.split()
            if fields[0] == "F":
                y.append(float(fields[1]))
                x.append(list(map(float, fields[2:])))
            if fields[0] == "O":
                yield np.asarray(x), np.asarray([*y, float(fields[1])])
                x, y = [], []


def leaf_ratios(path):
    with open(path) as file:
        for line in file:
            if line.startswith("T\t"):
                yield float(line.split()[1])


def fit(examples, seed, width=32, epochs=12):
    if not examples:
        raise ValueError("probe requires labeled examples")
    rng = np.random.default_rng(seed)
    full = np.concatenate([c for c, _ in examples])
    center = full.mean(0)
    scale = np.maximum(full.std(0), 1e-6)
    w = rng.normal(0, 0.12, (width, full.shape[1]))
    b = np.zeros(width)
    v = rng.normal(0, 0.12, width)
    intercept = outside = 0.0
    for epoch in range(epochs):
        loss = 0.0
        rate = 0.008/(1 + epoch * 0.15)
        for j in rng.permutation(len(examples)):
            f, target = examples[j]
            x = (f - center) / scale
            h = x @ w.T + b
            act = np.maximum(h, 0)
            z = np.concatenate([act @ v + intercept, [outside]])
            probabilities = np.exp(z-z.max()); probabilities /= probabilities.sum()
            loss -= target @ np.log(np.maximum(probabilities, 1e-35))
            grad = probabilities - target
            dh = (grad[:-1, None] * v) * (h > 0)
            w -= rate * (dh.T @ x)
            b -= rate * dh.sum(0)
            v -= rate * (grad[:-1] @ act)
            intercept -= rate * grad[:-1].sum()
            outside -= rate * grad[-1]
    return width, center, scale, w, b, v, intercept, outside


def export(weights, path, candidates, expansions, tau):
    width, center, scale, w, b, v, intercept, outside = weights
    with open(path, "w") as file:
        file.write(f"{width} {candidates} {expansions} {intercept:.9g} {outside:.9g}\n")
        for values in (center, scale, w.ravel(), b, v):
            file.write(" ".join(f"{x:.9g}" for x in values) + "\n")
        for target, threshold in sorted(tau.items()):
            file.write(f"{target:.9g} {threshold:.9g}\n")


def validation_loss(weights, examples):
    _, center, scale, w, b, v, intercept, outside = weights
    loss = []
    for features, labels in examples:
        hidden = np.maximum((features-center)/scale @ w.T + b, 0)
        logits = np.append(hidden@v + intercept, outside)
        log_normalizer = logits.max() + np.log(np.exp(logits-logits.max()).sum())
        loss.append(log_normalizer-logits@labels)
    return float(np.mean(loss))
