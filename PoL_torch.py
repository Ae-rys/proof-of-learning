"""
Proof-of-Learning with PyTorch: MLP classifier, SGD with momentum.

Same protocol as PoL_toy_model.py (Jia et al., 2021, Algorithms 1 and 2);
the model-independent parts (batching, data signatures, structure check,
per-epoch top-Q selection, calibration, serialization, crypto) are imported
from there. What is specific to this file:

  * Initialisation check (§V-D4): PyTorch's default init for nn.Linear draws
    weights and biases from U(-1/sqrt(fan_in), 1/sqrt(fan_in)). The verifier
    runs one KS test per parameter tensor against that distribution.
  * Momentum: the paper's update() is "a variant of gradient descent"; with
    momentum, replaying from W_t also needs the optimizer state v_t, so each
    checkpoint stores (W_t, v_t). The paper's proof only lists W.
  * Floating point: float32 training is only reproducible bit-for-bit on the
    same hardware/software stack, hence the slack delta.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cryptography.exceptions import InvalidSignature
from scipy import stats
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from PoL_toy_model import (calibrate, check_data, check_structure,
                           checkpoint_steps, deserialize, get_batches,
                           hash_batch, keygen, package, select_segments,
                           serialize, unpackage, verify_initialization)

torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------------------
# Model, initialisation, update rule (theta = flat parameter vector)
# ---------------------------------------------------------------------------

def make_model(arch, dtype=torch.float32):
    n, h, c = arch
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, c)).to(dtype)


def init(zeta, arch):
    """W0 <- init(zeta): PyTorch default init, fresh randomness (no seed revealed)."""
    if zeta["type"] != "torch_default":
        raise ValueError(f"init strategy {zeta['type']!r} not in the public list")
    return parameters_to_vector(make_model(arch).parameters()).detach().clone()


def init_layers(theta, arch, zeta):
    """Split theta into parameter tensors, each paired with its init distribution."""
    if zeta["type"] != "torch_default":
        raise ValueError(f"init strategy {zeta['type']!r} not in the public list")
    out, i = [], 0
    for layer in make_model(arch):
        if not isinstance(layer, nn.Linear):
            continue
        bound = 1.0 / np.sqrt(layer.in_features)
        for param in (layer.weight, layer.bias):
            size = param.numel()
            out.append((np.asarray(theta[i:i + size]), stats.uniform(-bound, 2 * bound)))
            i += size
    return out


def update(model, theta, v, X, y, M):
    """One SGD-with-momentum step: v <- mu*v + g ; theta <- theta - lr*v."""
    vector_to_parameters(theta, model.parameters())
    model.zero_grad()
    F.cross_entropy(model(X), y).backward()
    g = parameters_to_vector([p.grad for p in model.parameters()])
    with torch.no_grad():
        v = M["momentum"] * v + g
        theta = theta - M["lr"] * v
    return theta.detach(), v.detach()


def evaluate(arch, theta, X, y):
    model = make_model(arch, theta.dtype)
    vector_to_parameters(theta, model.parameters())
    with torch.no_grad():
        logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


# ---------------------------------------------------------------------------
# Prover: Algorithm 1
# ---------------------------------------------------------------------------

def proof(X, y, arch, zeta, E, B, k, lr0=0.1, momentum=0.9, rng=None, theta0=None):
    """theta0: optional starting weights (only used to build the spoofing demo)."""
    rng = np.random.default_rng() if rng is None else rng
    N = len(X)
    S = N // B
    T = E * S
    to_store = set(checkpoint_steps(T, k))
    Xn, yn = X.numpy(), y.numpy()                  # numpy views for hashing
    model = make_model(arch)

    theta = init(zeta, arch) if theta0 is None else theta0.clone()
    v = torch.zeros_like(theta)
    indices, hashes, lrs = [], [], []
    ckpt_theta, ckpt_v = [theta.numpy().copy()], [v.numpy().copy()]

    for e in range(E):
        batches = get_batches(N, B, rng)
        M = {"lr": lr0 * 0.5 * (1 + np.cos(np.pi * e / E)), "momentum": momentum}
        for s in range(S):
            t = e * S + s
            I = batches[s]
            theta, v = update(model, theta, v, X[I], y[I], M)
            indices.append(I)
            hashes.append(hash_batch(Xn, yn, I))
            lrs.append(M["lr"])
            if t + 1 in to_store:
                ckpt_theta.append(theta.numpy().copy())
                ckpt_v.append(v.numpy().copy())

    P = {
        "checkpoints": np.stack(ckpt_theta),       # (C, d)
        "momenta": np.stack(ckpt_v),               # (C, d)
        "indices": np.stack(indices),              # (T, B)
        "hashes": np.array(hashes),                # (T,)
        "lrs": np.array(lrs),                      # (T,)
        "meta": {"zeta": zeta, "arch": list(arch), "E": E, "S": S, "B": B,
                 "k": k, "N": N, "momentum": momentum,
                 "update": "sgd_momentum_cross_entropy"},
    }
    return theta, P


# ---------------------------------------------------------------------------
# Verifier: Algorithm 2
# ---------------------------------------------------------------------------

def verify(P, X, y, Q=2, delta=1e-3, alpha=0.01, dref=None,
           dtype=torch.float32, verbose=True):
    """
    Q     : segments replayed per epoch (None = all).
    delta : slack on the L2 distance between replayed and claimed weights.
    alpha : significance level of the per-layer KS tests on W0.
    dtype : precision of the replay (float64 simulates a verifier whose
            hardware/numerics differ from the prover's).
    """
    log = print if verbose else (lambda *a, **kw: None)
    meta = P["meta"]
    arch, mu = tuple(meta["arch"]), meta["momentum"]
    C, V = P["checkpoints"], P["momenta"]

    err = check_structure(P)
    if err is None and len(V) != len(C):
        err = "one momentum buffer per checkpoint"
    if err:
        log(f"REJECT: malformed proof ({err})")
        return False

    ok, pvals = verify_initialization(init_layers(C[0], arch, meta["zeta"]), alpha)
    if not ok:
        log(f"REJECT: W0 fails the KS test (min p={min(pvals):.2e} < alpha={alpha})")
        return False
    if V[0].any():
        log("REJECT: initial momentum is not zero")
        return False

    segs, steps = select_segments(P, Q)
    model, Xd = make_model(arch, dtype), X.to(dtype)
    Xn, yn = X.numpy(), y.numpy()
    worst = 0.0
    for j in segs:
        t0, t1 = steps[j], steps[j + 1]
        bad = check_data(P, Xn, yn, t0, t1)
        if bad is not None:
            log(f"REJECT: data signature mismatch at step {bad}")
            return False
        theta = torch.from_numpy(C[j]).to(dtype)
        v = torch.from_numpy(V[j]).to(dtype)
        for t in range(t0, t1):
            I = torch.from_numpy(P["indices"][t])
            theta, v = update(model, theta, v, Xd[I], y[I], {"lr": P["lrs"][t], "momentum": mu})
        e = np.linalg.norm(theta.numpy() - C[j + 1])
        worst = max(worst, e)
        if e > delta:
            norm = f" ({e / dref:.2f}·dref)" if dref else ""
            log(f"REJECT: segment steps {t0}->{t1} err={e:.3e}{norm} > delta={delta:.2e}")
            return False

    norm = f" = {worst / dref:.1e}·dref" if dref else ""
    log(f"ACCEPT: KS min p={min(pvals):.2f}, {len(segs)}/{len(steps) - 1} segments "
        f"replayed, max err={worst:.1e}{norm}, delta={delta:.2e}")
    return True


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def make_data(N=2000, n=20, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = 0.3 * torch.randn(c, n, generator=g)
    y = torch.randint(0, c, (N,), generator=g)
    X = centers[y] + torch.randn(N, n, generator=g)
    return X, y


if __name__ == "__main__":
    torch.manual_seed(0)                           # reproducible demo only
    rng = np.random.default_rng(0)
    X, y = make_data()
    arch = (20, 64, 4)
    zeta = {"type": "torch_default"}
    hp = dict(E=10, B=64, lr0=0.1)                 # S = 2000 // 64 = 31 steps/epoch
    k = 10

    # --- prover ---
    theta, P = proof(X, y, arch, zeta, k=k, rng=rng, **hp)
    loss, acc = evaluate(arch, theta, X, y)
    m = P["meta"]
    print(f"trained: loss={loss:.3f} acc={acc:.3f}  {theta.numel()} params, "
          f"E={m['E']} S={m['S']} k={k}  ({len(P['checkpoints'])} checkpoints)")
    prover_sk, prover_pub, verifier_sk, verifier_pub = keygen()
    pkg = package(serialize(P), verifier_pub, prover_sk)

    # --- verifier: calibration, then verification ---
    delta, dref = calibrate(lambda: proof(X, y, arch, zeta, k=1, rng=rng, **hp)[1])
    print(f"calibration: delta={delta:.3e} (avg single update), dref={dref:.3e}")
    P_recv = deserialize(unpackage(pkg, verifier_sk, prover_pub))

    print("\n[honest prover, Q=1 per epoch]")
    verify(P_recv, X, y, Q=1, delta=delta, dref=dref)
    print("[honest prover, all segments]")
    verify(P_recv, X, y, Q=None, delta=delta, dref=dref)

    print("\n[honest prover, verifier replays in float64 (different numerics)]")
    print("  delta=0          :", end=" ")
    verify(P_recv, X, y, Q=None, delta=0.0, dtype=torch.float64)
    print("  delta calibrated :", end=" ")
    verify(P_recv, X, y, Q=None, delta=delta, dref=dref, dtype=torch.float64)

    print("\n[spoof: final weights replaced by an independently trained model]")
    theta_other, _ = proof(X, y, arch, zeta, k=k, rng=rng, **hp)
    P_bad = dict(P_recv, checkpoints=P_recv["checkpoints"].copy())
    P_bad["checkpoints"][-1] = theta_other.numpy()
    verify(P_bad, X, y, Q=1, delta=delta, dref=dref)

    print("\n[spoof: fine-tune stolen weights, claim training from scratch]")
    # Every segment is a genuine SGD run; only W0 betrays the spoof.
    _, P_ft = proof(X, y, arch, zeta, k=k, rng=rng, theta0=theta_other, **hp)
    verify(P_ft, X, y, Q=None, delta=delta, dref=dref)

    print("\n[spoof: momentum buffers omitted (all zeros) at checkpoints]")
    verify(dict(P_recv, momenta=np.zeros_like(P_recv["momenta"])), X, y,
           Q=None, delta=delta, dref=dref)

    print("\n[tampering in transit]")
    ct = bytearray(pkg["ciphertext"]); ct[100] ^= 1
    try:
        unpackage(dict(pkg, ciphertext=bytes(ct)), verifier_sk, prover_pub)
    except InvalidSignature:
        print("REJECT: bad signature")
