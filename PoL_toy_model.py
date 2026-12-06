"""
Toy Proof-of-Learning, following Jia et al., "Proof-of-Learning: Definitions
and Practice", IEEE S&P 2021 (articles/proof_of_learning.pdf).

    Algorithm 1 (PoL creation)      -> proof()
    Algorithm 2 (PoL verification)  -> verify()
    VerifyInitialization (§V-D4)    -> verify_initialization()   KS test
    calibration of delta (§V-C, VI) -> calibrate()

Model: linear regression, W in R^{n x p}, D = (X, Y), X in R^{N x n}.

Protocol
--------
Prover T (Algorithm 1):
    W0 <- init(zeta)                         zeta from a public list of strategies
    for e in 0..E-1:
        I <- getBatches(D)                   one pass over D: S = N // B steps
        for s in 0..S-1:
            t = e*S + s
            W_{t+1} <- update(W_t, D[I_t], M_t)
            log I_t, h(D[I_t]), M_t
            if t mod k == 0: store W_t
    R <- enc((W, I, H, A), K_V^pub);  sign h(R) with K_T^priv;  timestamp

Verifier V (Algorithm 2):
    check signature, decrypt
    KS test: W0 was sampled from the declared distribution
    for each epoch: replay the Q segments with the largest update d1(W_{t+k}, W_t),
        checking h(D[I_t]) for every replayed step, and accept if
        d2(W'_{t+k}, W_{t+k}) <= delta

Deviations from the paper's pseudo-code (both fill gaps in it):
    * W_T is always stored: with "t mod k == 0" alone the final model, whose
      training is what is being proved, is missing whenever k does not divide T.
    * Algorithm 2 verifies epoch e only when epoch e+1 starts (line 14), so the
      last epoch is never verified. Here every epoch is verified.

Crypto (library `cryptography`):
    encryption : hybrid, ephemeral X25519 ECDH -> HKDF-SHA256 -> AES-256-GCM
    signature  : Ed25519 by the prover over (h(ciphertext) || timestamp)
    timestamp  : local clock, signed. The paper suggests a timestamping
                 service or a public ledger.
"""

import hashlib
import io
import json
import os
import time

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey, X25519PublicKey)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from scipy import stats


# ---------------------------------------------------------------------------
# Initialisation: public list of strategies, and the KS test (§V-D4)
# ---------------------------------------------------------------------------

def init(zeta, n, p, rng):
    """Sample W0 from the declared strategy zeta (fresh randomness, no seed revealed)."""
    if zeta["type"] == "gaussian":
        return rng.normal(0.0, zeta["std"], size=(n, p))
    if zeta["type"] == "uniform":
        return rng.uniform(-zeta["bound"], zeta["bound"], size=(n, p))
    raise ValueError(f"init strategy {zeta['type']!r} not in the public list")


def init_distribution(zeta):
    """The distribution the verifier tests W0 against (a scipy frozen distribution)."""
    if zeta["type"] == "gaussian":
        return stats.norm(0.0, zeta["std"])
    if zeta["type"] == "uniform":
        return stats.uniform(-zeta["bound"], 2 * zeta["bound"])
    raise ValueError(f"init strategy {zeta['type']!r} not in the public list")


def verify_initialization(layers, alpha=0.01):
    """
    One single-trial KS test per layer (§V-D4). Fails if any layer's p-value is
    below the significance level alpha.
    layers: list of (weights array, scipy frozen distribution).
    """
    pvalues = [stats.kstest(w.ravel(), dist.cdf).pvalue for w, dist in layers]
    return min(pvalues) >= alpha, pvalues


# ---------------------------------------------------------------------------
# Model, loss, SGD
# ---------------------------------------------------------------------------

def loss(W, X, Y):
    return 0.5 * np.mean(np.sum((X @ W - Y) ** 2, axis=1))


def grad(W, X, Y):
    return X.T @ (X @ W - Y) / len(X)


def update(W, X, Y, M):
    """Plain SGD, Equation (1) of the paper."""
    return W - M["lr"] * grad(W, X, Y)


def lr_schedule(lr0, decay, e):
    return lr0 / (1.0 + decay * e)


# ---------------------------------------------------------------------------
# Batching and data signatures
# ---------------------------------------------------------------------------

def get_batches(N, B, rng):
    """
    One epoch = one full pass over D (§III): shuffle, then split into
    S = N // B batches of size B (the last N mod B examples are dropped).
    """
    perm = rng.permutation(N)
    return [np.sort(perm[s * B:(s + 1) * B]) for s in range(N // B)]


def hash_batch(X, Y, I):
    "hashes the batch. We hash the set of indices I, X[I] and Y[I]"
    h = hashlib.sha256()
    h.update(np.asarray(I, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(X[I]).tobytes())
    h.update(np.ascontiguousarray(Y[I]).tobytes())
    return h.hexdigest()


def checkpoint_steps(T, k):
    """Steps at which W is stored: 0, k, 2k, ... and always T."""
    return list(range(0, T, k)) + [T]


# ---------------------------------------------------------------------------
# Prover: Algorithm 1
# ---------------------------------------------------------------------------

def proof(X, Y, zeta, E, B, k, lr0=0.1, decay=0.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    N, n = X.shape
    p = Y.shape[1]
    S = N // B                                     # steps per epoch
    T = E * S
    to_store = set(checkpoint_steps(T, k))

    W = init(zeta, n, p, rng)
    indices, hashes, lrs = [], [], []
    checkpoints = [W.copy()]                       # W_0

    for e in range(E):
        batches = get_batches(N, B, rng)
        M = {"lr": lr_schedule(lr0, decay, e)}
        for s in range(S):
            t = e * S + s
            I = batches[s]
            W = update(W, X[I], Y[I], M)           # W_{t+1}
            indices.append(I)                      # I_t
            hashes.append(hash_batch(X, Y, I))     # h(D[I_t])
            lrs.append(M["lr"])                    # M_t
            if t + 1 in to_store:                  # (t+1) mod k == 0, or t+1 == T
                checkpoints.append(W.copy())

    P = {
        "checkpoints": np.stack(checkpoints),      # W at checkpoint_steps(T, k)
        "indices": np.stack(indices),              # I: (T, B)
        "hashes": np.array(hashes),                # H: (T,)
        "lrs": np.array(lrs),                      # A = {M}: (T,)
        "meta": {"zeta": zeta, "E": E, "S": S, "B": B, "k": k,
                 "N": N, "n": n, "p": p, "update": "sgd_mse"},
    }
    return W, P


# ---------------------------------------------------------------------------
# Verifier: Algorithm 2 (model-independent parts are reused by PoL_torch.py)
# ---------------------------------------------------------------------------

def check_structure(P):
    """Lengths and checkpoint positions must be exactly those Algorithm 1 produces."""
    m = P["meta"]
    T = m["E"] * m["S"]
    if m["S"] != m["N"] // m["B"]:
        return "S is not one pass over the dataset"
    if not (len(P["indices"]) == len(P["hashes"]) == len(P["lrs"]) == T):
        return "logs do not have one entry per step"
    if P["indices"].shape[1] != m["B"]:
        return "wrong batch size in I"
    if len(P["checkpoints"]) != len(checkpoint_steps(T, m["k"])):
        return "checkpoints not at steps 0, k, 2k, ..., T"
    for e in range(m["E"]):                        # each epoch is a pass over D
        I_e = P["indices"][e * m["S"]:(e + 1) * m["S"]].ravel()
        if len(np.unique(I_e)) != len(I_e) or I_e.min() < 0 or I_e.max() >= m["N"]:
            return f"epoch {e} is not a pass over the dataset"
    return None


def select_segments(P, Q, d1=lambda a, b: np.linalg.norm(a - b)):
    """
    Algorithm 2, lines 10-20: in each epoch, sort the k-step updates
    d1(W_{t+k}, W_t) and keep the Q largest (all of them if Q is None).
    Returns segment indices j (segment j = checkpoint j -> checkpoint j+1)
    and the checkpoint steps.
    """
    m, C = P["meta"], P["checkpoints"]
    steps = checkpoint_steps(m["E"] * m["S"], m["k"])
    by_epoch = {}
    for j in range(len(steps) - 1):
        by_epoch.setdefault(steps[j] // m["S"], []).append(j)
    chosen = []
    for e in sorted(by_epoch):
        segs = sorted(by_epoch[e], key=lambda j: -d1(C[j + 1], C[j]))
        chosen += segs if Q is None else segs[:Q]
    return sorted(chosen), steps


def check_data(P, X, Y, t0, t1):
    """VerifyDataSignature for the steps t0..t1-1 that are about to be replayed."""
    for t in range(t0, t1):
        if hash_batch(X, Y, P["indices"][t]) != P["hashes"][t]:
            return t
    return None


def verify(P, X, Y, Q=2, delta=1e-3, alpha=0.01, dref=None, verbose=True):
    """
    Q     : verification budget, segments replayed per epoch (None = all).
    delta : slack on d2 = L2 distance between replayed and claimed weights.
    alpha : significance level of the KS test on W0.
    dref  : if given, errors are also reported normalised by dref (as in the paper).
    """
    log = print if verbose else (lambda *a, **kw: None)
    meta, C = P["meta"], P["checkpoints"]

    err = check_structure(P)
    if err:
        log(f"REJECT: malformed proof ({err})")
        return False

    ok, pvals = verify_initialization([(C[0], init_distribution(meta["zeta"]))], alpha)
    if not ok:
        log(f"REJECT: W0 fails the KS test (p={min(pvals):.2e} < alpha={alpha})")
        return False

    segs, steps = select_segments(P, Q)
    worst = 0.0
    for j in segs:
        t0, t1 = steps[j], steps[j + 1]
        bad = check_data(P, X, Y, t0, t1)
        if bad is not None:
            log(f"REJECT: data signature mismatch at step {bad}")
            return False
        W = C[j].copy()
        for t in range(t0, t1):
            I = P["indices"][t]
            W = update(W, X[I], Y[I], {"lr": P["lrs"][t]})
        e = np.linalg.norm(W - C[j + 1])
        worst = max(worst, e)
        if e > delta:
            norm = f" ({e / dref:.2f}·dref)" if dref else ""
            log(f"REJECT: segment steps {t0}->{t1} err={e:.3e}{norm} > delta={delta:.2e}")
            return False

    norm = f" = {worst / dref:.1e}·dref" if dref else ""
    log(f"ACCEPT: KS p={min(pvals):.2f}, {len(segs)}/{len(steps) - 1} segments "
        f"replayed, max err={worst:.1e}{norm}, delta={delta:.2e}")
    return True


def calibrate(train, d=lambda a, b: np.linalg.norm(a - b)):
    """
    Verifier-side calibration (§V-C, §VI-B), from two independent training runs
    with checkpoints at every step (k = 1):
        dref  = d(W_T^1, W_T^2), distance between two independently trained models
        delta = average size of a single gradient update ("one heuristic is to set
                delta as the average of a few gradient updates during training")
    train: callable returning a proof P with k = 1.
    """
    P1, P2 = train(), train()
    dref = d(P1["checkpoints"][-1], P2["checkpoints"][-1])
    C = P1["checkpoints"]
    delta = float(np.mean([d(C[t + 1], C[t]) for t in range(len(C) - 1)]))
    if delta >= dref:
        print(f"WARNING: delta={delta:.2e} >= dref={dref:.2e}: the paper requires "
              f"max eps_repr < delta < dref. Independent runs end up close to each other "
              f"(e.g. convex problem), so delta cannot separate them.")
    return delta, dref


# ---------------------------------------------------------------------------
# Serialisation (no pickle: safe to load on the verifier side)
# ---------------------------------------------------------------------------

def serialize(P):
    buf = io.BytesIO()
    np.savez(buf, **{key: v for key, v in P.items() if key != "meta"},
             meta=np.array(json.dumps(P["meta"])))
    return buf.getvalue()


def deserialize(data):
    z = np.load(io.BytesIO(data), allow_pickle=False)
    P = {key: z[key] for key in z.files if key != "meta"}
    P["meta"] = json.loads(str(z["meta"]))
    return P


# ---------------------------------------------------------------------------
# Crypto: encrypt for the verifier, sign, timestamp
# ---------------------------------------------------------------------------

_RAW = (serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def keygen():
    """Prover: Ed25519 signing key. Verifier: X25519 decryption key."""
    prover_sk, verifier_sk = Ed25519PrivateKey.generate(), X25519PrivateKey.generate()
    return prover_sk, prover_sk.public_key(), verifier_sk, verifier_sk.public_key()


def _derive_key(shared_secret):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=b"PoL-proof-v1").derive(shared_secret)


def encrypt(verifier_pub, plaintext):
    eph = X25519PrivateKey.generate()                 # ephemeral key pair
    eph_pub = eph.public_key().public_bytes(*_RAW)    # 32 bytes
    key = _derive_key(eph.exchange(verifier_pub))
    nonce = os.urandom(12)
    return eph_pub + nonce + AESGCM(key).encrypt(nonce, plaintext, eph_pub)


def decrypt(verifier_sk, blob):
    eph_pub, nonce, ct = blob[:32], blob[32:44], blob[44:]
    key = _derive_key(verifier_sk.exchange(X25519PublicKey.from_public_bytes(eph_pub)))
    return AESGCM(key).decrypt(nonce, ct, eph_pub)    # raises InvalidTag if altered


def _signed_message(ct, ts):
    return hashlib.sha256(ct).digest() + ts.to_bytes(8, "big")


def package(payload, verifier_pub, prover_sk):
    """R = enc(proof, K_V^pub), then sign h(R) || timestamp with K_T^priv."""
    ct = encrypt(verifier_pub, payload)
    ts = time.time_ns()
    return {"ciphertext": ct, "timestamp": ts,
            "signature": prover_sk.sign(_signed_message(ct, ts))}


def unpackage(pkg, verifier_sk, prover_pub):
    """Check signature (raises InvalidSignature), then decrypt. Returns bytes."""
    prover_pub.verify(pkg["signature"], _signed_message(pkg["ciphertext"], pkg["timestamp"]))
    return decrypt(verifier_sk, pkg["ciphertext"])


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(123)
    N, n, p = 500, 10, 2
    W_true = rng.normal(size=(n, p))
    X = rng.normal(size=(N, n))
    Y = X @ W_true + 0.5 * rng.normal(size=(N, p))

    zeta = {"type": "gaussian", "std": 0.01}
    hp = dict(E=5, B=32, lr0=0.05, decay=0.1)      # S = 500 // 32 = 15 steps/epoch
    k = 5

    # --- prover ---
    W, P = proof(X, Y, zeta, k=k, rng=rng, **hp)
    m = P["meta"]
    print(f"trained: loss={loss(W, X, Y):.4f}  E={m['E']} S={m['S']} k={k}  "
          f"({len(P['checkpoints'])} checkpoints)")
    prover_sk, prover_pub, verifier_sk, verifier_pub = keygen()
    pkg = package(serialize(P), verifier_pub, prover_sk)

    # --- verifier: calibration, then verification ---
    delta, dref = calibrate(lambda: proof(X, Y, zeta, k=1, rng=rng, **hp)[1])
    print(f"calibration: delta={delta:.3e} (avg single update), dref={dref:.3e}")
    P_recv = deserialize(unpackage(pkg, verifier_sk, prover_pub))

    print("\n[honest prover, Q=1 per epoch]")
    verify(P_recv, X, Y, Q=1, delta=delta, dref=dref)
    print("[honest prover, all segments]")
    verify(P_recv, X, Y, Q=None, delta=delta, dref=dref)

    print("\n[spoof: final checkpoint replaced by other weights]")
    P_bad = dict(P, checkpoints=P["checkpoints"].copy())
    P_bad["checkpoints"][-1] = W_true
    verify(P_bad, X, Y, Q=1, delta=delta, dref=dref)

    print("\n[spoof: start from stolen weights, train honestly, claim random init]")
    # Every segment replays exactly; only W0 betrays the spoof.
    W_stolen = W_true + 0.01 * rng.normal(size=W_true.shape)
    stored = set(checkpoint_steps(len(P["indices"]), k))
    Wf, C = W_stolen, [W_stolen]
    for t in range(len(P["indices"])):
        I = P["indices"][t]
        Wf = update(Wf, X[I], Y[I], {"lr": P["lrs"][t]})
        if t + 1 in stored:
            C.append(Wf)
    verify(dict(P, checkpoints=np.stack(C)), X, Y, Q=None, delta=delta, dref=dref)

    print("\n[spoof: logged indices altered]")
    P_bad = dict(P, indices=P["indices"].copy())
    P_bad["indices"][3] = (P_bad["indices"][3] + 1) % N
    verify(P_bad, X, Y, Q=None, delta=delta)

    print("\n[prover trained on modified data (row 0 changed), verifier holds the real D]")
    X_mod = X.copy()
    X_mod[0] += 1.0
    _, P_mod = proof(X_mod, Y, zeta, k=k, rng=rng, **hp)
    verify(P_mod, X, Y, Q=None, delta=delta)

    print("\n[tampering in transit: timestamp changed]")
    try:
        unpackage(dict(pkg, timestamp=pkg["timestamp"] + 1), verifier_sk, prover_pub)
    except InvalidSignature:
        print("REJECT: bad signature")
