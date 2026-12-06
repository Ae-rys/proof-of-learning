# Proof-of-Learning: a toy implementation

A small, readable implementation of the Proof-of-Learning (PoL) protocol of
Jia et al. (IEEE S&P 2021), written for the MVA Turing Seminar.

A PoL lets a model owner (the *prover*) show that they actually trained a model:
during training they log checkpoints, the indices and hashes of every batch, and
the hyperparameters. A *verifier* then re-executes a few chosen parts of the
training and checks that they lead to the logged checkpoints.

## Files

| File | Content |
|---|---|
| `PoL_toy_model.py` | The protocol on linear regression with plain SGD, in NumPy. Also contains the parts shared with the PyTorch version: batching, data hashes, verification logic, calibration, serialization, encryption and signatures. |
| `PoL_torch.py` | The same protocol on a small MLP classifier (PyTorch, SGD with momentum). |

## Installation and usage

```bash
pip install -r requirements.txt   # numpy, scipy, cryptography, torch
python PoL_toy_model.py
python PoL_torch.py
```

Each script trains a model, builds its proof, encrypts and signs it, verifies the
honest proof, then runs several cheating attempts that the verifier must reject.
`PoL_torch.py` runs in a few seconds on a CPU.

## Protocol

**Prover** (Algorithm 1 of the paper, `proof()`):

```
W0 ← init(ζ)                              ζ: an initialisation strategy from a public list
for e = 0 … E-1:                          epochs
    I ← getBatches(D)                     one pass over D: S = N // B steps
    for s = 0 … S-1:
        t ← e·S + s
        W_{t+1} ← update(W_t, D[I_t], M_t)
        log I_t, h(D[I_t]), M_t           batch indices, batch hash, hyperparameters
        if t mod k = 0: store W_t         checkpoint every k steps
R ← enc((W, I, H, M), verifier's public key), then sign and timestamp
```

**Verifier** (Algorithm 2, `verify()`):

1. **Signature and decryption:** checks the prover's signature, then decrypts the proof.
2. **Structure:** checks that the proof is well formed: one log entry per step,
   checkpoints exactly at steps 0, k, 2k, …, T, and each epoch a pass over the dataset.
3. **Initialisation (§V-D4):** a Kolmogorov–Smirnov test per layer checks that
   `W0` looks like a sample from the declared distribution.
4. **Segment selection:** in each epoch, picks the `Q` segments (checkpoint to
   next checkpoint) with the largest weight update.
5. **Replay:** for each selected segment, checks the data hashes, re-runs the `k`
   SGD steps from the stored checkpoint, and accepts if the result is within `δ`
   of the next checkpoint.

**Calibration** (`calibrate()`, §V-C and §VI): the verifier trains two reference
models itself. It sets `δ` to the average size of one update and measures `dref`,
the distance between two independently trained models. The paper requires
*honest replay error < δ < dref*. The prover trains only once. In the paper,
`δ` is fixed once per setting (hardware, architecture, dataset, hyperparameters)
or set by regulation, and `dref` is an evaluation metric; neither is recomputed
for each proof. The demos calibrate inline only to show where `δ` comes from.

## Attacks shown in the demos

| Attack | Caught by |
|---|---|
| Final weights replaced by another model | replay of the last segment |
| Fine-tuning stolen weights while claiming training from scratch | KS test on `W0`: every segment replays correctly |
| Training on modified data | data hash |
| Batch indices altered | structure check |
| Momentum buffers omitted (PyTorch) | replay |
| Proof modified in transit | signature |

The PyTorch demo also replays the run in float64 instead of float32. The honest
replay error is then about 1e-6: the proof is rejected with `δ = 0` and accepted
with the calibrated `δ`. This is why the paper uses a tolerance.

## Differences from the paper

- **Final checkpoint:** `W_T` is always stored. Algorithm 1 stores `W_t` only
  when `t mod k = 0`, so the final model is missing whenever `k` does not divide `T`.
- **Last epoch:** every epoch is verified. Algorithm 2 verifies an epoch only when
  the next one starts, so the last epoch is never checked.
- **Momentum:** the PyTorch version uses SGD with momentum, so each checkpoint
  also stores the momentum buffer. Without it, a segment cannot be replayed.
- **Cryptography:** encryption is X25519 + HKDF + AES-256-GCM and signatures are
  Ed25519. The timestamp comes from the local clock and is signed; a real
  deployment would use a timestamping service or a public ledger.

## Limitations

- **Linear regression is convex**, so independently trained models end up almost
  identical. In the NumPy demo `dref` is smaller than `δ`, so the paper's
  calibration condition cannot hold, and `calibrate()` prints a warning. The
  threshold argument assumes non-convex training, as in the PyTorch demo.
- **Spot-checking:** with a finite `Q`, a forged segment that is not selected
  goes unnoticed. Fang et al. (2023) build spoofs that exploit this.
- **Batch randomness:** the verifier checks that the logged batches lead to the
  logged weights, but not that the batches were drawn at random.
- **Data access:** the verifier needs the training data to replay the run.

## References

- H. Jia, M. Yaghini, C. A. Choquette-Choo, N. Dullerud, A. Thudi,
  V. Chandrasekaran, N. Papernot. *Proof-of-Learning: Definitions and Practice.*
  IEEE Symposium on Security and Privacy, 2021. [arXiv:2103.05633](https://arxiv.org/abs/2103.05633)
- C. Fang, H. Jia, A. Thudi, M. Yaghini, C. A. Choquette-Choo, N. Dullerud,
  V. Chandrasekaran, N. Papernot. *Proof-of-Learning is Currently More Broken
  Than You Think.* 2023. [arXiv:2208.03567](https://arxiv.org/abs/2208.03567)
