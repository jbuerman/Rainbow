# Patches for the SB3 Rainbow port (jbuerman/stable-baselines3-contrib, rainbow-dqn branch)

Three patches, reviewed against the reference `Rainbow.py` in this repo. Apply
in order on the `rainbow-dqn` branch:

```bash
git am --3way rainbow-sb3-fixes.patch rainbow-sb3-replay-ratio.patch rainbow-sb3-torch-compile.patch
```

Each lands as a normal commit with a message explaining the changes. Summary:

1. **rainbow-sb3-fixes.patch** — training-loop wiring (single `learn()` call;
   the old loop stepped the env twice and discarded half the data, which is
   also why fps looked ~17x too low), reward clipping in the training path,
   PER beta annealing, evaluation crashes, n-step buffer fixes, vectorized
   C51 projection. Also seeds the flaky `test_agent_vs_rainbow_sanity`.
2. **rainbow-sb3-replay-ratio.patch** — replaces `spi` with
   `replay_ratio=0.25` (the Rainbow paper's 1 batch-32 update per 4 agent
   steps). With 64 envs: 1 vector step then 16 gradient steps. The ratio is
   derived from `n_envs`, so it stays correct at any env count.
3. **rainbow-sb3-torch-compile.patch** — `torch.compile(mode="max-autotune")`
   on the Q-network forwards. Activates only on CUDA + Linux (Triton
   requirement); no-ops with a console note elsewhere. `--compile 0` disables.

## Walltime test

From the repo root (all 18 tests should also pass: `pytest tests/test_rainbow.py`):

```bash
# compiled run
python -m sb3_contrib.rainbow.main --game NameThisGame --frames 4000000 --include_evals 0

# baseline for comparison
python -m sb3_contrib.rainbow.main --game NameThisGame --frames 4000000 --include_evals 0 --compile 0
```

Notes for reading the numbers:

- The fps printed every 10k steps is now honest (it counts real env
  transitions). Steps = frames / 4, so 200M frames = 50M steps.
- The compiled run spends a few minutes autotuning at the start (right after
  learning begins at 20k steps), so judge fps from ~1M steps onward, not the
  first printout.
- Days for a 200M-frame run = 50,000,000 / fps / 86,400. E.g. 200 fps -> 2.9
  days; 116 fps is the break-even for a 5-day limit.
- `--include_evals 0` keeps eval subprocesses out of the timing. Real runs
  keep evals on (default).
- RAM: the replay buffer wants roughly 10 GB.
