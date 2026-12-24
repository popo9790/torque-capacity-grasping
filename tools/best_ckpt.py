"""Pick the checkpoint to evaluate from the TRAINING log only (no test data): the saved checkpoint (every 100 iters)
closest at or before the peak of the 50-iteration moving average of the mean training reward. Guards against PPO
collapses late in training, which the convergence check can mistake for a plateau.

usage: python tools/best_ckpt.py <train.log>    -> prints the checkpoint path
"""
import os
import re
import sys
import numpy as np

log = sys.argv[1]
t = open(log).read()
run = re.search(r"-> (\S+)", t).group(1)
its = np.array([int(x) for x in re.findall(r"Learning iteration (\d+)/", t)])
rew = np.array([float(x) for x in re.findall(r"Mean reward:\s*([-\d.]+)", t)])
n = min(len(its), len(rew)); its, rew = its[:n], rew[:n]
w = 50
sm = np.convolve(rew, np.ones(w) / w, mode="valid")
peak = its[w - 1 + int(sm.argmax())]
saved = sorted(int(m.group(1)) for f in os.listdir(run) if (m := re.fullmatch(r"model_(\d+)\.pt", f)))
cands = [s for s in saved if s <= peak] or saved[:1]
best = cands[-1]
print(os.path.join(run, f"model_{best}.pt"))
print(f"[best_ckpt] peak 50-avg reward {sm.max():.2f} at iter {peak}; last-50 avg {rew[-50:].mean():.2f}; using model_{best}.pt",
      file=sys.stderr)
