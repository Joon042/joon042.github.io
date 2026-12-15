"""Turn Collatz orbits into melodies and compare them with shuffled controls."""
from pathlib import Path
import argparse
import csv
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Two octaves of D Dorian (MIDI note numbers).
SCALE = np.array([50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72])
RATE = 22050
BEAT = 0.18  # seconds per note
ASSETS = Path(__file__).resolve().parent / "assets"


def collatz(n, limit=10000):
    """Return the orbit up to its first 1; fail clearly if the limit is reached."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("Use a positive integer.")
    orbit = [n]
    for _ in range(limit):
        if n == 1:
            return orbit
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        orbit.append(n)
    if n == 1:
        return orbit
    raise RuntimeError("Iteration limit reached before 1.")


def to_notes(orbit):
    return SCALE[[n % len(SCALE) for n in orbit]]


def write_wav(notes, path):
    """Synthesize an original, plucked-tone melody using additive synthesis."""
    t = np.arange(round(RATE * BEAT)) / RATE
    attack = np.minimum(t / 0.008, 1)
    release = np.clip((BEAT - t) / 0.025, 0, 1)
    envelope = attack * release * np.exp(-7 * t)
    pieces = []
    for pitch in notes:
        frequency = 440 * 2 ** ((int(pitch) - 69) / 12)
        tone = sum(a * np.sin(2 * np.pi * frequency * k * t)
                   for k, a in enumerate([1, .28, .12, .05], 1))
        pieces.append(tone * envelope)
    audio = np.concatenate(pieces)
    audio = .8 * audio / np.max(np.abs(audio))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((audio * 32767).astype("<i2").tobytes())


def entropy(notes):
    _, counts = np.unique(notes, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def mean_interval(notes):
    return float(np.mean(np.abs(np.diff(notes)))) if len(notes) > 1 else 0.0


def plot_orbit(orbit, seed):
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.plot(orbit, color="#176b87", linewidth=1.5)
    ax.set(yscale="log", xlabel="Iteration", ylabel="Integer (log scale)",
           title=f"Collatz orbit starting at {seed}")
    ax.grid(alpha=.2)
    fig.savefig(ASSETS / f"orbit-{seed}.png", dpi=180)
    plt.close(fig)



def experiment(seed, rng, trials=1000):
    orbit = collatz(seed)
    notes = to_notes(orbit)
    shuffled = rng.permutation(notes)
    simulations = np.array([mean_interval(rng.permutation(notes)) for _ in range(trials)])
    observed = mean_interval(notes)
    plot_orbit(orbit, seed)
    write_wav(notes, ASSETS / f"collatz-{seed}.wav")
    write_wav(shuffled, ASSETS / f"shuffled-{seed}.wav")
    return dict(seed=seed, notes=len(notes), peak=max(orbit), entropy=entropy(notes),
                interval=observed, shuffled_mean=float(simulations.mean()),
                shuffled_sd=float(simulations.std(ddof=1)),
                shuffle_percentile=100 * float(np.mean(simulations <= observed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="*", default=[27, 97, 871])
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = [experiment(seed, rng) for seed in args.seeds]
    with (ASSETS / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
