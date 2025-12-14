#!/usr/bin/env python3
"""
tools/generate_dangerous_tone.py

Generates a single-track "dangerous" WAV file (mono).
Intended to be run in CI (GitHub Actions) or locally.

Safety: The produced audio can be physically and perceptually intense.
Always play back at very low volume and avoid headphones on first listen.

Usage:
  python tools/generate_dangerous_tone.py --carrier 55 --duration 12 --target_peak 0.18 --out artifacts/out.wav
"""
import argparse
import numpy as np
from scipy.io import wavfile
import os
import sys

def generate_tone(sr=48000, duration=12.0, carrier=55.0, mod_ratio=2.732,
                  mod_index_base=18.0, mod_index_swing=28.0, ringmod_freq=987.0,
                  trem_freq=0.25, decimate_max=8, target_peak=0.18, seed=12345):
    t = np.linspace(0, duration, int(sr*duration), endpoint=False)

    rng = np.random.default_rng(seed)

    MOD_FREQ = carrier * mod_ratio

    # mod index slow LFO
    lfo_mod = np.sin(2 * np.pi * 0.07 * t)
    mod_index = mod_index_base + mod_index_swing * (lfo_mod * 0.5 + 0.5)

    # FM core
    fm = np.sin(2 * np.pi * carrier * t + mod_index * np.sin(2 * np.pi * MOD_FREQ * t))

    # ring modulation component
    ring = np.sin(2 * np.pi * ringmod_freq * t * (1.0 + 0.02 * np.sin(2 * np.pi * 0.11 * t)))
    sig = fm * (0.7 + 0.3 * ring)

    # slow tremolo (slight instability)
    trem = 0.94 + 0.06 * np.sin(2 * np.pi * trem_freq * t)
    sig = sig * trem

    # random short glitches (simple downsample/upsample for destructive effect)
    GLITCH_PROB_PER_SEC = 0.28
    GLITCH_MAX_MS = 120
    n_seconds = int(np.ceil(duration))
    for s in range(n_seconds):
        if rng.random() < GLITCH_PROB_PER_SEC:
            start_s = s + rng.random()
            start_idx = int(start_s * sr)
            glitch_len = int(rng.integers(10, int(GLITCH_MAX_MS * sr / 1000)))
            end_idx = min(len(sig), start_idx + glitch_len)
            seg = sig[start_idx:end_idx]
            if len(seg) > 4:
                down = seg[::2]
                seg2 = np.repeat(down, 2)[:len(seg)]
                sig[start_idx:end_idx] = 0.6 * sig[start_idx:end_idx] + 0.4 * seg2

    # random noise bursts
    NOISE_BURST_PROB = 0.06
    NOISE_BURST_MAX_MS = 120
    for i in range(int(duration * 10)):
        if rng.random() < NOISE_BURST_PROB:
            start = int(rng.integers(0, len(sig)))
            burst_len = int(min(len(sig) - start, (rng.integers(8, NOISE_BURST_MAX_MS) * sr) // 1000))
            burst = (rng.standard_normal(burst_len) * np.hanning(burst_len))
            burst = np.convolve(burst, [1.0, -0.6], mode='same')
            sig[start:start+burst_len] += 0.25 * burst

    # block-wise variable decimation to create aliasing/harshness
    block = 2048
    for i in range(0, len(sig), block):
        blk = sig[i:i+block]
        dec = int(1 + (decimate_max - 1) * (0.5 * (1 + np.sin(2*np.pi*0.13*(i/block)))))
        if dec > 1 and len(blk) >= dec:
            trimmed = blk[: (len(blk)//dec)*dec ]
            if trimmed.size > 0:
                resh = trimmed.reshape(-1, dec).mean(axis=1)
                expanded = np.repeat(resh, dec)[:len(blk)]
                sig[i:i+len(expanded)] = 0.7*blk[:len(expanded)] + 0.3*expanded

    # soft clipping / waveshaping
    sig = np.tanh(1.2 * sig)

    # optional tiny drops (very short silence) for shock
    drop_prob = 0.02
    for i in range(0, len(sig), sr//10):
        if rng.random() < drop_prob:
            drop_len = int(sr * 0.008)  # 8 ms
            idx = i + rng.integers(0, sr//10 - drop_len)
            if idx + drop_len < len(sig):
                sig[idx:idx+drop_len] *= 0.0

    # normalization to target peak
    peak = np.max(np.abs(sig))
    if peak < 1e-9:
        peak = 1e-9
    sig = sig * (target_peak / peak)
    return (sig, sr)

def main():
    p = argparse.ArgumentParser(description="Generate a single-track 'dangerous' WAV")
    p.add_argument('--carrier', type=float, default=55.0, help='Carrier freq in Hz (base)')
    p.add_argument('--duration', type=float, default=12.0, help='Duration in seconds')
    p.add_argument('--target_peak', type=float, default=0.18, help='Target peak amplitude (0..1)')
    p.add_argument('--out', type=str, default='artifacts/dangerous_fm_supercharged.wav', help='Output path (.wav)')
    args = p.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # generate
    sig, sr = generate_tone(duration=args.duration, carrier=args.carrier, target_peak=args.target_peak)

    # write
    wavfile.write(args.out, sr, (sig * 32767.0).astype(np.int16))
    print(f"Generated: {args.out} (sr={sr}, duration={args.duration}s, carrier={args.carrier}Hz)")
    print("SAFETY: Play back at VERY LOW VOLUME. Avoid headphones on first listen.")

if __name__ == '__main__':
    main()
