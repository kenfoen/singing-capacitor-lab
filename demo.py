"""生成可复现的双频电信号示例。仅用于软件自检，不代表实测数据。"""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RATE = 48000
FREQ = 4297


def generate(path):
    t = np.arange(RATE * 8) / RATE
    angle = 2 * np.pi * FREQ * t
    x = 1200 * np.sin(angle) + 2000 * np.sin(2 * angle)
    x += np.random.default_rng(4297).normal(0, 10, len(t))
    wavfile.write(path, RATE, np.rint(x).astype(np.int16))


if __name__ == "__main__":
    filename = Path(__file__).with_name("demo-4297Hz.wav")
    if filename.exists():
        raise SystemExit("示例文件已存在，未覆盖。")
    generate(filename)
    print(filename)
