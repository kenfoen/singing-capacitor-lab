"""固定相干投影，比较全窗突出量与学习得分。仅用程序生成的合成信号。"""
import numpy as np
from sklearn.metrics import roc_auc_score

import coherent as c


def synthetic(seed=91327):
    rng = np.random.default_rng(seed)
    fs = 48000
    t = np.arange(fs * 8) / fs
    for f in (7466, 8594):
        for level in (-95, -105, -115, -125, -135):
            for case in ("底噪", "突发", "变噪", "邻频"):
                for i in range(8):
                    phi, psi = rng.uniform(0, 2 * np.pi, 2)
                    shift = rng.choice([-.14, 0., .08, .16])
                    background = rng.normal(size=len(t)) * rng.uniform(.7, 2.0)
                    if case == "突发":
                        start = rng.uniform(.2, 7)
                        background[(t > start) & (t < start + .4)] *= 25
                    elif case == "变噪":
                        background[t >= rng.uniform(2, 6)] *= 4
                    elif case == "邻频":
                        neighbor = rng.choice([-1.1, .8, 1.25, -2.2])
                        background += .25 * np.sin(2 * np.pi * (f + neighbor) * t + psi)
                    tone = 32768 * 10**(level/20) * np.sin(2 * np.pi * (f + shift) * t + phi)
                    for label in (0, 1):
                        x = np.rint(background + label * tone).clip(-32768, 32767).astype(np.int16)
                        z = c.project(x, fs, [f])[0]
                        matrix, est, *_ = c.describe(z)
                        yield (f, level, case, i, shift, label, matrix[0, 0],
                               c.classify(matrix, est)[0], est[0])


def paired_interval(rows, repeats=2000, seed=71021):
    """以共用背景的一正一负为抽样单位，在频率、电平和噪声类型内重复抽样。"""
    rng = np.random.default_rng(seed)
    scores = np.array([r[6:8] for r in rows]).reshape(320, 2, 2)
    neg, pos = scores[:, 0], scores[:, 1]
    rank = (pos[:, None, :] > neg[None, :, :]).astype(float)
    rank += .5 * (pos[:, None, :] == neg[None, :, :])
    weights = rng.multinomial(8, np.full(8, .125), (repeats, 40)).reshape(repeats, 320)
    delta = rank[:, :, 1] - rank[:, :, 0]
    diffs = ((weights @ delta) * weights).sum(axis=1) / (320 * 320)
    return np.quantile(diffs, [.025, .975])


def summarize(rows):
    label, peak, model = np.array([r[5:8] for r in rows]).T
    pos = label == 1
    assert pos.sum() == (~pos).sum() == 320
    for name, score in (("全窗突出量", peak), ("梯度提升树", model)):
        # 事后把阈值设在最大负例分数之上。只说明本组样本上的可分性。
        print(name, "AUC", round(roc_auc_score(label, score), 5),
              "本批零误报时最多检出", int(sum(score[pos] > max(score[~pos]))))
    pred = model >= c.weights()[2]
    print("配对分层重抽样的 AUC 差值 95% 区间", paired_interval(rows))
    print("模型原阈值", c.weights()[2], "检出", int(pred[pos].sum()), "误报", int(pred[~pos].sum()))


if __name__ == "__main__":
    for seed in (91327, 71022):
        print("合成种子", seed)
        summarize(list(synthetic(seed)))
