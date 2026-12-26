"""交流扫压和直流偏置的分组回归。幅度统一为 dBFS。"""
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.linear_model import LinearRegression, Ridge

from signal_model import decision, recognize

DEFAULT_FOLDER = Path(__file__).resolve().parent / "samples"


class ReferenceGroups(list):
    """保留历史探索性读数，同时传递逐段质量提示。"""
    def __init__(self):
        super().__init__()
        self.flags = []


def reference_data(mode, folder=DEFAULT_FOLDER, *, short=False):
    """仅读取原表的分组、输入和起止时间，统一重算输出。"""
    bias = mode == 2
    if bias:
        sources = [("极性4297", "bias-positive", "positive_first"),
                   ("极性4297", "bias-negative", "negative_first")]
    else:
        sources = [("四档往返", "voltage-A", ""), ("两档复测", "voltage-B", "")]
    groups = ReferenceGroups()
    for table, stamp, order in sources:
        with (folder / "复核数据" / (table + ".csv")).open(encoding="utf-8-sig") as f:
            rows = [row for row in csv.DictReader(f) if row.get("顺序", "") == order]
        files = list((folder / "原始录音").rglob(f"*{stamp}.wav"))
        if len(files) != 1 or not rows:
            raise ValueError(f"请核对 {stamp} 的录音和复核表")
        rate, samples = wavfile.read(files[0])
        if samples.ndim == 1:
            samples = samples[:, None]
        points = []
        for row in rows:
            start, end = [round(rate * float(row[k])) for k in ("起 s", "止 s")]
            if not 0 <= start < end <= len(samples):
                raise ValueError(f"{stamp} 时间窗超出录音范围")
            if short:
                if end - start < 4 * rate:
                    raise ValueError("原时间窗不足 4 秒")
                end = start + 4 * rate
            # 固定使用第一声道，避免在不同电压档之间切换拾音通道。
            band = recognize(samples[start:end, :1], rate, 4297)["bands"][int(mode == 1)]
            if not band or band["level"] is None:
                raise ValueError(f"{stamp} 的谱线幅度为零")
            value = float(row["设定偏置 V" if bias else "板端 Vpp"])
            if decision(band) != "检出":
                groups.flags.append((stamp, value, decision(band)))
            points.append((value, band["level"]))
        groups.append((stamp, points))
    return groups


def from_history(rows, mode):
    """同条件下以最近录入的录音作验证集，按路径分组。"""
    groups = {}
    conditions = set()
    seen = set()
    for _, _, _, data in rows.values():
        audio = data.get("audio")
        if not audio or not audio.get("signals") or audio["selected"] is None:
            raise ValueError("请筛选已保存选段和谱线数据的记录")
        index = audio["selected"]
        result = audio["signals"][index]
        band = result["bands"][int(mode == 1)]
        if not band or band["level"] is None:
            raise ValueError("列表中有记录缺少目标谱线幅度")
        if band.get("review") or not band.get("detected", False):
            raise ValueError("存在待复核或未检出的目标谱线，请筛选已检出的记录")
        fixed = data["vpp"] if mode == 2 else data["bias"]
        conditions.add((data["sample"], data["freq"], data["wave"], fixed, result["channel"], audio.get("signal_method")))
        if data["wave"] != "正弦波":
            raise ValueError("请仅选择正弦波记录")
        x = data["bias"] if mode == 2 else data["actual_v"]
        if x is None:
            raise ValueError("扫压分析需要填写示波器实测峰峰值")
        path = Path(audio["path"])
        key = path, tuple(audio["segments"][index])
        if key in seen:
            raise ValueError("同一录音时间段被重复使用，请筛选记录")
        seen.add(key)
        groups.setdefault(path, []).append((x, band["level"]))
    if len(conditions) > 1:
        raise ValueError("请保持样品、频率、声道、识别方法和非扫描参数一致")
    if len(groups) < 2:
        raise ValueError("至少需要两份不同录音，且各有已保存的选段和谱线数据")
    paths = list(groups)
    return [(f"其余 {len(paths)-1} 份录音", [p for k in paths[1:] for p in groups[k]]),
            (paths[0].name, groups[paths[0]])]


def unseen_voltage(mode, groups):
    """两档录音独立标定，只验证另一录音中未参与训练的中间档。"""
    if mode not in (0, 1):
        raise ValueError("正负偏置各只有两个非零档位，无法独立验证中间档")
    (test_name, candidates), (train_name, train) = groups
    levels = sorted({x for x, _ in train})
    if train_name == test_name or len(levels) != 2:
        raise ValueError("需要独立的两档标定录音")
    test = [(x, y) for x, y in candidates if levels[0] < x < levels[1]]
    if not test:
        raise ValueError("验证录音没有未参与训练的中间档")
    selected = ReferenceGroups()
    selected.extend([(train_name, train), (test_name, test)])
    selected.flags = [item for item in getattr(groups, "flags", ())
                      if item[0] == train_name or levels[0] < item[1] < levels[1]]
    return Comparison(mode, selected, calibration=True)


class Comparison:
    def __init__(self, mode, groups, *, calibration=False):
        self.mode = mode
        self.flags = tuple(getattr(groups, "flags", ()))
        self.calibration = calibration
        (self.train_name, train), (self.test_name, test) = groups
        self.train, self.test = np.asarray(train, float), np.asarray(test, float)
        if not np.isfinite(self.train).all() or not np.isfinite(self.test).all():
            raise ValueError("数据含无效数值")
        x, y = self.train.T
        self.levels = np.unique(x)
        if mode != 2:
            minimum = 2 if calibration else 3
            if len(self.levels) < minimum or min(x) <= 0:
                raise ValueError(f"训练集至少需要 {minimum} 个不同的正峰峰值")
            # 声幅正比于 Vpp 的 n 次方，对数域理论斜率固定为 1 或 2。
            self.slope = mode + 1
            self.intercept = np.mean(y - self.slope * 20*np.log10(x))
        else:
            if 0 not in x or len(set(abs(x))) < 3 or not min(x) < 0 < max(x):
                raise ValueError("偏置训练需要零偏置、正负偏置和至少两档非零绝对值")
            # 固定交流幅度，基频声幅近似 |a+bB|。零偏幅度标定 |a|。
            # 假设响应零点位于最小正负两档之间，尝试 a 的两种符号。
            self.zero = np.mean(y[x == 0])
            amp = 10 ** (y / 20)
            candidates = []
            for sign in (-1, 1):
                a = sign * 10 ** (self.zero / 20)
                b = np.dot(x, np.sign(x)*amp-a) / np.dot(x, x)
                if b > 0 and np.all((a+b*x[x != 0])*x[x != 0] > 0):
                    candidates.append((np.sum((abs(a+b*x)-amp)**2), a, b))
            if not candidates:
                raise ValueError("偏置数据不满足当前物理模型的过零假设")
            _, self.a, self.b = min(candidates)
        nonzero = x != 0
        features = self.design(x[nonzero])
        if np.linalg.matrix_rank(np.column_stack((np.ones(len(features)), features))) <= features.shape[1]:
            raise ValueError("输入档位不足，无法区分极性与幅度影响")
        self.fit = LinearRegression().fit(features, y[nonzero])
        self.predictions = np.array([self.predict(value) for value in self.test[:, 0]])
        self.mae = np.mean(abs(self.predictions - self.test[:, 1:]), axis=0)
        # 固定正则强度，不根据验证集调参。零偏置只使用标定值。
        self.center = features.mean(axis=0)
        self.scale = features.std(axis=0)
        delta = y[nonzero] - np.array([self.physical(v) for v in x[nonzero]])
        self.residual_fit = Ridge(alpha=1.).fit((features-self.center)/self.scale, delta)
        self.residuals = self.test[:, 1] - self.predictions[:, 1]
        self.corrections = np.array([self.correction(v) for v in self.test[:, 0]])
        self.corrected = self.predictions[:, 1] + self.corrections
        self.corrected_mae = np.mean(abs(self.residuals-self.corrections))

    def design(self, x):
        logv = 20*np.log10(abs(x))
        return np.column_stack((logv, np.sign(x))) if self.mode == 2 else logv[:, None]

    def physical(self, value):
        if not self.levels[0] <= value <= self.levels[-1]:
            raise ValueError("输入超出训练范围，请勿外推")
        if self.mode == 2:
            if value == 0:
                return self.zero
            signed = self.levels[self.levels * value > 0]
            if not min(signed) <= value <= max(signed):
                raise ValueError("该极性的输入超出非零训练档位范围")
            return 20*np.log10(abs(self.a+self.b*value))
        return self.intercept + self.slope * 20*np.log10(value)

    def predict(self, value):
        physical = self.physical(value)
        if value == 0:
            return self.zero, self.zero
        learned = self.fit.predict(self.design(np.array([value])))[0]
        return learned, physical

    def correction(self, value):
        if self.mode == 2 and value == 0:
            return 0.
        z = (self.design(np.array([value]))-self.center)/self.scale
        return float(self.residual_fit.predict(z)[0])

    def adjusted(self, value):
        return self.physical(value) + self.correction(value)

    def residual_report(self):
        """按验证档位汇总，保留偏差的方向，误差按段取绝对值后平均。"""
        rows = []
        for value in np.unique(self.test[:, 0]):
            mask = self.test[:, 0] == value
            residual = self.residuals[mask]
            correction = self.corrections[mask]
            remaining = residual - correction
            before = abs(residual).mean()
            after = abs(remaining).mean()
            rows.append((value, len(residual), residual.mean(), correction.mean(),
                         remaining.mean(), before, after, before-after))
        if self.flags:
            return rows, "存在未检出或待复核的谱线，仅展示偏差，不判断模型优劣。"

        def compare(baseline, name):
            change = round(float(self.corrected_mae - baseline), 3)
            if change == 0:
                return f"与{name}相当（差值约 0 dB）"
            return f"比{name}{'低' if change < 0 else '高'} {abs(change):.3f} dB"

        improved = sum(round(float(row[-1]), 3) > 0 for row in rows)
        worse = sum(round(float(row[-1]), 3) < 0 for row in rows)
        summary = (f"相对物理模型，{improved} 档改善，{worse} 档变差。按验证段平均，修正后绝对误差"
                   f"{compare(self.mae[1], '物理模型')}，{compare(self.mae[0], '普通回归')}。")
        return rows, summary
