"""只读实验档位推荐。不同装夹和不同扫描变量分开比较。"""
import csv
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

from regression import DEFAULT_FOLDER, Comparison, reference_data


@dataclass
class Options:
    unit: str
    output: str
    context: str
    points: list   # 输入档位、预测、留出实测均值或 None
    mae: float

    def rank(self, limit=None, target=None):
        if any(v is not None and not np.isfinite(v) for v in (limit, target)):
            raise ValueError("请输入有限数值")
        eligible = [p for p in self.points if limit is None or abs(p[0]) <= limit]
        if not eligible:
            raise ValueError("上限内没有候选档位")
        def cost(p):
            return (-p[1] if target is None else abs(p[1]-target), abs(p[0]))
        return sorted(eligible, key=cost)

    def explain(self, points, target=None):
        """按预测排序后才检查前两档的留出读数，不用验证数据改选。"""
        unit = self.unit.split()[-1]
        x, y, observed = points[0]
        def cost(value):
            return -value if target is None else abs(value-target)
        goal = "预测最大" if target is None else f"距目标 {cost(y):.3f} dB"
        text = f"{x:g} {unit}（{goal}）"
        if len(points) == 1:
            return text + "，仅一档符合条件，无法比较。"
        x2, y2, observed2 = points[1]
        gap = cost(y2)-cost(y)
        text += f"  ·  相比 {x2:g} {unit} 领先 {gap:.3f} dB"
        if gap <= self.mae:
            text += "，差距未超过平均误差，建议两档复测。"
        if observed is None or observed2 is None:
            return text + "\n前两档的留出实测不全，暂不能核对排序。"
        actual_gap = cost(observed2)-cost(observed)
        if abs(actual_gap) < .0005:
            return text + "\n两档留出实测的目标差距小于 0.001 dB。"
        winner = x if actual_gap > 0 else x2
        reason = "幅度更高" if target is None else "更接近目标"
        verdict = "排序一致" if actual_gap > 0 else "与预测排序相反"
        return text + f"\n留出实测中 {winner:g} {unit} {reason}，相差 {abs(actual_gap):.3f} dB，{verdict}。"


def matched_mean(x, y, value):
    values = y[x == value]
    return float(np.mean(values)) if len(values) else None


def voltage_options(first, second=None):
    """仅比较标定档；测试段仅用于复核，不参与推荐。"""
    if first.flags or (second is not None and second.flags):
        raise ValueError("存在未检出或待复核的谱线，暂不推荐档位")
    if second is not None:
        if (first.mode, second.mode) != (0, 1) or any(
                getattr(first, key) != getattr(second, key) for key in ('train_name', 'test_name')) or any(
                not np.array_equal(getattr(first, key)[:, 0], getattr(second, key)[:, 0])
                for key in ('train', 'test')):
            raise ValueError("两条谱线必须来自配对录音及相同的档位顺序")
        y = second.test[:, 1]-first.test[:, 1]
        err = second.corrected-first.corrected-y
        def predict(x):
            return second.adjusted(x)-first.adjusted(x)
        output = "二倍频 − 基频 / dB"
    else:
        y = first.test[:, 1]
        err = first.corrected-y
        predict = first.adjusted
        output = ("二倍频" if first.mode == 1 else "基频") + " / dBFS"
    points = [(v, predict(v), matched_mean(first.test[:, 0], y, v)) for v in first.levels]
    return Options("偏置 / V" if first.mode == 2 else "板端 / Vpp", output,
                   "岭回归修正物理预测，仅比较训练档。验证录音 " + first.test_name,
                   points, float(np.mean(abs(err))))


def frequency_options(folder=DEFAULT_FOLDER):
    # 每档第一次录音用于建模，复测录音绝不参与选档。按时标而非表格顺序区分。
    with (folder/'复核数据'/'扫频A.csv').open(encoding='utf-8-sig') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r['时标'])
    levels, repeats, stamps = {}, [], set()
    for row in rows:
        freq, y = float(row['驱动 Hz']), float(row['2f 校正 dBFS'])
        if (not np.isfinite([freq, y]).all() or freq <= 0 or float(row['输出 Hz']) != 2*freq
                or not row['时标'] or row['时标'] in stamps):
            raise ValueError("请核对扫频表的时标、频率与幅度")
        stamps.add(row['时标'])
        if freq in levels:
            repeats.append((freq, y))
        else:
            levels[freq] = y
    if len(levels) < 4 or not repeats:
        raise ValueError("至少需要四个频率档和一份复测")
    x = np.array(sorted(levels))
    tx, ty = np.asarray(repeats).T
    points, errors = [], []
    # 逐档留出：排除自身的首测和复测，以三近邻反距离加权估计。边界不外推。
    for v in x[1:-1]:
        other = x[x != v]
        model = KNeighborsRegressor(n_neighbors=3, weights="distance", algorithm="kd_tree")
        model.fit(other[:, None], [levels[z] for z in other])
        pred = float(model.predict([[v]])[0])
        errors.extend(abs(ty[tx == v]-pred))
        points.append((v, pred, matched_mean(tx, ty, v)))
    if not errors:
        raise ValueError("内部频率档缺少复测")
    return Options("驱动 / Hz", "校正二倍频 / dBFS",
                   f"S3 装夹 A · 扫频A.csv · {len(x)} 档首测，逐档排除自身，用三近邻估计。"
                   f"仅 {len(errors)} 条同档复测计算误差；各档板端电压未逐点记录。",
                   points, float(np.mean(errors)))


def paired_options(short=False):
    return voltage_options(*(Comparison(i, reference_data(i, short=short)) for i in (0, 1)))


def planned_predictions():
    """固定参考条件和训练录音，避免切换窗口时改变复测前的预测。"""
    models = [Comparison(i, reference_data(i)) for i in (0, 1)]
    if any(m.flags or m.train_name != "voltage-A" for m in models):
        raise ValueError("标定录音或谱线质量异常，请核对原始数据")
    points = []
    for x in (1.56, 1.90, 2.40, 2.90):
        f, harmonic = (m.adjusted(x) for m in models)
        points.append((x, f, harmonic, harmonic-f))
    return points
