"""单机实验记录。原始输入和单位一起保存，导出时统一单位。"""
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

HEADERS = ("编号", "录入时间", "样品编号", "波形", "设定频率 (Hz)", "设定峰峰值 (Vpp)",
           "直流偏置 (V)", "实测频率 (Hz)", "实测峰峰值 (Vpp)")
KEYS = ("sample", "wave", "freq", "vpp", "bias", "actual_f", "actual_v")


class Records:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS measurements (
            id INTEGER PRIMARY KEY, created TEXT, payload TEXT, original TEXT,
            version INTEGER DEFAULT 1, deleted INTEGER DEFAULT 0)""")

    def save(self, values, units, data, target=None):
        payload = json.dumps([values, units, data], ensure_ascii=False, allow_nan=False)
        with self.db:
            if target is None:
                now = datetime.now().isoformat(sep=" ", timespec="seconds")
                return self.db.execute(
                    "INSERT INTO measurements(created,payload,original) VALUES(?,?,?)",
                    (now, payload, payload)).lastrowid
            result = self.db.execute(
                "UPDATE measurements SET payload=?,version=version+1 "
                "WHERE id=? AND version=? AND deleted=0", (payload, *target))
            if not result.rowcount:
                raise ValueError("记录已变更，请重新打开记录列表")
            return target[0]

    def remove(self, target):
        with self.db:
            result = self.db.execute(
                "UPDATE measurements SET deleted=1 WHERE id=? AND version=? AND deleted=0", target)
            if not result.rowcount:
                raise ValueError("记录已变更，请重新打开记录列表")

    def all(self):
        rows = self.db.execute("SELECT id,version,created,payload FROM measurements "
                               "WHERE deleted=0 ORDER BY id DESC")
        return {(i, version): (created, *json.loads(payload)) for i, version, created, payload in rows}


def as_row(target, record):
    created, _, _, data = record
    return [target[0], created, *(data[k] for k in KEYS)]


def export_excel(path, records):
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    book = Workbook()
    sheet = book.active
    sheet.title = "发声电容实验记录"
    sheet.append(HEADERS)
    segments = None
    signals = None
    adaptive = comparison = None
    for target, record in records.items():
        sheet.append(as_row(target, record))
        sheet.cell(sheet.max_row, 3).data_type = "s"
        audio = record[-1].get("audio")
        if audio and audio.get("adaptive"):
            meta = audio["adaptive"]
            if adaptive is None:
                adaptive = book.create_sheet("自适应测量")
                adaptive.append(("记录编号","来源","分量","采用时长 (s)","上限 (s)","预计节省 (s)",
                                 "采集总耗时 (s)","检查时刻 (s)","判读说明","停录阈值","分量通过",
                                 "停录模型分数","检出模型分数","停录模型","双频联合模型",
                                 "联合稳定性通过","联合分数","联合阈值","联合初判通过","联合最终通过","快速判定依据"))
                adaptive.freeze_panes = "A2"
                for col in "ABCDEFGHIJKLMNOPQRSTU":
                    adaptive.column_dimensions[col].width = 35 if col in "BILMU" else 20
            if meta.get("comparison"):
                paired = meta["comparison"]
                if comparison is None:
                    comparison = book.create_sheet("早停对照")
                    comparison.append(("记录编号","分量","判定用时 (s)","对照时长 (s)","结论","早停判定","8 秒判定",
                                       "早停幅度 (dBFS)","8 秒幅度 (dBFS)","幅度差 (dB)","频偏差 (Hz)",
                                       "幅度容差 (dB)","频偏容差 (Hz)","8 秒检查说明"))
                    comparison.freeze_panes = "A2"
                    for col in "ABCDEFGHIJKLMN":
                        comparison.column_dimensions[col].width = 36 if col in "EN" else 20
                for pair in paired["pairs"]:
                    comparison.append((target[0],pair["part"],meta["seconds"],meta["limit"],paired["status"],
                                       pair["early_status"] if meta["early"] else None,pair["full_status"],
                                       pair["early_level"] if meta["early"] else None,pair["full_level"],
                                       pair["amplitude"] if meta["early"] else None,pair["frequency"] if meta["early"] else None,
                                       paired["db_limit"],paired["hz_limit"],paired["reason"]))
            for state in meta["trace"]:
                sec = state["seconds"]
                joint = state.get("joint") or {}
                adaptive.append((target[0],meta["source"],meta["target"],meta["seconds"],meta["limit"],
                                 meta["limit"]-meta["seconds"],meta["wall_time"],sec,state["reason"],
                                 " / ".join(f"{v:.3f}" for v in state["cutoffs"]) or None,
                                 " / ".join("是" if x else "否" for x in state.get("individual",state["passed"])),
                                 " / ".join(f"{x:.5f}" for x in state["scores"]),
                                 " / ".join(f"{x:.5f}" for x in state["detection"]),audio["method"],
                                 meta.get("joint_model"),joint.get("eligible"),joint.get("score"),
                                 joint.get("threshold"),joint.get("candidate"),joint.get("passed"),state.get("fast")))
                adaptive.cell(adaptive.max_row,2).data_type = "s"
        if audio and audio.get("signals"):
            from signal_model import decision
            if signals is None:
                signals = book.create_sheet("AI 谱线识别")
                signals.append(("记录编号", "段号", "声道", "分量", "频率 (Hz)", "判定",
                                "短窗幅度 (dBFS)", "短窗突出度 (dB)", "2f 相对 f (dB)", "模型",
                                "长窗幅度 (dBFS)", "长窗突出度 (dB)", "长窗数", "长窗局部峰占比",
                                "长窗分类", "短窗时长 (s)", "长窗时长 (s)", "分析幅度 (dBFS)",
                                "估计频偏 (Hz)", "分类分数", "分析块数"))
                signals.freeze_panes = "A2"
                for col in "ABCDEFGHIJKLMNOPQRSTU":
                    signals.column_dimensions[col].width = 20
            for i, result in enumerate(audio["signals"]):
                for multiple, band in enumerate(result["bands"], 1):
                    if band and band.get("excluded"):
                        continue
                    long = band and band.get("long")
                    signals.append((target[0], i+1 if audio["segments"] else "全录音",
                                    result["channel"], "基频" if multiple == 1 else "二倍频",
                                    audio["freq"] * multiple, decision(band),
                                    band and band.get("short_level",band["level"]), band and band["contrast"],
                                    result["difference"] if multiple == 2 else None,
                                    audio["signal_method"], long and long["level"],
                                    long and long["contrast"], long and long["frames"],
                                    long and long["peak_fraction"], decision(long) if long and "detected" in long else None,
                                    .5 if band else None, 2 if long else None, band["level"] if band and band["detected"] else None,
                                    band.get("offset") if band and band["detected"] else None, band and band.get("score"),
                                    band and band.get("blocks")))
        if audio:
            if segments is None:
                segments = book.create_sheet("AI 候选段")
                segments.append(("记录编号", "录音文件", "采样率 (Hz)", "时长 (s)", "段号",
                                 "起点 (s)", "终点 (s)", "当前选择", "方法", "AI 推荐", "选段分数（低优先）"))
                segments.freeze_panes = "A2"
                for i, width in enumerate((13, 36, 16, 14, 10, 13, 13, 15, 24, 13, 20), 1):
                    segments.column_dimensions[get_column_letter(i)].width = width
            for i, (start, stop) in enumerate(audio["segments"] or [(None, None)]):
                selected = "是" if i == audio.get("selected", 0) else "否"
                segments.append((target[0], Path(audio["path"]).name, audio["rate"],
                                 audio["duration"], i + 1 if start is not None else None,
                                 start, stop, selected if start is not None else "未找到",
                                 audio["method"], "是" if i == audio.get("recommended") else "否",
                                 audio["anomaly"][i] if audio.get("anomaly") else None))
                segments.cell(segments.max_row, 2).data_type = "s"
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for i, width in enumerate((10, 23, 22, 14, 20, 23, 18, 20, 23), 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        book.save(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
