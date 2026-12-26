"""Windows WinMM 输入。枚举和格式查询均不开始采集，用户点击录音后才打开。"""
import ctypes as ct
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import wavfile

from adaptive import LIMIT, Session, model, compare, comparing
from coherent import weights

RATE = 48000
U16 = ct.c_uint16
U32 = ct.c_uint32
PTR = ct.c_void_p
UINT_PTR = ct.c_size_t


class Format(ct.Structure):
    _pack_ = 1
    _fields_ = [("tag",U16),("channels",U16),("rate",U32),("bytes_per_sec",U32),
                ("alignment",U16),("bits",U16),("extra",U16)]


class Caps(ct.Structure):
    _fields_ = [("manufacturer",U16),("product",U16),("version",U32),("name",ct.c_wchar*32),
                ("formats",U32),("channels",U16),("reserved",U16)]


class Header(ct.Structure):
    _fields_ = [("data",PTR),("length",U32),("count",U32),("user",UINT_PTR),
                ("flags",U32),("loops",U32),("next",PTR),("reserved",UINT_PTR)]


def winmm():
    if sys.platform!="win32":
        raise OSError("直接录音需要 Windows，仍可用 WAV 回放")
    lib = ct.WinDLL("winmm")
    signatures = {
        "GetNumDevs":[], "GetDevCapsW":[UINT_PTR,ct.POINTER(Caps),U32],
        "GetErrorTextW":[U32,ct.c_wchar_p,U32],
        "Open":[ct.POINTER(PTR),U32,ct.POINTER(Format),UINT_PTR,UINT_PTR,U32],
        "Start":[PTR],"Reset":[PTR],"Close":[PTR]}
    for op in ("PrepareHeader","AddBuffer","UnprepareHeader"):
        signatures[op] = [PTR,ct.POINTER(Header),U32]
    for op,types in signatures.items():
        fn = getattr(lib,"waveIn"+op)
        fn.argtypes,fn.restype = types,U32
    return lib


def devices():
    lib = winmm()
    found = {}
    for i in range(lib.waveInGetNumDevs()):
        caps = Caps()
        if not lib.waveInGetDevCapsW(i,ct.byref(caps),ct.sizeof(caps)):
            found[i] = caps.name
    return found


def format_pcm():
    return Format(1,1,RATE,2*RATE,2,16,0)


def supports(device):
    # WAVE_FORMAT_QUERY 只检查格式支持，不打开麦克风。
    return winmm().waveInOpen(None,device,ct.byref(format_pcm()),0,0,1)==0


def blocks(device,cancel):
    """预先排队 8 个一秒缓冲，判读期间也不丢样。关闭迭代器会立即停止。"""
    lib = winmm()
    handle = PTR()
    buffers = []
    def call(op,*params):
        code = getattr(lib,"waveIn"+op)(*params)
        if code:
            message = ct.create_unicode_buffer(256)
            lib.waveInGetErrorTextW(code,message,len(message))
            raise OSError(f"录音 {op} 失败（{code}）{message.value}")
    if cancel.is_set():
        return
    call("Open",ct.byref(handle),device,ct.byref(format_pcm()),0,0,0)
    try:
        for _ in range(LIMIT):
            samples = np.empty(RATE,dtype=np.int16)
            header = Header(samples.ctypes.data,samples.nbytes)
            call("PrepareHeader",handle,ct.byref(header),ct.sizeof(header))
            buffers.append((header,samples))
            call("AddBuffer",handle,ct.byref(header),ct.sizeof(header))
        if cancel.is_set():
            return
        call("Start",handle)
        for header,samples in buffers:
            deadline = perf_counter()+3
            while not (header.flags & 1):   # WHDR_DONE
                if cancel.wait(.008):
                    return
                if perf_counter()>deadline:
                    raise OSError("等待麦克风超时，请检查设备与录音权限")
            if cancel.is_set():
                return
            if header.count!=samples.nbytes:
                raise OSError("麦克风返回的样点不完整，请重新采集")
            yield samples
    finally:
        failures = []
        def release(op,*args):
            try:
                call(op,handle,*args)
            except OSError as exc:
                failures.append(exc)
        release("Reset")
        for header,_ in buffers:
            release("UnprepareHeader",ct.byref(header),ct.sizeof(header))
        release("Close")
        if failures:
            raise failures[0]


def record(device,name,folder,freq,target,progress,cancel,source=blocks,paired=False,*,rapid=False):
    """只有完整测量写入新文件；取消和失败均不改变原有 WAV。"""
    session = Session(RATE,freq,target,rapid=rapid)
    if session.rapid:
        from coherent import brief_weights
        brief_weights()
    model()
    weights()
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    stream = source(device,cancel)
    comparison = []
    start = perf_counter()
    try:
        for samples in stream:
            if cancel.is_set():
                return None
            if paired:
                comparison.append(samples.copy())
            if session.done:
                progress(comparing(len(comparison),len(session.frames)))
            else:
                progress(session.push(samples))
            if (paired and len(comparison)==LIMIT) or (not paired and session.done):
                break
    finally:
        stream.close()
    elapsed = perf_counter()-start
    if cancel.is_set():
        return None
    if not session.done or (paired and len(comparison)<LIMIT):
        raise OSError("输入提前中断，请复测")
    filename = datetime.now().strftime("自适应_%Y%m%d_%H%M%S_%f.wav")
    path = folder/filename
    raw = np.concatenate(comparison) if paired else session.samples
    audio = session.audio(path,name,duration=len(raw)//RATE,wall_time=round(elapsed,3))
    if paired:
        compare(audio,raw)
    if cancel.is_set():
        return None
    with path.open("xb") as file:
        wavfile.write(file,RATE,raw)
    return audio
