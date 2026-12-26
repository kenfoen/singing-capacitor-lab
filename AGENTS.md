# 发声电容实验台

## 项目简介
Windows 桌面程序，用于定频激励下的电容声信号采集、判读和导出。

## 技术栈
Python 3.12、Tkinter、NumPy、SciPy、scikit-learn、openpyxl 和 Windows waveIn。

## 目录结构
capacitor.py 为入口，adaptive_view.py 管理测量窗口，adaptive.py 和 dual_stop.py 管理分段判定。模型以 JSON 保存，测试文件以 test_ 开头。

## 开发规范
保持界面中文和黑白配色。修改后执行 python -m unittest discover。测量判定只能使用已采集的样本。

## 注意事项
勿提交真实录音、数据库、个人路径或密钥。模拟数据只能用作演示。不得把相对数字电平解释为声压级。
