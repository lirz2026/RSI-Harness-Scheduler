# RSI-Harness-Scheduler

本项目研究调度智能体如何根据推理超时率和训练吞吐量，自主修改观测条件、规则顺序与控制动作。包含模拟资源共享和真实 CPU 神经网络实验。

- [实验代码与复现指南](labs/README.md)
- [黑白报告 PDF](pdf/RSI-Harness.pdf)
- [LaTeX 源文件](LaTeX/main.tex)

## 复现

在 Python 3.12 环境从本仓库根目录执行

    cd labs
    python -m pip install -r requirements.txt
    python main.py --all
    python summarize.py

无需 GPU。模拟回放可重复，真实计时受系统负载影响。已归档的初次结果和第二次 CPU 记录分别保存在 labs/reference 和 labs/repeat。

## 文档

在 LaTeX 目录中使用完整 TeX Live 的 XeLaTeX 编译 main.tex 两次。正文内直接列出文献，references.bib 供导入使用。PDF 由相同内容另行排版生成，LaTeX 版分页可能不同。
