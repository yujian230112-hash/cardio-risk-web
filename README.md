# 心筛 · 心血管体检数据分析

《数据可视化技术》课程项目。用公开体检样本分析分组差异、比较分类阈值，并展示单条示例记录的模型输出。


## 项目底稿与提交文件

本工程由小组原有的 `cardio-risk` 项目合并优化而成。原始 CSV、清洗数据、模型文件和部分源码沿用原文件。正式项目报告和 PPT 位于本目录。相邻的「原稿备查」目录保留历史图表、截图、汇报草稿和被更新前的文件，适合小组回查。

教师只收正式工程时，压缩本目录 `cardio-risk` 即可。运行网页时从本目录的 `app.py` 启动。

## 本地启动

解压后进入有 app.py 和 requirements.txt 的 cardio-risk 文件夹。已在当前 Python 环境安装依赖的 Windows 用户，可以直接在 PowerShell 执行 `python -m streamlit run app.py --server.port 8520 --server.headless true`。首次配置可参考已验证的 Python 3.12 环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8520 --server.headless true
```

macOS / Linux 用 `python3.12 -m venv .venv` 创建环境，再将后两行的 Python 路径改为 `.venv/bin/python`。浏览器打开 [http://localhost:8520](http://localhost:8520)。清洗数据、模型和测试快照随包提供，启动前无需重训。群体分析、个体演示和离线问答无需 API Key。

校园问答使用学校算力中心的 DeepSeek-V4-Pro。可在本机复制 `.env.example` 为 `.env`，把 `CARDIO_API_KEY_FILE` 指向提交包之外的密钥文件，也可以直接使用环境变量 `CARDIO_API_KEY`。勾选「使用校园大模型联网问答」后，模型生成检索词，从 MedlinePlus.gov 和 Europe PMC 获取公开健康主题和医学研究摘要，再综合回答并提供原文链接。设置环境变量 `BRAVE_SEARCH_API_KEY` 后，还会通过 Brave Search 检索国家卫健委、世界卫生组织等权威机构网页。体检指标由本地计算，外部检索使用通用科普关键词。在线服务不可用时使用本地指南。提交压缩包时排除本机的 `.env`。

可先在老师提供的「学生使用包」中运行 `python test_model.py` 验证校园接口。网页使用与示例一致的对话地址、模型、Bearer 鉴权、非流式请求和连接／读取超时。收到 HTTP 429 时结束当前调用，稍后可手动重试。

如浏览器仍打开旧版，先在原来的终端按 `Ctrl+C` 停止服务，再到新版 `cardio-risk` 目录执行启动命令。网页运行中编辑源码时，重启服务即可应用修改。

## 演示顺序

1. 打开「群体洞察」，演示性别、年龄、BMI 筛选。清空一个筛选项可触发无样本提示，点击「重置筛选」恢复。
2. 「图表分类」提供样本概览、指标关系、分布与生活方式及固定测试集，共 11 张交互图。「指标关系」在同一页依次显示散点图、相关矩阵和比例热力图。散点图最多显示 500 条筛选样本，两张热力图使用全部筛选样本。小提琴图每组最多使用 600 条。切换至「固定测试集」，将阈值从 18% 调到 50%，比较召回率、误报率及判阳性人数。
3. 打开「个体演示」，用默认示例值提交，查看模型概率和相对全量样本的指标偏离。
4. 在「智能问答」输入「20 岁，身高 162，体重 90 斤，心率偏快」，查看本地 BMI 计算、需要补充的心率数据和引用资料。可通过「指标与指南」浏览更多科普资料。

## 复现命令

在项目根目录使用已经安装依赖的 Python。重训前请备份 models/ 和 data/processed/。

```bash
python scripts/06_apptest.py
python scripts/01_clean.py
python -m src.stats
python scripts/02_train.py
python scripts/04_validate_model.py
python -m src.rag
python -m src.explain
python scripts/07_export_figures.py
```

项目报告.md 记载数据来源、实验、图表和局限。汇报PPT.pptx 含讲者备注。提交前请在报告和 PPT 封面填写组员姓名与学号。

[原始 CSV 下载](https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/mlbootcamp5_train.csv) · [字段与标签说明](https://mlcourse.ai/book/topic02/assignment02_analyzing_cardiovascular_desease_data_solution.html)
