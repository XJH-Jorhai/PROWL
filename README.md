# PROWL | Wi-Fi 接收功率辅助室内重访定位

这里提供课程论文《Wi-Fi 接收功率辅助室内无人机重访定位的可行性研究》的代码、数据和复核入口。研究的问题是，在探索位姿与重访起点已知、接入点位置未知时，接收功率能否改善有漂移的里程计定位。飞行路线是仿真，实测是同一房间 35 个静止测点。频偏筛选无法独立确认发射机身份。

## 先复核论文数字

建议使用 Python 3.12。在仓库根目录运行以下命令。只需 NumPy 和 [core.zip](https://github.com/XJH-Jorhai/PROWL/releases/download/v1.0.0/core.zip)。把下载的压缩包放在 downloads 目录，保持文件名。已有 GitHub CLI 的用户可用第二行下载。

~~~sh
python -m pip install numpy
gh release download v1.0.0 --repo XJH-Jorhai/PROWL --pattern core.zip --dir downloads
python scripts/public_checks.py --archives downloads
~~~

脚本校验项目文件和归档的 SHA-256，按清单解压，遇到同名且内容不同的文件会停止。之后可直接运行 `python scripts/public_checks.py`。从 GitHub 下载源代码 ZIP 时请在解压目录中执行，保留文件的原始换行符。

- 表 1 汇总新增布局上的 9 组结果。表 2 从五种源位置对应的衰减场重算共同未测域 AUC，包含 13 个主柜格和 69 个其他格。表 3 从逐折预测和留出观测重算 MAE。脚本逐项比较三张表的 62 个数字。
- 复算 18 组地图、每组 11 条长路线上的位置误差，核对新增布局中 9 条预设和 90 条追加路线的配对结果。短程试验的 90 次重复共享 9 幅地图，不能当作 90 个独立房间。
- 从方形航线观测及功率图重算起点与拐角的残差，分别检验未校准、起点校准、仅保留地图偏差、仅保留起点噪声四种条件。起点参与位置误差统计，功率误差只统计后 48 步。
- 核对实测分段和频偏筛选、前导频响、柜前柜后功率差以及标称线损复算。此流程不连接无线电设备。

## 文件与实验的对应关系

|论文内容|主要文件或阶段|可复核内容|
|---|---|---|
|图 1|bank、trials、routes、course_replay|地图、观测、位置真值、粒子滤波与功率偏差|
|图 2|course_motion、course_anchor、course_diagnosis|定点和方形航线、起点校准及事后噪声拆分|
|图 3 和表 1|arena、trials、simulation、configs|双频同轨迹七种方法。PnP-B 为初始混合，PnP-S 增加软阈值及截距更新，PnP-SL 再加视距约束|
|图 4、5|comparison、stress、wide、wide_repeat、wide_maps、f/g/h/i、stable|视距与轨迹对照、AP 和带宽、重跑与训练复核|
|图 6、7|data/lab、course_replay、course_motion|频偏门控、功率差、按相对时序重估的六幅图及采集参数|
|图 8 和表 2、3|lab、cabinet、course_replay|完整场、覆盖掩码、源位置和交叉验证预测|
|补充数值|results、tables|逐次 CSV、标称补偿核对、三张表的数值行|

配置中的 A–C 为开发场景，D/E/F 对应错位隔墙、带柱通道、多门分区。场景字母后的整数是随机种子。各阶段目录和原始记录摘要在 `audit/runs.json`，归档成员、字节数及摘要在 `audit/files.json`。Git 中的 input 与 receipt 是为公开子集重建的索引，原始运行的提交号、输入和回执摘要用于与本地记录对照。原项目的提交不属于本仓库历史。

## 完整数据与图表重建

[版本 v1.0.0](https://github.com/XJH-Jorhai/PROWL/releases/tag/v1.0.0) 另有六份宽带复信道缓存，按开发场景及两轮追踪分别发布。historical.zip 收录早期九组结果与旧权重，和当前论文核验分开。四份历史脚本未找到与当时摘要完全匹配的版本，重跑结果存在差异。可将全部八个包放入同一目录后执行以下命令。

~~~sh
python scripts/public_checks.py --archives downloads --all
python -m pip install -r requirements.txt
python scripts/course_feedline.py --refit
python scripts/replot.py
~~~

制图默认在 Windows 用微软雅黑，在其他系统用 Noto Sans CJK SC。也可用环境变量 PROWL_FONT 指定已安装的中文字体。输出在 outputs/paper_course。公开版仅重画数值图，图 6 和图 7 不包含实拍。复算用了已保存的观测和估计场，无须重新训练。

算法位于 src/prowl_tomo，场景生成位于 simulation，阶段程序、仪器采集和离线分析位于 scripts。模型权重转成 NPZ 数值数组，键为参数名，训练记录另存。完整追踪和训练还依赖 Sionna RT、Mitsuba、Dr.Jit 或 PyTorch，各轮原环境版本见 audit/runs.json。原始工作单入口包含私有归档、硬件和本地 Git 校验，公开版只保证上述离线流程。采集代码仅供检查，未经实物配置与现场授权请勿运行。

## 实测数据与适用范围

- data/lab/gemini/points.csv 提供 140 段记录。segment 对应 frames.csv 中的检测，坐标从左下格 (1,1) 起算，每格 0.55 m。start_s 和 elapsed_s 为相对时间。east 是评价分区。gemini 是原有导出子目录名，数据来自接收机实际采集。
- 3,259 次前导检测包含频偏、增益扣除前后的相对功率及带内起伏。cfr.npz 按检测顺序保存 52 个有效子载波的前导频响。重复测点由 repeat.csv 和 repeat_frames.json 单列。信道 5 与 6 重叠，检测数不能等同于独立数据包数。
- 35 点采集使用 10 m RG142。固定测试天线直连。配置文件已据作者确认修正早期线型标注。标称补偿采用 [HUBER+SUHNER RG_142_B/U 第 2 页](https://static6.arrow.com/aropdfconversion/3313866f46646427cad8b52bba75c2651f9f3ce7/hubersuhnerrg_142_budatasheet.pdf#page=2) 的典型模型，频率 f 以 GHz 计，10 m 线损估计为 10 × (0.3956 √f + 0.0645 f) dB。表格沿用扣除接收增益的相对功率。补偿列另存，无法标定绝对 dBm。
- 原始连续 IQ 可能含第三方通信内容，仅在本地保留。公开的测量清单含波形摘要、读回参数及相对时序，可从前导结果开始复核。无法仅凭此包独立验证原始捕获或重新检测前导。未发布实验室及设备照片、带照片的论文文件、无线标识、绝对采集时间、设备序号及原项目历史。

作者负责研究选择、实验室测绘、硬件采集和论文审定。Gemini 参与方案讨论、早期撰稿、制图制表与结果解读。Codex（GPT）参与软件实现、实验计算、模拟评阅、修订、数据核查及此发布包的整理。表内结果可追溯到仿真输出、模型估计或接收机记录。工具核查不能替代独立复现。
