# PROWL 复算指南

[返回项目首页](README.md)

## 核对四张表

本版沿用 [core.zip](https://github.com/XJH-Jorhai/PROWL/releases/download/v1.1.0/core.zip) 和 [revisit.zip](https://github.com/XJH-Jorhai/PROWL/releases/download/v1.1.0/revisit.zip)。在当前仓库根目录执行。建议用 Python 3.12，下载也可用浏览器完成。解压源码时保留原始换行，两个数据包放入 downloads，保留 ZIP 文件。

~~~sh
python -m pip install numpy
gh release download v1.1.0 --repo XJH-Jorhai/PROWL --pattern core.zip --pattern revisit.zip --dir downloads
python scripts/public_checks.py --archives downloads
python scripts/course_guard_report.py --archives downloads
~~~

第一条检查命令验证源码和旧归档摘要，重算表 2–4 的 62 个数字。第二条验证新增归档，按保存坐标重算 1,638 组中 10 种方法的整轨、终点及最大位置误差，核对表 1 的 100 个数字。遇到同名但内容不符的文件会停止。已解包后可以省略两条命令的 `--archives downloads`。

- 表 2 汇总新增布局的 9 组双频结果。表 3 用五种源位置对应的衰减场重算共同未测域 AUC，含 13 个主柜格和 69 个其他格。表 4 从逐折预测和留出观测重算 MAE。
- 复算 18 组地图、每组 11 条长路线上的位置误差，核对新增布局中 9 条预设和 90 条追加路线的配对结果。短程试验的 90 次重复共享 9 幅地图，不能当作 90 个独立房间。
- 从方形航线观测及功率图重算起点与拐角的残差，分别检验未校准、起点校准、仅保留地图偏差、仅保留起点噪声四种条件。起点参与位置误差统计，功率误差只统计后 48 步。
- 核对实测分段和频偏筛选、前导频响、柜前柜后功率差以及标称线损复算。此流程不连接无线电设备。

## 重建首页动图

先按上节核对并解包两份数据。使用 Python 3.12、NumPy、SciPy、Matplotlib、Pillow 和中文字体。以下命令全部离线运行，结果写入 `outputs/readme/`。

~~~sh
python -m pip install -r requirements.txt pillow
python scripts/prefix_replay.py
python scripts/course_gifs.py
~~~

只需图 7 时，可把后两条命令改为 `python scripts/prefix_replay.py --lab-only` 和 `python scripts/course_gifs.py --only cabinet`。图 2 单独运行 `python scripts/course_gifs.py --only layouts` 即可。完整复算会用至多三个进程分别处理三个仿真场景。绘图默认查找微软雅黑、Noto Sans CJK SC 等字体，也可用 `PROWL_FONT` 和 `PROWL_FONT_BOLD` 指定字体文件。

### 图 7 的 35 个实测阶段

[逐点统计](results/cabinet35.csv) · [原始六阶段统计](results/cabinet_progress.csv) · [测点顺序](results/lab_sequence.csv)

按信道 1 相对时间排序。第 n 帧只使用前 n 点的前导检测，重估频偏窗、各点功率、距离模型和 RTI。直线连接参考位置 AP-2 和测点，表示几何关系。给定位置不代表已确认发射源身份。主柜虚线框仅供对照。图 7 和图 3 的 RTI 采用不同的参考功率估计方式。

前两步的距离回归残差自由度为零。CSV 保留浮点运算产生的极小数值，峰位留空。第 14 点全图峰值约 5.03 dB/m，颜色截于 4 dB/m，峰值标注和 CSV 保留截色前的数值。脚本逐格核对第 10、15、20、25、30、35 点与 `course_motion/prefixes.npz`，末帧另与图 8 给定 AP-2 的 RTI 场核对，绝对容差 1e-9 dB/m。

### 图 1 和图 2 的逐步定位

[图 1](media/revisit.gif) 使用 `d101_revisit.csv` 的 97 个位置，按 `trials` 和 `guard_v11` 的坐标重算误差。左图背景是探索结束后的固定衰减场。Y 标记对应第 41 步，逐源对照见 [d101_filter.csv](results/d101_filter.csv)。

[图 2](media/layouts.gif) 上排取各场景首个种子的 `loop_0_biased`，展示 3 m 边长方形航线，三角为 AP 真值，空心点为起点。下排将 9 张地图各 10 次 `fresh` 复核的欧氏距离误差按步取算术平均。表 1 先按整条轨迹计算 RMSE 再取均值，和下排逐步均值口径不同。定点与方形结束后保持末帧，未增加观测。

### 图 3 的仿真回放

[逐次成像](media/reconstruction.gif) · [七种方法的终态对照](media/methods.gif)

三种场景沿用论文图 3 的双频探索路线、AP 坐标和噪声种子。程序校验路径、AP 和带噪功率的归档摘要。每一帧只取截至该位置的观测和已访区域。几何核矩阵可预计算，每次求解只索引当前前缀对应的行列。墙体真值只用于显示与评价。

- RTI 在当前已有的不同接收位置上重新进行三折交叉验证。前两帧不显示估计。程序在第 3、17、61、121、181、241 次采样对照原版完整求解器，末帧再与归档逐格比对。
- IkV 每次从当前已有样本重算，灰色 0.5 表示中性评分。显示占用评分，不与 RTI 的 dB/m 数值比较。末帧逐格核对。
- 七方法对照按场景切换，均为第 241 次采样后的归档结果。程序重算未访格 AUC，并与归档指标及 [CSV](results/scene_comparison.csv) 核对。没有为其他五种方法构造中间结果。

图 7 每 100 毫秒显示一个测点，图 1、图 2 和图 3 的探索回放每 50 毫秒显示一步。每张动图从首帧到末帧都使用固定间隔，未插值补帧。七种方法的终态对照每 5.2 秒切换一个场景。播放时间不代表采集或计算耗时。字体、颜色量化和库版本可影响像素及文件摘要。

## 论文中的三个复核问题

- 第 5.5 节。运行 `public_checks.py` 时调用 [布点复算程序](scripts/course_sampling_check.py)，用图 7 的 [35 点格坐标](results/lab_sequence.csv) 和图 8 的 `fields.npz` 对照[参考输出](results/sampling_check.json)。解包后也可单独运行 `python scripts/course_sampling_check.py`。五种估源设定共同覆盖的 82 个未测格含 13 个主柜格。按测点密度、离估计源距离和上包络 n = 2 的 RTI 排序，AUC 分别为 0.973、0.999 和 0.874。距离使用功率估得的源位置，共同评价域也依赖估源。897 个格对共享像素。
- 密度评分仅用测点坐标，距离衰减尺度为 1.30 m。给定 2 × 8 格大小，排除含测点的窗口后，密度和 RTI 都从 93 个窗口中选中主柜。保留全部 318 个窗口时，密度法中心偏离 1.23 m，RTI 仍命中。此项事后对照提示布点可能影响显影，不能将峰位完全归因于布点，也不足以证明恢复了柜形。
- 第 5.3 节。以 10 点预算下柜后 14 格的平均绝对误差为准，A、R、Q 分别代表功率变化选点、随机选点和事后配平柜后点数的随机选点。差额由 A−R 变成 A−Q，缩小比例为 (Q−R)/(A−R)。未筛选和筛选后分别缩小 85.3% 和 66.5%。配平使用分区标签。
- 第 4.7 节。下方完整核验命令加 `--all` 后读取混合走廊的六源信道和首峰估计。在理想频响、320 MHz 仿真条件下，9,806 条参考非零链路中有 2,396 条高出参考值逾 6 dB。参考值为直达或纯透射路径的功率和，不能直接解读成最早到达路径的功率。
- [图 1 逐步记录](results/d101_revisit.csv)和[重访配对统计](results/guard_transitions.csv)分别由制图和表 1 核验程序生成。图 3 的双频联合成像在同一测点使用两频段功率，定位时保留分频段观测。

## 重访定位的配对试验

定点、边长 3 m 的方形和 24 m 长航线分别注入累积 1、1、2 m 固定偏置。各自另设无固定偏置、仅有逐步随机误差的对照。每次均共用真值、模拟功率与里程计。从已知起点算位置 RMSE，包含起点，逐次等权。各次结果共用 9 幅 2.4 GHz 盲估地图。修订前后的运动条件与判据分别见 [初始方案](experiments/course-guard.md) 和 [修订记录](experiments/course-guard-extension.md)。

|修订后复核，有固定偏置，每行 90 次|里程计 (m)|原功率 PF (m)|仅运动 (m)|联合 (m)|
|---|---:|---:|---:|---:|
|定点|0.581|1.027|0.012|0.012|
|方形航线|0.581|0.707|0.171|0.174|
|等步长长航线|1.157|0.912|0.131|0.127|
|随机步长长航线|1.162|0.644|0.297|0.238|

在最初 918 组中，单一步长版在有偏交替步长时的均值为 0.723 m，劣于原功率 PF 的 0.517 m。看过结果后加入前缀步长分组、非零偏置质量门槛和静止段保持，再抽取 720 组位置和航线复核。复核沿用原布局、信道和地图，随机步长与等步长共享空间路线。主要收益来自运动约束。随机步长有偏时，加入功率相对仅运动平均减少 5.8 cm（按未舍入值），64 条改善、26 条变差。复核方形的均值略增。合看两批无固定偏置结果，相对原始里程计有 22/819 次恶化，最差增加 5.86 cm。所有试验均为仿真，慢行、持续变速或时变偏置下的效果尚未验证。

在原 9 条预设及 90 条追加有偏长航线上，以原无功率 PF 为参照，原功率 PF 改善的 88 条均保持优势，其余 11 条也改善。联合修正仍有 2 条不及原功率 PF。核验脚本生成的 `outputs/paper_course/guard_transitions.csv` 按组给出两种参照下的逐轨改善保留数、退化数及最大增量，阈值为 1e-10 m。

解包后，`outputs/experiments/guard_v11` 中 dev1 保存开发集选权重结果，run1 保存首轮结果，final1 同时保存原组与复核组。逐轨结果在 pairs.csv，单位为米。set 区分 original 与 fresh。raw 为里程计，off、old 为不含和含功率的原粒子滤波，anchor 为原滤波逐源平移功率图，motion、radio、joint 为第一版的运动、无线打分与联合对照，matched、open、guard 为修订后的仅运动、去门槛及完整方法。后两组仍使用静止判据。guard 与 matched 的差异涵盖功率打分及静止时的功率稳定性检查。指标摘要在 metrics.json。NPZ 数组键例如 `fresh_variable_0_biased_guard`，改后缀为 truth、obs、raw 可取同组真值、功率及里程计。

### 从冻结地图和观测重新运行

完成上面的两条核验命令后，以下步骤另写 dev2、run2 和 final2。目录已存在时请给三条命令换用同一个未用编号，避免覆盖。无需设备、重新追踪或训练。可将 final2/pairs.csv 和 metrics.json 与 final1 逐项比较，浮点库不同可能影响滤波重采样。

~~~sh
python -m pip install -r requirements.txt
python scripts/course_guard.py dev --attempt 2
python scripts/course_guard.py run --attempt 2 --dev 2
python scripts/course_guard_extension.py --attempt 2 --base 2
~~~

## 文件与实验的对应关系

|论文内容|主要文件或阶段|可复核内容|
|---|---|---|
|图 1|bank、trials、routes、course_replay、guard_v11|地图、观测、位置真值、粒子滤波与功率偏差|
|图 2 和表 1|guard_v11、course_motion、course_anchor、course_diagnosis|定点和不同航线、逐步误差、两轮修订、起点校准及噪声拆分|
|图 3 和表 2|arena、trials、simulation、configs|双频同轨迹七种方法。PnP-B 为初始混合，PnP-S 增加软阈值及截距更新，PnP-SL 再加视距约束|
|图 4、5|comparison、stress、wide、wide_repeat、wide_maps、f/g/h/i、stable|视距与轨迹对照、AP 和带宽、重跑与训练复核|
|图 6、7|data/lab、course_replay、course_motion|频偏门控、功率差、按相对时序重估的六幅图及采集参数|
|图 8 和表 3、4|lab、cabinet、course_replay|完整场、覆盖掩码、源位置和交叉验证预测|
|补充数值|results、tables|逐次 CSV、标称补偿核对、四张表的数值行|

配置中的 A–C 为开发场景，D/E/F 对应错位隔墙、带柱通道、多门分区。场景字母后的整数是随机种子。各阶段目录和原始记录摘要在 `audit/runs.json`，归档成员、字节数及摘要在 `audit/files.json`。Git 中的 input 与 receipt 是为公开子集重建的索引，原始运行的提交号、输入和回执摘要用于与本地记录对照。新增的 revisit.zip 单独在 audit/revisit.json 登记，保留实际运行记录，明确列出公开版转换的三个旧索引。原项目的提交不属于本仓库历史。

## 重建全部数值图

[版本 v1.0.0](https://github.com/XJH-Jorhai/PROWL/releases/tag/v1.0.0) 另有六份宽带复信道缓存，按开发场景及两轮追踪分别发布。historical.zip 收录早期九组结果与旧权重，和当前论文核验分开。四份历史脚本未找到与当时摘要完全匹配的版本，重跑结果存在差异。需要核验全部缓存时，将七个补充包与本版两个包放在同一目录。

~~~sh
gh release download v1.0.0 --repo XJH-Jorhai/PROWL --pattern "wide*.zip" --pattern historical.zip --dir downloads
python scripts/public_checks.py --archives downloads --all
python scripts/course_guard_report.py --archives downloads
python -m pip install -r requirements.txt
python scripts/course_feedline.py --refit
python scripts/replot.py
~~~

制图默认在 Windows 用微软雅黑，在其他系统用 Noto Sans CJK SC。也可用环境变量 PROWL_FONT 指定已安装的中文字体。输出在 outputs/paper_course。公开版仅重画数值图，图 6 和图 7 不包含实拍。复算用了已保存的观测和估计场，无须重新训练。

图 1(a–d) 的 `outputs/paper_course/d101_revisit.csv` 用同一行对齐位置真值、三个 AP 的功率与三种方法的误差。`marker` 列标出 P、Q、Y。保留原列顺序，末尾补上 AP 1、2 的无噪功率、含噪观测、真值位置处的地图预测及联合修正误差。97 个位置包含起点。第 1–96 步的 288 个观测均与滤波记录逐项核对。

回放图 `outputs/paper_course/step41.png` 对应图 1(d) 青绿色的功率 PF 曲线，紫色为联合修正。在同一步、同一批粒子上分别移除一项功率观测，结果见 `d101_filter.csv`。图中的右侧区域（横坐标大于 11 m）只用于事后统计权重。

算法位于 src/prowl_tomo，场景生成位于 simulation，阶段程序、仪器采集和离线分析位于 scripts。模型权重转成 NPZ 数值数组，键为参数名，训练记录另存。完整追踪和训练还依赖 Sionna RT、Mitsuba、Dr.Jit 或 PyTorch，各轮原环境版本见 audit/runs.json。原始工作单入口包含私有归档、硬件和本地 Git 校验，公开版只保证上述离线流程。采集代码仅供检查，未经实物配置与现场授权请勿运行。

## 实测数据与适用范围

- data/lab/gemini/points.csv 提供 140 段记录。segment 对应 frames.csv 中的检测，坐标从左下格 (1,1) 起算，每格 0.55 m。start_s 和 elapsed_s 为相对时间。east 是评价分区。gemini 是原有导出子目录名，数据来自接收机实际采集。
- 3,259 次前导检测包含频偏、增益扣除前后的相对功率及带内起伏。cfr.npz 按检测顺序保存 52 个有效子载波的前导频响。重复测点由 repeat.csv 和 repeat_frames.json 单列。信道 5 与 6 重叠，检测数不能等同于独立数据包数。
- 35 点采集使用 10 m RG142。固定测试天线直连。配置文件已据作者确认修正早期线型标注。标称补偿采用 [HUBER+SUHNER RG_142_B/U 第 2 页](https://static6.arrow.com/aropdfconversion/3313866f46646427cad8b52bba75c2651f9f3ce7/hubersuhnerrg_142_budatasheet.pdf#page=2) 的典型模型，频率 f 以 GHz 计，10 m 线损估计为 10 × (0.3956 √f + 0.0645 f) dB。表格沿用扣除接收增益的相对功率。补偿列另存，无法标定绝对 dBm。
- 原始连续 IQ 可能含第三方通信内容，仅在本地保留。公开的测量清单含波形摘要、读回参数及相对时序，可从前导结果开始复核。无法仅凭此包独立验证原始捕获或重新检测前导。未发布实验室及设备照片、带照片的论文文件、无线标识、绝对采集时间、设备序号及原项目历史。

## 作者与 AI 分工

作者负责研究选择、实验室测绘、硬件采集和论文审定。Gemini 参与方案讨论、早期撰稿、制图制表与结果解读。Codex（GPT）参与漂移估计与试验设计、软件实现、实验计算、模拟评阅、修订、数据核查、此发布包的整理及基于归档数据的动图脚本编写。表内结果可追溯到仿真输出、模型估计或接收机记录。工具核查不能替代独立复现。

## 版本说明

终稿在正文中引用 [v1.1.5 代码](https://github.com/XJH-Jorhai/PROWL/tree/v1.1.5) 和 [v1.1.0 数据](https://github.com/XJH-Jorhai/PROWL/releases/tag/v1.1.0)。提交后补充的 v1.1.6 公开了第 5.5 节的复算程序与参考输出，补齐图 1 三条链路及逐组配对统计的 CSV，增加第 4.7 和 5.3 节的直接核验。没有新增采集、训练或仿真，原标签和数据包保持不变。
