# 微型机器人追踪系统

[English](README.md) · **简体中文** · [安装与运行](#安装与运行) · [私密反馈](https://docs.google.com/forms/d/e/1FAIpQLSdrw2TUuxfJl4pZ7hjx17J7G0UuLERHxyn4YRcWcM23tD3BMw/viewform?usp=pp_url&entry.116500054=Microrobot%20Tracking%20System&hl=en)

在显微视频中追踪多个微型机器人，测量它们移动的速度和距离。画一条已知长度的参考线来标定尺度，再标出样本，检查检测结果和轨迹，最后导出带标注的视频、图表和数据表。

在「示踪粒子均方位移 (MSD)」工作区，可以分析一段视频，也可以比较活藻组与静态对照组的运动。两个工作区都在本机运行。

程序默认显示英文。在顶部 **Language / 界面语言** 中选择 **中文** 即可切换。切换语言不会改变分析选项的内部取值。科学图表标签和导出数据列名保留英文，方便不同批次的数据对照。

点击「私密反馈」会联网打开 Google 表单。表单为英文，可以用中文填写。其他访客看不到你的回复，程序也不会附上视频、文件名或分析结果。

![合成图像中的粒子检测、运动轨迹与均方位移曲线](docs/preview.png)

*图中使用合成数据，展示 45 帧中 16 个移动光点的分析结果。左图是单帧检测结果，右图是运动轨迹，下方曲线显示均方位移随延迟时间的变化。*

## 安装与运行

[下载项目 ZIP](https://github.com/Neutralizer-0618/Microrobot-Tracking-System/archive/refs/heads/main.zip) 并解压。安装 Python 后，在包含 `requirements.txt` 的文件夹中打开 PowerShell，依次执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run micromotor_tracker/app.py
```

完成安装后，Windows 用户也可双击 `run_app.bat` 启动。

## 微型机器人追踪

1. 导入 MP4、AVI、MOV 或多帧 TIF / TIFF。检查帧率，必要时手动输入。程序显示总帧数、时长和尺寸。
2. 点击「帧率与标定」，在当前帧画参考线，输入实际长度并保存。标定适用于整个视频。
3. 可选用「选择分析区域」画一个矩形 ROI，并保存到整个视频。
4. 用橙色框标注微型机器人，用红色框标注碎屑、气泡等干扰物。可在不同帧补充样本，点击「拟合目标模型」。
5. 设置起止帧、阈值、面积和形状范围。点击「运行检测」，查看叠加图和检测表。
6. 设置轨迹连接距离、允许间隔的帧数和速度计算窗口，点击「运行追踪与运动分析」。
7. 核对轨迹和统计结果。标定后可按平均速率筛选。选择输出文件夹，导出标注视频、CSV 和图表。

## 示踪粒子均方位移

### 单视频分析

载入一段视频或多帧 TIFF，设置帧率和每像素对应的微米数。比例设为 0 时，均方位移以像素平方表示。选择代表帧，按需限制 ROI 或调整检测参数。点击「计算本视频的 MSD」，查看轨迹、均方位移曲线和汇总表，下载 CSV 或导出整套文件。

### 活藻组与静态组对比

分别载入活藻组视频和静态无藻对照视频。如果采集条件相同，可共用帧率和尺度标定。切换实验组，分别设定代表帧、ROI 和标注样本。给示踪粒子标注正样本，把藻类、聚集体和伪影标为负样本。

最初的应用场景是将 0.53 μm 聚苯乙烯示踪粒子视作衍射极限下的光斑。运行分析后可以对比两组代表帧、轨迹、空间速度热图和带标准差（SD）或均值标准误（SEM）的 MSD 曲线。

## 方法与指标

- **检测**结合阈值、背景扣除、轮廓、形态与尺寸筛选。可用已标注区域的亮度、纹理、圆度、宽高比、边缘等特征训练随机森林分类器。
- **追踪**根据质心位置进行匈牙利匹配，支持短时间缺帧插值和低置信度标记。
- **运动分析**包括速度、路径总长、净位移、轨迹时长、直线度、方向性和追踪帧数。群体汇总包括有效轨迹数、平均速率、中位速率、速率标准差和运动比例等。
- **MSD** 按实际帧号差计算延迟时间，默认排除插值行。可选用漂移校正。先计算每条轨迹的曲线，再跨轨迹汇总。

## 导出文件

每次导出会创建带时间戳的文件夹。具体文件取决于工作区和有效轨迹数量。

| 工作区 | 代表性文件 |
| --- | --- |
| 微型机器人追踪 | `per_frame_detections.csv`、`per_track_statistics.csv`、`population_summary.csv`、标定和参数 JSON、`annotated_tracking_video.mp4`、轨迹叠加图和速度分布图 |
| 单视频 MSD | `tracks.csv`、`per_track_msd.csv`、`msd_summary.csv`、`speed_observations.csv`、代表帧和 MSD 曲线 |
| 双视频 MSD | `active_tracks.csv`、`static_tracks.csv`、`msd_parameters.json`、两组的代表帧、轨迹、热图、MSD 对比图及 `msd_four_panel_figure.png` |

## 使用边界

目前 ROI 只支持矩形。分类器依赖用户标注的样本，目标密集重叠或经常被遮挡时，需要人工核对结果。TIFF 文件通常需要手动确认帧率。热图按像素划分网格，完成标定后按物理单位报告速率。MSD 分析假设成像尺度基本稳定，目前支持单视频或两组对比。

## 开发与测试

界面入口是 `micromotor_tracker/app.py`。检测、追踪、分析和导出模块在 `core/`，分类器在 `models/`，双语界面文案在 `utils/i18n.py`。在项目根目录运行测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
