<div align="center">

# HabGeo

**面向生态位建模（MaxEnt / SDM）的生境锚定多模态标本去污染与地理配准软件**

[![CI](https://github.com/Jhe1004/HabGeo/actions/workflows/ci.yml/badge.svg)](https://github.com/Jhe1004/HabGeo/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](./LICENSE)
[![MaxEnt Ready](https://img.shields.io/badge/输出格式-MaxEnt%20直接可用%20CSV-0284c7)](#固定输出的标准结果文件)

**[English (README.md)](./README.md)** | **简体中文**

</div>

---

## 软件简介

**HabGeo**（`habgeo`）是一款**极简易用、模块职责高度明确**的独立开源 Python 软件包与本地可视化工作台，专门用于将混杂着各种空间噪声的原始生物分布记录（如 **GBIF** 原始下载表、馆藏无坐标数字化标本表、科考记录表）一键清洗并校准为**可直接拖入 `MaxEnt` 等生态位模型的高精度微生境坐标集**。

在植物生物地理学与保护生物学研究中，公开标本库数据长期面临两大顽疾：
1. **大量馆藏标本仅有粗略采集地文字（如县名、山名、沟谷名）而缺乏经纬度**；传统行政质心或地理编码器往往把高山、峡谷或荒漠专性种直接钉在县城政府驻地、公路或农田里；
2. **已带坐标的记录混杂严重微生境污染**：包括植物园/校园引种栽培点、保护物种地理隐私模糊网格点（`25–50 km` 取整）、以及采集者在山脚停车场或谷底公路记录的偏移 GPS。而纯文本大模型（Pure-Text LLM）仅凭地名“盲猜坐标”，无法看到真实地形与地表覆被，极易造成生态位包络严重虚胖。

**HabGeo** 在**无需用户准备任何本地 GIS 图层**的前提下，将**父级县界交集钳制**、**全球原生 30 m Copernicus DEM 连续微地形打分**与**像素级配准的双 1024×1024 光学卫星 + 矢量等高线多模态闭环视觉核验**融为一体，彻底解决标本去污染与微生境锚定难题。

---

## 核心设计亮点

- **零本地 GIS 环境门槛**：后台按需自动流式读取并本地断点缓存全球 **30 m Copernicus GLO-30 高程（DEM）**、**Esri 高清光学卫星影像**、**OpenTopoMap 地形图**与**行政区划边界**，无需手动下载几个 GB 的栅格底图，也无需注册任何地图 API 账号。
- **用户自带大模型 API 即可开箱运行**：原生兼容 **OpenRouter**（强烈推荐，一个 Key 即可任选 `Gemini`、`Qwen3-VL`、`GPT-4o`、`Claude` 等）、**Google Gemini 官方 API**、**阿里云百炼（DashScope）**、**OpenAI**，以及**本地私有化部署接口**（`vLLM / Ollama`，满足涉密或离线服务器需求）。
- **“极简预设卡片 + 研究者完全自主自定义”双轨生境先验体系**：
  1. **① 通用免填模式（`general`）**：一次处理上百个物种的混合标本表时无需填写任何物种参数——软件自动提取每张标签自带的海拔文字，确定性剔除栽培与隐私模糊记录，并在卫星影像上自动避开城镇建筑、农田、道路、矿坑与开放水体；
  2. **② 极简预设卡片（`preset`）**：只需选择 **1 种微地貌原型**（`cliff` 悬崖峭壁、`scree` 高山流石滩、`ravine` 深切溪谷、`wash` 荒漠浅冲沟、`montane_general` 山地/冰斗通用）并填入**海拔上下限**即可运行，同时支持一键结合植物志智能生成初稿；
  3. **③ 专家自主自定义 / 覆写模式（`custom` —— 充分尊重一线野外经验）**：对于不同物种，研究者亲身野外调查掌握的真实微生境往往比《植物志》记载更精准。HabGeo 允许用户用**中文或英文**完全自主添加、修改或覆盖：**海拔区间**、**30 m 坡度连续偏好曲线 `[最缓, 最优, 最陡]`**、**地形凹凸位置偏好（`TPI`）**、**高精度原始 GPS 原位保留最低坡度门槛**，以及**遥感与等高线正负面视觉判读标准**！
- **高精度野外 GPS 零位移保护**：对原始误差 `<= 250 m` 的高精度野外实测 GPS，只要通过首轮微生境视觉核验且符合 `30 m` 海拔与原位坡度门槛，严格按 **`0 m` 零位移原样保留**，绝不破坏珍贵的真实样点。
- **可视化网页 + 命令行双入口**：零代码用户直接运行 `habgeo ui` 打开双语网页工作台点选操作；服务器大批量跑数直接使用 `habgeo run` 多线程高并发运行。

---

## 四大清晰串行模块架构

HabGeo 坚持极致做减法，将整套算法解耦为职责极其纯粹的 **4 个串行模块**：

```mermaid
flowchart LR
    IN["原始 CSV / Excel 表格\n或直接输入 GBIF 学名"] --> M1["模块 1 · 标本分诊与去重\n(habgeo.triage)"]
    PRIOR["物种生境先验卡片\n通用免填 / 极简预设 / 专家自定义"] --> M2
    PRIOR --> M3
    M1 -->|"野生待核验\n唯一采集地签名"| M2["模块 2 · 地理锚定与 30m 地形渲染\n(habgeo.terrain_renderer)"]
    M2 -->|"像素级对齐双 1024x1024\n光学卫星 + 矢量等高线图"| M3["模块 3 · 多模态闭环视觉核验\n(habgeo.verifier)"]
    M3 -->|"最多 3 轮闭环重锚\n全部不符则淘汰"| M2
    M3 -->|"核验通过点位\n+ 淘汰原因记录"| M4["模块 4 · 置信度校准与导出\n(habgeo.exporter)"]
    M4 --> OUT1["*_maxent_ready.csv"]
    M4 --> OUT2["*_audit_full.csv"]
    M4 --> OUT3["*_visual_report.html"]
```

| 模块 | 源码文件 | 明确功能边界 |
| :--- | :--- | :--- |
| **模块 1 · 标本分诊与去重** | `habgeo/triage.py` | 自动识别 GBIF Darwin Core 或中英文自定义表头；确定性剔除植物园/校园栽培标本与地理隐私模糊点；对完全相同的采集地与坐标组合生成哈希签名（`sig_hash`）去重，并支持 `.jsonl` 断点续跑。 |
| **模块 2 · 地理锚定与 30m 地形渲染** | `habgeo/terrain_renderer.py` | 方位里程球面正算（如 `"康定北偏西 12 km"`）；父级县界多边形交集钳制（防止同名村镇跨省漂移）；`BoundedSemaphore` 高并发读取双线性插值 **30 m Copernicus DEM**；按预设或专家自定义地形曲线采样候选点 `A–D`；渲染无中心遮挡空心圆的双 `1024×1024` 卫星图与等高线图。 |
| **模块 3 · 多模态闭环视觉核验** | `habgeo/verifier.py` | 高精度原始 GPS 零位移保留核验；自适应多尺度缩放（宏观 `> 65 km` → 中观 `> 7.5 km` → 微观 `800×800 m`），最多 3 轮后验重锚；若所有候选点均不满足生境准则，严格输出 `REJECTED` 淘汰。 |
| **模块 4 · 置信度校准与导出** | `habgeo/exporter.py` | 计算正交可信度评分 $\text{Conf} = \sqrt{S_{\text{loc}} \cdot S_{\text{vis}}} \in [0, 1]$，一键导出 3 个标准结果文件与可复现先验归档卡片 `*_used_prior.yaml`。 |

---

## 安装方法

环境要求：**Python 3.9 及以上**（支持 `macOS`、`Linux` 与 `Windows`）。

```bash
git clone https://github.com/Jhe1004/HabGeo.git
cd HabGeo
pip install -e .
```

验证安装是否成功：

```bash
habgeo --help
habgeo prior --list
```

---

## 快速上手指南

### 方式一：本地可视化网页工作台（推荐零代码交互使用）

在终端输入一行命令启动本地双语工作台（右上角支持 **English / 简体中文** 一键切换）：

```bash
habgeo ui
```

浏览器将自动打开 `http://127.0.0.1:8765`，按页面 4 步引导即可完成全流程：
1. **步骤 1 · 配置视觉大模型 API**：选择接口平台（如 `OpenRouter`、`Gemini`、`阿里云百炼` 或本地接口），填入您的 API Key；
2. **步骤 2 · 导入待处理数据**：直接拖拽上传本地 `.csv` / `.xlsx` 表格，**或者直接输入物种拉丁学名一键从 GBIF 在线拉取原始记录**；
3. **步骤 3 · 设置物种生境认知**：自由切换 **「① 通用免填模式」**、**「② 极简预设卡片」** 或 **「③ 专家自主自定义 / 覆写」**（支持结合个人野外笔记智能生成初稿，并可一键导出/导入 `.yaml` 卡片）；
4. **步骤 4 · 实时预览与下载**：实时查看核验进度条与最新完成的双 `1024×1024` 卫星+等高线核验实景图，完成后一键下载全部结果文件。

---

### 方式三：免 API 密钥 AI 智能体技能模式（直接复用已有 AI 会员订阅）

如果您日常已经订阅了 **Claude Code**、**OpenAI Codex CLI**、**Gemini CLI / Antigravity** 或 **Cursor** 等具备看图能力的 AI 智能体，无需再单独申请或充值开发者 API Key！只需一行命令安装内置的 **HabGeo 智能体技能（Skill）**：

```bash
habgeo agent install-skill
```

（也可直接将仓库中的 `skills/habgeo/SKILL.md` 复制到项目的 `.claude/skills/habgeo/` 或 `.agents/skills/habgeo/` 目录。）

随后直接在对话中告诉您的 AI 智能体：
> *“使用 habgeo 技能帮我配准 `examples/sample_occurrences.csv` 中的槭叶铁线莲标本（cliff 陡崖预设，海拔 250–1300 米），结果输出到 `./agent_out`。”*

AI 智能体会自动在本地调用 `habgeo agent init` 筛除植物园与坐标模糊记录、下载 30 米 DEM 并生成像素对齐的 `1024×1024` 卫星影像与等高线图对，用智能体自带的视觉能力逐一核验并调用 `habgeo agent decide` 输出经核验的坐标表，全程**零额外 API 费用**。

---

### 方式二：命令行高并发批处理（`habgeo` CLI · 适合大批量 API 或本地开源模型）

配置环境变量（或在命令中直接加 `--api-key`）：

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

#### 1. 使用内置样例数据 30 秒跑通测试
```bash
habgeo run \
  -i examples/sample_occurrences.csv \
  -o ./demo_output \
  --prior examples/custom_expert_prior.yaml \
  --provider openrouter \
  --model "qwen/qwen3-vl-235b-a22b-instruct" \
  -w 4
```

#### 2. 直接根据物种拉丁学名从 GBIF 下载原始记录（可选）
```bash
habgeo fetch-gbif "Saussurea medusa" -n 500 -o saussurea_gbif_raw.csv
```

#### 3. 场景 A —— 多物种混合表通用免填去污染
```bash
habgeo run -i mixed_specimens.csv -o ./out_general -w 12
```

#### 4. 场景 B —— 专性物种【极简预设卡片】模式（仅需地貌原型 + 海拔上下限）
```bash
habgeo run -i saussurea_gbif_raw.csv -o ./out_saussurea \
  --species "Saussurea medusa" \
  --archetype scree \
  --elev-min 3500 --elev-max 5600 \
  -w 12
```

#### 5. 场景 C —— 研究者【自主自定义生境先验】模式（YAML 卡片或命令行直接覆写）

当您对目标物种生境的理解与《植物志》记载不同时，既可以编辑 `.yaml` 卡片，也可以结合自己的野外经验生成初稿，或直接在命令行指定参数覆盖默认设定：

```bash
# 结合您自己的野外调查笔记生成可自由编辑的 YAML 卡片（个人野外笔记优先级高于植物志！）：
habgeo prior --draft "Clematis acerifolia" \
  --field-notes "植物志描述偏宽；我野外调查确认该种绝不长在郁闭林下缓坡，仅见于海拔150-1350米的灰白色裸露石灰岩垂直崖壁裂隙" \
  -o my_clematis_prior.yaml

# 加载自定义卡片高并发运行：
habgeo run -i clematis_raw.csv -o ./out_clematis --prior my_clematis_prior.yaml -w 12

# 或者直接在命令行传入您的自定义 30m 坡度区间、TPI 与中文遥感判读准则：
habgeo run -i my_species.csv -o ./out_custom \
  --species "My specialist plant" \
  --archetype ravine \
  --elev-min 800 --elev-max 1600 \
  --slope-range 18,32,55 \
  --tpi valley_concave \
  --insitu-min-slope 12 \
  --positive-cues "必须位于红砂岩阴湿峡谷溪流两侧常绿阔叶林缘，等高线呈V字形深切沟谷，绝不能在阳旱松林山脊" \
  --negative-cues "城镇村落建筑、茶园梯田、人工杉木纯林、风电施工便道、开放水面"
```

---

## 物种生境先验卡片字段全览（`YAML` 参数说明）

用户自定义的每一个字段均拥有**最高优先级**，会直接覆盖基础地貌原型的默认值：

| 字段名 | 类型 | 可选值 / 格式示例 | 生态学与算法作用 |
| :--- | :--- | :--- | :--- |
| `species` | `str` | `"Clematis acerifolia"` | 目标物种拉丁学名 |
| `common_name` | `str` | `"槭叶铁线莲"` | 物种中文名或俗名（选填） |
| `mode` | `str` | `"general"` \| `"preset"` \| `"custom"` | 先验模式标记 |
| `archetype` | `str` | `"general_wild"`, `"cliff"`, `"scree"`, `"ravine"`, `"wash"`, `"montane_general"` | 基础微地貌原型 |
| `elev_min`, `elev_max` | `float \| null` | 海拔米数（如 `150`, `1350`） | 允许的自然海拔上下限（留空则自动读取每条标本标签上的海拔文字） |
| `slope_min`, `slope_opt`, `slope_max` | `float \| null` | 角度 `°`（如 `24.0, 45.0, 85.0`） | **自定义 30 m DEM 连续坡度打分曲线**（最缓允许坡度、最优峰值坡度、最陡坡度） |
| `tpi_preference` | `str \| null` | `"any"`, `"cliff_or_gorge"`, `"ridge_convex"`, `"valley_concave"`, `"flat_wash"` | **自定义微地形凹凸偏好**（不限、陡崖峡谷、山脊凸坡、沟谷阴坡、平缓浅冲沟） |
| `insitu_min_slope` | `float \| null` | 角度 `°`（如悬崖种填 `22.0`） | 高精度原始 GPS 原位零位移保留所需的最低 `30 m` 坡度门槛（防止把山脚停车场 GPS 当成崖壁原位点） |
| `habitat_description` | `str` | 中英文自然语言均可 | 研究者自主定义的物种真实生境综述（替代植物志概括描述） |
| `positive_visual_cues` | `str` | 中英文自然语言均可 | **直接注入视觉核验器**：`1024×1024` 卫星图空心圆内及等高线图必须具备的地表纹理与等高线特征 |
| `negative_exclusions` | `str` | 中英文自然语言均可 | **直接注入视觉核验器**：一旦落入或紧邻即严格判为淘汰（`NONE`）的干扰地物类型 |
| `natural_range_text` | `str` | 中英文自然语言均可 | 自然地理分布边界描述（拦截跨洲引种、植物园栽培或经纬度正负号录入错误） |
| `natural_bbox` | `[float × 4] \| null` | `[min_lon, min_lat, max_lon, max_lat]` | 选填自然分布经纬度外包框（如 `[113.0, 34.8, 116.8, 40.5]`） |

---

## 支持的大模型平台与输入表头兼容

### 支持的视觉大模型接口平台
| `--provider` | 对应环境变量 | 常用推荐 `--model` | 说明 |
| :--- | :--- | :--- | :--- |
| `openrouter` *(默认推荐)* | `OPENROUTER_API_KEY` | `google/gemini-2.5-pro`, `qwen/qwen3-vl-235b-a22b-instruct`, `openai/gpt-4o` | 一个账号即可调用全球主流闭源与开源旗舰多模态模型 |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-pro`, `gemini-2.5-flash` | Google 官方 Gemini 原生接口 |
| `dashscope` | `DASHSCOPE_API_KEY` | `qwen-vl-max`, `qwen2.5-vl-72b-instruct` | 阿里云百炼大模型服务平台（国内直连高速稳定） |
| `openai` | `OPENAI_API_KEY` | `gpt-4o`, `gpt-4.1` | OpenAI 官方接口 |
| `openai_compatible` | `HABGEO_API_KEY` *(可选)* | 本地模型名 + `--base-url http://localhost:8000/v1` | 支持实验室本地私有化部署的 `vLLM`、`Ollama` 等服务 |

### 自动识别的输入文件与列名
直接支持 **GBIF 原始下载文件**（制表符分隔的 `.csv` / `.tsv`）以及用户自建的 `.csv` / `.xlsx` / `.json` 表格，**无需手动修改列名**：
- **物种列**：`species`, `scientificName`, `taxon`, `物种`, `学名`
- **原始坐标与误差列（选填，缺失也可配准！）**：`decimalLatitude` / `lat` / `纬度`、`decimalLongitude` / `lon` / `经度`、`coordinateUncertaintyInMeters` / `误差`
- **采集地与标签生境列**：`country` / `国家`、`stateProvince` / `省`、`county` / `县`、`municipality` / `市`、`locality` / `采集地`、`verbatimLocality`、`verbatimElevation` / `海拔`、`habitat` / `生境`、`occurrenceRemarks` / `备注`

---

## 固定输出的标准结果文件

每次运行完成后，`--output-dir` 目录内固定产出职责极其明确的文件：

1. **`{prefix}_maxent_ready.csv`** —— **MaxEnt 直接可用分布点表**（仅含 `species, longitude, latitude` 三列纯净坐标并已做空间去重，可直接拖入 `MaxEnt`、`biomod2` 或 `ENMeval` 建模）；
2. **`{prefix}_audit_full.csv`** —— **全记录逐行审计溯源表**（完整记录每条标本的最终状态、去留原因、校准前后位移距离、`30 m` 海拔与坡度、正交置信度 `confidence_score` 以及 AI 对卫星/等高线图的观察依据）；
3. **`{prefix}_visual_report.html`** —— **单文件离线交互式抽检地图网页**（浏览器双击打开即可在高清卫星底图上点选任意样点，直观抽检其对应的双 `1024×1024` 光学卫星核验图与矢量等高线图）；
4. **`{prefix}_used_prior.yaml`** —— **本次运行锁定的生境先验卡片快照**（可直接作为论文补充材料公开，确保结果 100% 可重复）。

---

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源发布。
