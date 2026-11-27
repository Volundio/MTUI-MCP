# MTUI-MCP — `manga-translator-ui` 翻译后精修 MCP 服务

专为 **[hgmzhn/manga-translator-ui](https://github.com/hgmzhn/manga-translator-ui)** 打造的 **Model Context Protocol (MCP)** 服务，让具备多模态视觉与推理能力的 AI Agent（**Antigravity**、**Codex**、**Claude Code**、**Cursor** 等）能够在 `manga-translator-ui` 完成漫画初翻后无缝介入，自动化执行：

1. **译文校对与术语统一**（整话台词按漫画阅读顺序提取、漏翻假名/韩文检测、术语表读写、跨页批量替换）
2. **图片修复检查与补充（消字补擦 & 误擦还原）**（CV 自动检测气泡残字/漏擦假名、像素级坐标标尺放大镜、`lama_large` / `lama_mpe` 增量局部 GPU 修复、误擦分镜框线/网点原图无损像素还原、仿制贴片 `paste_overlays`）
3. **专业嵌字排版与富文本精修**（字号大小、字体选择与生僻字缺字预检、`richtext.v1` 行内加粗/斜体/着重号/Ruby 注音/TCY 纵中横/双层描边/发光、自动吸取原图字色与描边色、横竖排切换、多框对齐分布、**100% 由 Agent 结合语义与气泡视觉自行判断断句**、原生 Qt6 离屏重渲染与分层 PSD 导出）

---

## 🏗️ 架构设计与工程契约对齐

`MTUI-MCP` 深度对齐 `manga-translator-ui` 的底层数据结构与编辑器契约，确保 **Agent 修改后的工程在 `manga-translator-ui` 可视化编辑器中打开 100% 兼容、渲染逐像素一致**：

```text
Antigravity / Codex / Claude Code  ──(MCP STDIO JSON-RPC + Multimodal ImageContent)──▶  mtui-mcp (轻量主进程)
                                                                                          │
        ┌─────────────────────────────────────────────────────────────────────────────────┴──────────────────────┐
        ▼ (毫秒级本地直通处理)                                                                                    ▼ (127.0.0.1 常驻热进程 RPC)
  - 双向路径解析 (原图 / manga_translator_work / translation_map.json / -translated)                  MTUI Warm Engine Worker (MTUI .venv)
  - 原子级 JSON 读改写 (全量保留 mask_raw / upscale_ratio / overlays 等元数据)                         - Qt6 Offscreen 字体引擎与原生 ExportService 渲染
  - 自动快照备份与一键回滚 (.mtui_mcp_snapshots / initial_before_mcp)                                  - lama_large / lama_mpe 局部增量裁窗 GPU 修复 (<1s)
  - richtext.v1 严格构建与多段差量样式同步 (保留未改字符的 Ruby/TCY/加粗/变色)                           - 锁定禁用一切原生自动换行，100% 忠实渲染 Agent 决定的 `\n` 断句
  - QA 审计 (漏翻假名 / 孤字行首标点 / 字体 cmap 缺字检测 / CV 气泡残墨检测)                             - 单框重跑 OCR / 翻译器 / 完整 CLI 翻译流水线
  - 带世界像素坐标标尺 (X, Y) 的多模态三联对比图与区域放大镜 (Loupe)                                     - 分层可编辑 Photoshop (.psd) 导出
```

### 关键底层细节保障
- **严守全量保留写回**：修改 `manga_translator_work/json/<name>_translations.json` 时采用临时文件原子替换（`tempfile` + `os.replace`），完整保留 `mask_raw`、`mask_is_refined`、`original_width/height`、`upscale_ratio`、`colorizer`、`last_export_dir`、`paint_overlay`、`stamp_overlay` 与 `paste_overlays`。
- **真正的富文本样式协议（`richtext.v1`）**：`manga-translator-ui` 渲染器中区域级 `bold`/`italic`/`underline` 属于历史未消费字段，真正生效的加粗、斜体、下划线、删除线、着重号、Ruby 注音、TCY 纵中横、外描边与发光全部通过 `translation_rich`（`richtext.v1`）驱动；`MTUI-MCP` 内置完整的 `richtext.v1` 校验生成与纯文本修改差量同步器。
- **STDIO 零污染隔离**：所有重量级 C++/CUDA/Qt6/OpenCV 调用均运行在独立受控子进程（通过 `127.0.0.1` 随机端口 + 256-bit 会话令牌通信），彻底杜绝底层库日志污染 MCP `stdout` 通道，且常驻预热后单页重渲染仅需 **0.15s ~ 0.4s**。

---

## 🚀 快速安装与配置

### 1. 安装依赖

```powershell
cd D:\Antigravity\MTUI-MCP
uv sync
```

验证环境与 `manga-translator-ui` 引擎连接：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\verify_setup.ps1
```

### 2. 接入 Antigravity

将以下配置加入 Antigravity 的 MCP 配置文件（参考 [mcp_config.example.json](mcp_config.example.json)）：

```json
{
  "mcpServers": {
    "mtui-mcp": {
      "command": "D:/Antigravity/MTUI-MCP/.venv/Scripts/mtui-mcp.exe",
      "args": [
        "--mtui-root",
        "D:/Github_Open/manga-translator-ui"
      ],
      "env": {
        "MTUI_ROOT": "D:/Github_Open/manga-translator-ui",
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### 3. 接入 OpenAI Codex (`~/.codex/config.toml`)

将以下片段加入 `~/.codex/config.toml`（参考 [codex_config.example.toml](codex_config.example.toml)）：

```toml
[mcp_servers.mtui-mcp]
command = "D:/Antigravity/MTUI-MCP/.venv/Scripts/mtui-mcp.exe"
args = ["--mtui-root", "D:/Github_Open/manga-translator-ui"]
startup_timeout_sec = 30
tool_timeout_sec = 300

[mcp_servers.mtui-mcp.env]
MTUI_ROOT = "D:/Github_Open/manga-translator-ui"
PYTHONUTF8 = "1"
```

---

## 🧰 MCP 工具一览（共 23 个工具 + 2 个工作流 Prompt）

### 一、环境、目录与字体发现
| 工具名 | 功能说明 |
| :--- | :--- |
| `mtui_status` | 检查/动态配置 `MTUI_ROOT`、Python 环境、GPU/CUDA 状态与当前默认配置，支持预热渲染进程 |
| `mtui_list_pages` | 按漫画自然页序扫描目录（支持直接传入生肉目录或 `-translated` 成品目录），汇总 JSON/修复图/成图状态 |
| `mtui_list_fonts` | 列出 `fonts/` 自定义漫画字体与系统字体，支持 CJK 筛选及 **`check_text_glyphs` 缺字（豆腐块）预检** |

### 二、译文校对、自动化 QA 审计与多模态视觉巡检
| 工具名 | 功能说明 |
| :--- | :--- |
| `mtui_get_page_details` | 获取单页所有文本框的原文、译文、富文本、字号、字体、颜色、描边、方向、角度、坐标等完整结构 |
| `mtui_chapter_script` | 按日漫右起（`rtl`）或条漫左起（`ltr`）阅读顺序提取整话双语台本，供 Agent 一次性通读校对 |
| `mtui_qa_audit` | 自动扫描漏翻假名/韩文、OCR 低置信度、行首标点/单字寡行、横竖排比例错配、字体缺字及 **CV 气泡残字检测** |
| `mtui_inspect_page_visual` | 生成带像素标尺的整页视觉对比图（`side_by_side` / `inpaint_check` 三联图 / `annotated_rendered`）并内联返回 `ImageContent` |
| `mtui_inspect_region_visual` | 生成指定区域的 **三联高清放大镜（原图 \| 修复底图+红框蒙版 \| 渲染成图）**，外框印有精确世界像素坐标 `(X, Y)` |

### 三、排版修改、富文本样式与 Agent 自主断句
| 工具名 | 功能说明 |
| :--- | :--- |
| `mtui_update_regions` | 批量修改区域译文与 **Agent 自主判断的 `\n` 断句**（后端强制锁定禁用原生自动换行）、字号（或增减偏移）、字体、字色/描边色（支持自动吸取原图颜色）、描边粗细、横竖排、对齐、行距/字距、中心位移与旋转角，支持 `region_uid` 稳定定位与 `expected_revision` 并发保护 |
| `mtui_style_region_richtext` | 构建严格 `richtext.v1` 富文本：整框或按子串/正则局部应用 **加粗、斜体、着重号、Ruby 注音、TCY 纵中横、字色、缩放、双层描边、发光、位移旋转**，或一键应用 `rich_text_rules.yaml` |
| `mtui_align_regions` | 多框左/中/右/顶/底对齐与水平/垂直等距分布 |

### 四、图片修复补充、蒙版精修与区域增删合并
| 工具名 | 功能说明 |
| :--- | :--- |
| `mtui_edit_mask_and_inpaint` | 按世界像素坐标添加矩形/多边形/画笔蒙版或按框膨胀（擦除漏擦假名/拟声词），或擦除蒙版（**无损还原被误擦的分镜框线/背景原图**）；支持 `neural`（GPU `lama_large`/`lama_mpe` 局部增量修复）、`solid_fill`（纯色气泡瞬时填充）、`telea`/`ns` |
| `mtui_add_region` | 补加漏检气泡/拟声词区域，自动提取文字墨迹蒙版、修复底图并嵌字渲染 |
| `mtui_delete_regions` | 删除误检的非文字区域，并自动清除对应蒙版、恢复原图画面像素 |
| `mtui_merge_regions` | 将同一气泡被拆碎的多个检测框合并为单个干净区域 |
| `mtui_manage_paste_overlays` | 管理 `paste_overlays` 贴片图层，内置 **`add_clone_patch` 羽化仿制印章克隆修补** 与外部 PNG 贴片叠加 |

### 五、整话批处理、术语表、快照回滚与后端重渲染
| 工具名 | 功能说明 |
| :--- | :--- |
| `mtui_batch_edit_chapter` | 整话范围条件筛选、正则/纯文本替换（自动保留富文本样式）与排版参数批改，支持 `dry_run` 预览 |
| `mtui_manage_glossary` | 读写 `dict/*.yaml`（人名/地名/组织/物品/技能/生物术语表与自定义 `system_prompt`）及 `.txt` 词典 |
| `mtui_snapshots` | 查看、手动创建或一键回滚快照（首次修改任意页面前自动生成 `initial_before_mcp` 基线备份） |
| `mtui_render_pages` | 调用原生 Qt6 离屏渲染引擎重渲染单页或整话成图，支持 `export_psd=True` 同步导出分层可编辑 PSD |
| `mtui_ocr_or_translate_regions` | 对指定区域或自定义坐标框重跑原生 OCR 模型与翻译器 |
| `mtui_run_translation_pipeline` | 对尚未翻译的生肉图片或文件夹直接触发 `manga_translator local` 翻译流水线 |

---

## 💡 推荐给 Agent 的提示词示例

在 `manga-translator-ui` 完成翻译（确保开启了默认的“**图片可编辑 / 保存文本**”选项）后，只需对 Antigravity 或 Codex 说：

> 请使用 `mtui-mcp` 检查并精修 `D:\Manga\第01话`：
> 1. 先跑 QA 审计和整话剧本提取，校对译文错漏、统一角色名与人称代词；
> 2. 检查每页消字与嵌字视觉效果，用 `mtui_edit_mask_and_inpaint` 把漏擦的假名/标点擦干净，把误擦的画面线条还原；
> 3. 优化对白和拟声词的字体选择、字号大小、颜色描边、横竖排、富文本样式（如感叹号纵中横、重点词加粗/注音）和断句，重渲染并复检最终成图。
