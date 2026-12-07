# EntityTrace 宿主 Agent 调用说明（`entitytrace.v1`）

> **边界声明**：本文档**提供通用 CLI 调用说明，平台封装待核实**。当前交付形态为本地 Python CLI（Python 3.12+，标准库 SQLite），尚未完成任一宿主平台的专用安装包、宿主适配或集成验证。

---

## 1. 何时调用

当用户需要对长短篇小说／叙事文本执行以下任务时，由具备本地命令执行能力的宿主 agent 调用 `python -X utf8 -m entitytrace`：

1. **实体提及发现**：定位全文具体人物、地点、组织、器物等提及的 Unicode 码点地址 `[start, end)`。
2. **身份判断与名册归组**：将跨章全名、简称、别名与指代链接为实体名册（默认算法 `entity-roster-v1`），并按影响范围（`impact`）列出待审疑点。
3. **按需取证与确定性纠错**：无需将整份数兆字节的 `result.json` 读入上下文窗口，直接通过只读查询分页检视实体、回溯原文上下文，并在获得用户明确确认后叠加可撤回的更正。
4. **描述事实与分阶段抽取（可选）**：按全书或指定正文章节范围的 top-K 实体收集原文明写的描述事实与状态变化事件，经多遍表决与逐条复核后生成确定性非空阶段（`stages`）、逐字引用地址、facet 空缺清单与待审项，供下游写作、影视化或资产生成参考。

---

## 2. 统一响应外壳（`protocol: "entitytrace.v1"`）

所有开启 `--json` 的命令以及默认输出 JSON 的子命令（`progress`、`status`、`entities`、`entity`、`review`、`rank`、`correct`）遵守同一约定：

- **`stdout` 只输出恰好一行 UTF-8 JSON**；进度与人类可读提示一律写入 `stderr`。
- **成功响应**：
  ```json
  {"protocol":"entitytrace.v1","command":"<命令名>","run_id":"...","result_revision":"...","error":null}
  ```
  其后拼接各命令自身载荷字段。每次查询与更正回执都携带当前最新的 `result_revision`，可直接传给下一步 `correct --expect-revision`。
- **失败响应**（同样输出至 `stdout` 单行 JSON）：
  ```json
  {"protocol":"entitytrace.v1","command":"<命令名>","run_id":"<已知则填，否则 null>","error":{"category":"...","message":"...","retryable":false}}
  ```
  注：`run --json` 在运行尚未建立（`run_id` 为 `null`）即失败时，`status` 固定为 `"failed"`，退出码为 `1`。
- **例外**：`describe` 成功时按描述抽取契约输出 `{"ok":true,"describe_id":...,"run_id":...,"views":...,"entities_per_request":...,"verify":...,"chapter_range":{...},"counts":{...},"persistence":...,"entity_scope":...,"attr_audit":...,"out":...}`（使用 `--rebind <describe_id>` 零请求重绑时另附 `result_revision`、`rebound: true` 与 `rebind_summary`），不带 `protocol` 字段；失败仍输出上述统一错误 JSON（其中 `error.category == "interrupted"` 时额外附 `describe_id` 与 `resume`）。`run --json` 在 `error.category == "interrupted"` 时同样额外附 `resume`（含 `resumable`、`progress_command`、`abandoned_inflight` 与与 `progress` 相同的 `stages`）；其余路径回执键集合不变。

---

## 3. 标准调用顺序

宿主 agent 应按以下 6 步编排，全程通过分页查询与码点取证控制上下文体积：

### 第 1 步：启动或续跑全文处理（`run --json`）

> **生成与可选 Decision 配置**：默认生成服务商为 `deepseek`（需配置 `DEEPSEEK_API_KEY`，并发默认 6、超时 120 秒）；也可传 `--generator openai`（或设 `GENERATOR_PROVIDER=openai`）接入通用 OpenAI 兼容服务地址，通过 `ENTITYTRACE_OPENAI_BASE_URL`、`ENTITYTRACE_OPENAI_MODEL`、`ENTITYTRACE_OPENAI_API_KEY`、`ENTITYTRACE_OPENAI_EXTRA_BODY`（可选 JSON 对象）与 `ENTITYTRACE_OPENAI_TIMEOUT_SECONDS`（默认 420 秒，并发默认 8）配置。默认 `roster` 与 `describe` 支持 `--decision {auto,on,off}`（或 `ENTITYTRACE_DECISION_MODE`，默认 `auto`）：配置可选 `TYPESAFE_API_KEY`（默认模型 `jev-latest`）时，`auto`/`on` 启用 TypeSafe 封闭集提速（`roster` 阶段 Decision 默认并发 8，其余阶段默认并发 3，可用 `--decision-concurrency` 覆盖）；未配置 `TYPESAFE_API_KEY` 时 `auto` 静默使用纯生成链路且 `run_id`/`describe_id` 与 `off` 一致，`on` 则按 `config` 错误拒绝。运行时 `auto` 遇到非预算类的 Decision 异常会在本轮内软熔断回退生成模型并恢复失败计数，预算超限错误仍正常停止。仅 `--identity-algorithm groups-v2` 固定要求 `TYPESAFE_API_KEY` 与版本 `jev-1.13.0`。

```powershell
python -X utf8 -m entitytrace run "<输入TXT路径>" --db "<数据库路径>" --output "<输出根目录>" --config "<凭证配置文件>" --decision auto --max-requests 1000 --max-seconds 2400 --json
```

> **续跑与优雅中断**：更换 API 凭证不影响续跑；更换服务地址或模型会产生新的运行编号，此前成功的相同请求仍从缓存复用。`run` 与非 `--rebind` `describe` 支持 `--grace-seconds G`（`0—120`，默认 `20`）：首次收到 `SIGINT`/`SIGTERM`/`SIGBREAK` 时停止派发新任务并等待在途请求在 `G` 秒内收尾落盘，输出含 `resume` 的 `interrupted` 回执并以退出码 `2` 退出；再次收到中断信号时立即硬退出（退出码 `130`，stdout 不保证输出 JSON，已落盘断点完好）。

> **预算估算参考**：CLI 默认不限制 `--max-requests` 与 `--max-seconds`；宿主按需设置单次运行预算时，可参考实测规模约 **每万字 10—17 次请求、14—18 秒** 估算。

读取 `stdout` 单行回执中的核心字段：
- `run_id`、`result_revision`、`status`（`completed` | `completed_with_review` | `incomplete` | `failed`）
- `stages`：`chapters`、`discovery`、`identity` 各自的 `{"complete","seconds","resumed"}`
- `counts`：`{"mentions","entities","review_items"}`（`review_items` 为当前未决 `pending` 待审数；同任务专名补全后已覆盖的冗余定位待审自动标为 `resolved`、`resolution="auto_same_task_covered"`）
- `review_top`：按 `impact` 降序前 10 条未决待审摘要 `[{"id","stage","reason","impact"}]`
- `output_dir`、`files`（`result`、`review`、`manifest` 路径）与 `error`

### 第 2 步：按需只读查询（零模型调用，内存实时构建）

全部只读查询均通过内存实时重放有效用户更正（不依赖磁盘导出文件，仅支持 `entity-roster-v1` 运行；分页参数 `--limit` 默认 `50`、上限 `200`，有下一页时 `next_offset` 为整数，否则为 `null`）：

1. **查轻量断点进度与活跃度**（严格只读 URI 连接、不建查询快照、不写任何表，支持在另一进程写库时并发轮询，自动识别 `run_id` 或 `describe_id`）：
   ```powershell
   python -X utf8 -m entitytrace progress <run_id|describe_id> --db "<数据库路径>"
   ```
   返回：`target`（`run` | `describe`）、`run_id`、`describe_id`、`state`（`completed` | `interrupted` | `stopped` | `failed` | `running_or_killed` | `not_started`）、`resumable`、`resume_hint`、`last_error`、`liveness`（`last_activity_at`、`seconds_since_last_activity`、`open_invocations`）、`elapsed`（`recorded_seconds`、`attempts`、`approximate`）与 `stages`（各阶段 `complete`、`total`、`completed`、`failed`、`remaining`，未知总数为 `null`）。不存在的编号返回 `input` 类错误（退出码 `1`）。
2. **查运行与断点状态**（未完成运行亦可查）：
   ```powershell
   python -X utf8 -m entitytrace status <run_id> --db "<数据库路径>" --output "<输出根目录>"
   ```
   返回：`status`、`stages`、`last_error`、`counts`、`output_dir`、`files`、`result_revision`。
3. **查待审清单**（默认 `--status pending`，按 `impact` 降序、`id` 升序）：
   ```powershell
   python -X utf8 -m entitytrace review <run_id> --status pending --limit 50 --offset 0 --db "<数据库路径>"
   ```
   可选：`--status pending|resolved|all`、`--stage <阶段名>`。返回：`counts`（含 `total`、`identity_reviews`、`grounding_discovery_reviews` 及存在已消解项时的 `pending`、`resolved`）、`total`、`limit`、`offset`、`next_offset`、`items`。
4. **查实体名册列表或按精确称呼检索**：
   ```powershell
   python -X utf8 -m entitytrace entities <run_id> --kind person --min-mentions 5 --limit 50 --offset 0 --db "<数据库路径>"
   python -X utf8 -m entitytrace entities <run_id> --surface "<精确称呼>" --db "<数据库路径>"
   ```
   返回 `items`（按 `mention_count` 降序、`id` 升序），每项含 `id`、`name`、`kind`、`mention_count`、`first_chapter_id`、`identity_status`；指定 `--surface` 时仅返回包含该精确提及文本的实体，并附加 `surface_count`。
5. **查单个实体详情与提及片段**（只接受实体 ID）：
   ```powershell
   python -X utf8 -m entitytrace entity <run_id> <entity_id> --limit 50 --offset 0 --context 80 --db "<数据库路径>"
   ```
   返回：`entity_id`、`name`、`names`、`aliases`、`kind`、`identity_status`、`mention_count`、`first_chapter_id`、`link_methods`、`review_ids`（相关未决待审 ID），以及分页 `mentions`（每项含 `id`、`chapter_id`、`start`、`end`、`text`、`link_method`、`snippet`；`--context` 范围 `0—400` 码点，默认 `80`，`snippet` 绝不跨章节边界）。
6. **查实体优先级排名**（按 `score = sqrt(范围内提及数 × 范围内章节数)` 降序，并列依次按提及数、章节数、首处最小 `start`、实体 `id` 排序；与 `entities` 同一实体集合）：
   ```powershell
   python -X utf8 -m entitytrace rank <run_id> --kind person --from-chapter 1 --to-chapter 10 --limit 50 --offset 0 --db "<数据库路径>"
   ```
   可选：`--kind <粗类>`（只返回该类，顺序与 `kind_rank` 一致）；`--from-chapter N` / `--to-chapter M` 按正文章序（只计 `kind=="chapter"` 的条目，从 1 起、两端含）限定统计范围，只给一端时另一端补全为首／末章，两端都不给时为全书（含卷题／附章区间内的提及）；`--limit`、`--offset` 分页。
   返回：`range`（`from_chapter`、`to_chapter`、`chapter_count`）与分页 `items`，每项含 `id`、`name`、`kind`、`identity_status`、`kind_rank`（范围内同 `kind` 名次，从 1 起）、`score`（保留 6 位小数）、`mention_count_in_range`（范围内提及数 `m`）、`chapter_count_in_range`（范围内有提及的不同章节数 `c`）、`first_chapter_id`、`last_chapter_id`（范围内首末出现的 `chapter_id`）、`span_chapters`（范围内首末正文章序之差 +1；只出现在卷题区间时为 0）。越界、`N > M`、非法 `--kind` 或分页参数按 `input` 错误拒绝（退出码 `1`）。

### 第 3 步：按码点地址回取原文核实证据（`quote --json`）

对待审项 `evidence` 或提及 `[start, end)` 需要更大上下文时调用：

```powershell
python -X utf8 -m entitytrace quote <run_id> <start> <end> --json --context 160 --db "<数据库路径>"
```

返回：`start`、`end`、`text`、`context_before`、`context_after`、`chapter_id`、`result_revision`。

### 第 4 步：与用户确认后写入更正（`correct`，零模型调用）

- 若宿主仅做自身推断、**尚未获用户明确确认**，只能写 `--source agent`（仅存入 `review.json` 的 `agent_suggestions`，不改变 `result.json` 与 `result_revision`）。
- **获得用户明确确认后**，使用最近一次查询得到的 `result_revision` 执行 `--source user`（若同时消解某条待审项则附 `--resolves <review_id>`）：

```powershell
python -X utf8 -m entitytrace correct <run_id> merge <保留目标实体ID> <被并实体ID> --source user --expect-revision <result_revision> [--resolves <review_id>] [--note "<依据>"] --db "<数据库路径>" --output "<输出根目录>"
python -X utf8 -m entitytrace correct <run_id> split-surface <实体ID> "<称呼>" --source user --expect-revision <result_revision> --db "<数据库路径>" --output "<输出根目录>"
python -X utf8 -m entitytrace correct <run_id> assign <提及ID> <目标实体ID或new> --source user --expect-revision <result_revision> [--resolves <review_id>] --db "<数据库路径>" --output "<输出根目录>"
python -X utf8 -m entitytrace correct <run_id> not-entity <提及ID> --source user --expect-revision <result_revision> [--resolves <review_id>] --db "<数据库路径>" --output "<输出根目录>"
python -X utf8 -m entitytrace correct <run_id> revoke <更正ID> [--cascade] --source user --expect-revision <result_revision> --db "<数据库路径>" --output "<输出根目录>"
```

返回：`correction_id`、`status`（`applied` | `suggested` | `duplicate` | `revoked`）、`result_revision_before`、`result_revision`、`affected_entity_ids`、`output_dir`。

### 第 5 步：复查或移交下游

更正生效后 `result_revision` 更新；可再次调用 `review`、`entities` 或 `entity` 确认待审项已转为 `resolved` 且名册已更新。

### 第 6 步（可选）：描述事实抽取（`describe`）

需要按实体收集原文描述事实与状态变化事件时调用（只给原文事实与空缺清单，不推断、不补全）；只读上游运行，不改变名册与已有导出：

```powershell
python -X utf8 -m entitytrace describe <run_id> --top-k 20 --kinds person,place,object,ability --concurrency 8 --decision auto --out "<描述导出路径>" --db "<数据库路径>" --config "<凭证配置文件>"
python -X utf8 -m entitytrace describe <run_id> --from-chapter 1 --to-chapter 15 --out "<描述导出路径>" --db "<数据库路径>" --config "<凭证配置文件>"
python -X utf8 -m entitytrace describe <run_id> --views 1 --entities-per-request 0 --verify 0 --out "<描述导出路径>" --db "<数据库路径>" --config "<凭证配置文件>"
python -X utf8 -m entitytrace describe <run_id> --entity-scope 0 --attr-audit 1 --out "<描述导出路径>" --db "<数据库路径>" --config "<凭证配置文件>"
python -X utf8 -m entitytrace describe <run_id> --rebind <describe_id> --out "<重绑描述导出路径>" --db "<数据库路径>"
```

- 按发现任务块抽取并跳过不含 top-K 实体的块。默认启用 `--views 3 --entities-per-request 4 --verify 1`（`--top-k` 默认 `20`）：以《封神演义》百回四类 top-20 实测为准，默认三遍且每请求最多 `4` 个实体的抽取任务数为 `1,545` 次，约为 `--views 1 --entities-per-request 0` 单遍整块抽取（`114` 次）的 `13.6` 倍（单遍按 `4` 实体分组为 `515` 次，三遍为其 `3` 倍）；事实复核每 `12` 条表决后事实约 `1` 个请求（单遍实测 `84`—`89` 次，`--verify 3` 三遍实测 `269`—`280` 次），状态变化事件复核每 `12` 条表决后事件约 `1` 个请求（单遍约 `10` 次，三遍约 `30` 次）。显式传入 `--views 1 --entities-per-request 0 --verify 0` 可回到最省请求的单遍模式。
- `--from-chapter N` / `--to-chapter M`（同义别名 `--start-chapter` / `--end-chapter`）按正文章序（只计 `kind=="chapter"` 条目，从 `1` 起、两端含；单端缺省补全首／末章）限定范围，未传 `--topk-file` 时按该章序范围重新排名 top-K，只扫描所选正文章节分块并保留全书实体称呼名册；越界或 `N > M` 按 `input` 拒绝（退出码 `1`）。
- `--views N`（`1`—`5`，默认 `3`）多遍轮换分组请求并按跨遍地址重叠做过半表决，以约 `N` 倍请求数换更高精确率；原始各遍落库，导出只给过半表决后的条目并附 `support`。`--topk-file` 可固定预登记名单。
- `--entities-per-request N` 默认 `4`（传 `0` 表示整块一组）；`N > 0` 时块内实体按优先级（`score` 降序、`entity_id` 升序）每 `N` 个一组单独请求，任务编号含遍号与组序号。
- `--verify {0,1,3}` 默认 `1`：`1` 对表决后的描述事实与状态变化事件分别每 `12` 条一批逐条复核（keep / drop），只导出 keep 并为保留事件判定 `stage_split`；`3` 将同一批复核跑三遍并按票数表决（`drop` 票至少两票判 `drop`，原因取多数；有效票至少两票判 `keep`，事件 `stage_split` 在 `3 keep` 时取至少两票、在 `2 keep + 1 drop` 时要求两张 `keep` 都为 `true`；不足两票判 `unverified`），三遍首批分别为 `12`、`8`、`4` 条，第 0 遍批次与负载与 `1` 相同。启用 `--decision auto|on` 且已配置 `TYPESAFE_API_KEY` 时，事实复核（每批最多 `8` 条）与事件复核（每批最多 `6` 条）均先走 `p_max ≥ 0.80` 混合筛，低于阈值仅将低置信项回退原生成模型；复核强制执行 `disguise` 禁止切分与空侧时间线整数守卫，且不发送内部 64 位 ID。复核要求模型逐字回抄输入 `value`，不一致会重试并计入 `echo_mismatch_retries`。导出顶层 `verification` 与 `event_verification` 分别给出事实与事件复核统计，复核批次按任务编号续跑，已完成批次不重发。
- `--persistence {0,1}` 默认 `1`：复核后按有保留事实的实体每实体发 1 次请求标注 `trait` 固有／长期、`stage` 阶段性、`scene` 单场，纯导出注释不删事实、不介入 `stages` 切分，单实体输出非法记入 `failed_entities`（该实体事实 `persistence` 为 `null`）不阻断导出，按任务编号续跑；传 `0` 关闭且 `describe_id` 与未开持久性标签的 `describe-v6` 逐位一致。切换 `--entity-scope` / `--attr-audit` 等改变 `describe_id` 的选项后，持久性阶段可能为少数“同一位置有多条事实”的实体重发请求（实测 `61` 实体中仅 `2—3` 个）。
- `--entity-scope {0,1}`（CLI 默认 `1`，API 默认 `0`）：按 `20` 实体／批执行泛类／品类标记（`describe-entity-scope`，四类 top-20 约 `4` 次请求），导出 `entity_scope`（`individual` | `generic_category`）与 `entity_scope_detail`（`reason`、`source`、`subtype`）并在 `stats.entity_scope` 与回执 `counts.generic_entities` 计数；不影响优先级或既有字段，缺失／非法自动回退 `individual` + `source="fallback"`。
- `--attr-audit {0,1}`（CLI 默认 `0` 按需开启，API 默认 `0`）：零网络清洗称呼并筛出归属高风险事实（`R1`/`R2`/`R3`），每 `10` 条一批发 `describe-attr-audit`；判 `drop` 的错归事实从描述与阶段中剔除并完整记入顶层 `attribution_audit.dropped`（`stats.attr_audit` 与回执 `counts.attr_audit_dropped` 计数），缺失／非法视为 `keep`。两开关均为 `0` 时 `describe_id` 与旧版逐位一致且不导出新键。
- `--decision {auto,on,off}` / `--decision-concurrency N` 同样作用于 `describe`；相同实际生效配置得到相同 `describe_id` 并自动续跑（未配置 `TYPESAFE_API_KEY` 时 `auto` 与 `off` 产生相同 `describe_id`）；更换 `--top-k`、名单、章节范围、`--views`、`--entities-per-request`、`--verify`、`--persistence`、`--entity-scope`、`--attr-audit` 或生效配置会得到新编号。需要独立冷跑时使用新的 `--db` 副本。
- 成功输出单行 `{"ok":true,"describe_id","run_id","views","entities_per_request","verify","chapter_range","counts":{"tasks","facts","events","stages","multi_stage_entities","reviews","scene_appearances","persona_alias_hints",...},"persistence","entity_scope","attr_audit","out"}`（开启对应开关时 `counts` 附 `generic_entities` / `attr_audit_dropped`）；失败沿用统一错误 JSON 与退出码（401/402/429 等硬额度停止或 `interrupted` 优雅中断保留断点，用原命令同库续跑；中断回执含 `describe_id` 与 `resume`，退出码 `2`，双击中断硬退出 `130`；两个新阶段同样纳入优雅中断与 `progress` 阶段进度）。运行中按节流心跳（`>= 5 s` 与阶段切换）持久化跨次累计墙钟与阶段总数，续跑完成时 `stats.wall_seconds` 累计此前各次中断／失败／硬杀前的活跃耗时，已完成描述的纯缓存复跑仍沿用首次完成墙钟；`stats` 统一按键名字母序输出（基础 4 键 `completion_tokens`、`prompt_tokens`、`requests`、`wall_seconds`，开启对应开关时附 `attr_audit` / `entity_scope`），与 `--rebind` 原始字节一致。
- **`--rebind <describe_id>`（零模型请求更正投影重绑，无需 `--config` 与 API 密钥）**：当宿主对名册执行 `correct`（`merge` / `split-surface` / `assign` / `not-entity`）更新 `result_revision` 后，可直接对既有 `describe_id` 执行 `--rebind` 完成零请求投影重聚（合并实体事实与事件去重汇聚、拆出或改派称呼按同章重叠与最近提及分离、非实体剔除、`holder_entity_id` 重定向、按最新 `rank` 刷新名次并重算阶段切分、时间序场景造型快照与跨马甲提示），绝不改写 SQLite 既有描述原表，撤回更正后可逐字节复原；不存在或不属于 `<run_id>` 的 `<describe_id>` 按 `input` 错误（退出码 `1`）拒绝。重绑按实体 ID 复用已存 `entity_scope` 判定（无已存判定的新实体回退 `individual` + `source="fallback"`）；对开启过 `--attr-audit 1` 的运行，目标实体被任一有效用户更正触及的事实不继承审计 `drop`、回到 `verify` 结论，计入 `rebind_summary.attr_audit_reverted`。成功回执附加 `result_revision`、`rebound: true` 与 `rebind_summary`（`active_corrections`、`merged_entities`、`split_reassigned_facts`、`split_reassigned_events`、`dropped_not_entity_facts`、`dropped_not_entity_events`、`dropped_incompatible_facet_facts`、`dropped_entities`、`deduped_facts`、`deduped_events`、`redirected_holders`、`ambiguous_facts`、`ambiguous_events`、`attr_audit_reverted`），导出文档顶层在发生有效重绑时同步附加 `result_revision`、`rebound_from_describe_id` 与 `rebind_summary`。
- 导出 `entities[]` 每项含 `facts`（每条事实及 `stages[].facts[]` 均含 `persistence` 字段）、`state_events`、`base_traits`（跨时期恒定底色事实）、`total_scene_appearances`、确定性非空阶段列表 `stages`（每项含 `stage_index`、`start`、`end`、`from_chapter`、`to_chapter`、`first_fact_chapter_id`、`last_fact_chapter_id`、`trigger_events`、`facts`、`gaps`、`inherited_traits`、`effective_gaps` 与严格时间单调的场景造型快照列表 `scene_appearances`，每条快照编号 `S{m}-L{r}` 并含 `appearance_index`、`stage_index`、`appearance_code`、`from_chapter`、`to_chapter`、`start`、`end`、`trigger_kind`、`trigger_summary`、`scene_facts`、`active_traits`、`scene_events`）、整体 `gaps` 与实体级 `persistence_counts`（`trait`/`stage`/`scene`/`unlabeled` 四项之和等于事实数；开启 `--entity-scope 1` 时另含 `entity_scope` 与 `entity_scope_detail`），导出顶层含 `views`、`entities_per_request`、`chapter_range`、`verification`、`event_verification`、`persistence`（`enabled`/`requests`/`failed_entities`）与只读跨马甲同人待审提示 `persona_alias_hints`（每书上限 `8` 条，附逐字原文证据与 `suggested_cli`，绝不自动合并不可合并约束；开启 `--attr-audit 1` 时另含 `attribution_audit.dropped`）；对 `person` 实体，除显式状态事件切点外，先执行跨时期时间跳跃检测（含“七年过去”等无“了”句式与跨距 `<= 8` 章中间章章首 `400` 码点扫描，经实体相关性／对白／倒叙／假设／纪年守卫生成 `trigger_source="narrative_time_jump"`，附加 `jump_years`），再执行人生阶段年龄序列切分（`trigger_source="life_stage_age_sequence"`，`child`/`teen`/`young_adult`/`middle`/`senior`，优先非模糊定性词防“一来年纪”误析并强化跨段回忆语境守卫），两者均保留原文逐字 `quote` 与 `[start, end)` 且不改写 `state_events`；待审项在 `reviews[]` 中给出原因（未知实体、facet 与类别不符、枚举非法、引用找不到或超长、`holder` 引文不含持有者称呼的 `holder-not-in-quote` 等）。`holder` 事实的引文会在同一片段内向左扩展到最近的持有者称呼，候选称呼来自全书名册（事实 `value`、`holder_entity_id` 的称呼及 `value` 中可解析人物的称呼，不要求持有者实体出现在本请求中）。

---

## 4. 退出码与 `error.retryable` 决策表

**核心准则**：退出码表示**数据库数据状态**（`0` 完成、`2` 有可续跑断点、`1` 无可续跑或命令被拒、`130` 二次中断硬退出）；**是否允许自动重试只看 `error.retryable`**。`error.category` 严格限定为以下 9 类：

| 退出码 | `error.category` | `error.retryable` | 典型场景 | 宿主 Agent 标准动作 |
| --- | --- | --- | --- | --- |
| `0` | `null` | — | `run` 完成（含 `completed` 与 `completed_with_review`）、查询／`progress` 成功、`correct` 成功 | 正常读取 JSON 结果；若 `status="completed_with_review"`，按 `review_top` 或 `review` 查看高影响待审项 |
| `2` | `interrupted` | `true` | 首次收到 `Ctrl+C` / `SIGINT` / `SIGTERM` / `SIGBREAK`，已停止派发新任务并在 `--grace-seconds` 内收尾，回执附 `resume` | 可先调用 `progress <id> --db <db>` 核对断点进度；按用户指令使用**同一 `--db` 与参数**同库续跑 |
| `130` | — | — | 连续收到两次中断信号触发立即硬退出，stdout 不保证输出 JSON | 先调用 `progress <id> --db <db>` 确认无活跃进程与已落盘进度，再用相同命令同库续跑 |
| `2` | `network` | `true` | 网络连接中断、超时、服务端 `5xx` 或连续断网熔断，数据库已保存断点 | 可退避等待后使用**同一 `--db` 与输入参数**自动重跑 `run --json` 断点续跑 |
| `2` | `budget` | `true` | 触达 `--max-requests` 或 `--max-seconds` 预算上限停止，已完成任务保存在库 | 在宿主被授予的总预算范围内可扩大预算参数同库续跑；超出用户授权预算时询问用户 |
| `2` | `model_output` | `true` | 个别任务模型输出连续格式错误，阶段未完成但留有断点（注：C3 链接任务连续返回非法输出时自动将该任务待链项转待审并正常完成，不阻断全书） | 允许同库自动续跑 **1 次**（已完成任务全部复用不重发）；若仍失败则停止并向用户报告 |
| `2` | `quota` | **`false`** | API 余额不足、硬额度耗尽（`hard_quota`）或 `402/429` 额度限制，库内保留断点 | **严禁立即自动重跑**；若为 `429` 或额度窗口限制，保留断点稍后同库续跑；若为 DeepSeek 余额不足，告知用户充值后再同库续跑 |
| `2` | `null` | — | 显式指定 `--stop-after chapters` 或 `--stop-after discovery` 到达阶段断点 | 按编排计划决定是否继续推进后续阶段 |
| `1` | `conflict` | `false` | `correct --expect-revision` 与当前实际 `result_revision` 不一致（结果版本已过期） | **不得直接用旧参数强推**；必须重新调用 `status` / `entities` / `entity` / `review` 读取最新状态与实体 ID，核对后再提交 |
| `1` | `config` | `false` | 缺少生成或必填 Decision（如 `--decision on` 或 `groups-v2`）API 密钥、配置文件格式错误、服务地址非法或 `401/403` 鉴权失败 | **禁止自动重试**；提示用户检查配置文件或环境变量凭证配置 |
| `1` | `input` | `false` | 输入文件不存在／编码错误、章节结构阻断（经唯一未标注章题补齐后区间内仍存在歧义／非整行缺失章号疑似标题或重复章节，`blocking=true`）、未知 `run_id`／`entity_id`、`--limit > 200`、`groups-v2` 运行调用只读查询、未完成运行调用 `correct` | **禁止自动重跑**（章节阻断重跑命中缓存结果相同，可通过 `review <run_id> --stage chapters` 核查；唯一未标注章题缺口与后接章的无正文卷／部标题由程序确定性补齐或改判，原文章号跳号或回退后按新章题连续递增记为 `blocking=false` 提示，不阻断运行）；检查参数或询问用户 |
| `1` | `local` | `false` | 保存的原文 SHA-256 指纹不匹配或本地覆盖不变量校验异常 | **立即停止**并向用户报告数据库／产物完整性异常，不得覆盖原库 |

---

## 5. 硬性约束（宿主 Agent 必须遵守）

1. **没有用户的明确确认，严禁传 `--source user`**：宿主 agent 自行阅读上下文做出的消歧判断只能使用 `--source agent` 记录为建议，绝不能冒充人工确认污染 `result.json`。
2. **实体 ID 不是跨版本永久编号**：名册实体的 `id` 由成员首处地址与强称呼集合摘要计算，用户更正（如 `split-surface`、`assign ... new`、`not-entity`）也会派生新实体 ID 或移除被并入的旧实体 ID。宿主不得跨运行或跨版本硬编码缓存实体 ID。
3. **不把模型自动归组或计算完成说成人工标准答案**：退出码 `0` 仅代表管线计算与地址校验完成，不代表语义 100% 准确；`identity_status="unresolved_singleton"` 仅代表当前证据不足，不代表该提及与全书其他实体必然不同。
4. **每次写操作必须绑定最新 `result_revision`**：执行任何 `correct` 前必须传入最近一次回执中的 `--expect-revision`；收到 `conflict`（退出码 `1`）后必须重新读取最新数据。
