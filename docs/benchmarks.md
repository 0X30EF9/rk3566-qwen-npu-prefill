# 泰山派实测

平台：泰山派 RK3566，2 GB 内存，ARM64 Linux，llama.cpp b6051，CPU 4 线程，微批次上限 128。下文分为 **Qwen2.5-1.5B-Instruct**（Q4_K_M 与 Q4_0）和 **Qwen2.5-0.5B-Instruct**（Q4_K_M）两部分实测。INT8 和 FP16 指 NPU 矩阵乘法采用的数据格式，磁盘上的模型文件始终是对应的官方 GGUF。

## Qwen2.5-1.5B 实测

### FFN 尺寸验证

用 32 行模拟输入在同一块 RK3566 上测试两个尺寸。每种尺寸抽查首尾行的 65 个输出列，与在 CPU 上用未量化的 FP32 测试权重计算的结果比较。

- `gate` 和 `up` 的尺寸为 `K=1536, N=8960`，在 INT8 后端走 3 个输出分块。抽样相对 L2 误差为 **0.528%**，单路投影的 RKNN 缓冲区约 **18.10 MiB**。
- `down` 的尺寸为 `K=8960, N=1536`，在 INT8 后端走 1 个输出分块。抽样相对 L2 误差为 **0.600%**，RKNN 缓冲区约 **14.98 MiB**。

这组数据用于验证矩阵尺寸、输出拼接和基本数值正确性。

### 393 token 完整推理

两次独立进程依次运行，使用 Qwen2.5‑1.5B‑Instruct Q4_K_M、4 个 CPU 线程、128 微批次上限、贪心解码和同一份模拟 ROS 2 日志。每组各测一次首次推理和一次预热后推理。文件缓存随运行顺序变化。

- **原始 CPU。** 冷预填充 78.89 s，预热后 75.50 s，从进程启动到首 token 101.00 s，解码 3.36 tok/s，峰值 RSS 1028 MiB。
- **前 2 层 INT8。** 冷预填充 89.83 s，预热后 71.77 s，从进程启动到首 token 93.74 s，解码 3.40 tok/s，峰值 RSS 1399 MiB，系统最低 MemAvailable 1067.5 MiB。日志确认 6 路投影实际走 NPU，RKNN 缓冲区约 102.34 MiB。
- **前 4 层 INT8。** 第 3 层的 `up` 投影抽样相对 L2 误差为 7.34%，超过 4% 的检查阈值，进程中止。

前 2 层 INT8 将热预填充缩短约 5%，解码速度变化很小，峰值 RSS 增加约 371 MiB。CPU 和两层 INT8 生成的 token 序列不同。两组都达到了 80 token 的生成上限，并错误判断底盘掉线；模拟日志显示里程计一直在发布。

### 199 token 单次推理

压缩版示例保留 5 条相关日志，要求模型输出导航中止的直接原因以及两个布尔字段。单次 CPU 推理从进程启动到首 token 为 **40.66 s**，首次预填充为 **37.69 s**。前 2 层 INT8 单次推理的对应数据为 **52.21 s** 和 **48.89 s**，其中首次创建 NPU 上下文和准备权重约占 10.95 s。

两种配置均在 32 个 token 后结束，报告代价地图更新超时、底盘在线、导航未恢复。两者均在 JSON 外加了 Markdown 代码围栏，实际解析时要验证输出格式。[模拟日志与提示词](../examples/ros-compact.txt)

### 常驻服务与 NPU 的延迟对照

同一份 1.5B Q4_K_M 模型。服务使用 llama.cpp b6051、单槽位、512 上下文、4 个 CPU 线程和 128 微批次。编译服务端入口时使用 `-O1`，共享推理库沿用 Release 构建。首 token 从发出本机 HTTP 请求计时到收到第一段可见文本。模型加载与固定说明预热分别计时。

- **常驻 CPU，完整预填充。** 两次关闭提示词缓存的请求均处理了 199 个 token，首 token 分别为 37.85 s 和 37.88 s。进程峰值 RSS 为 1145 MiB。
- **常驻 CPU，末尾事件变化。** 请求共 201 个 token，复用 189 个前缀 token，重算 12 个。首 token 为 **2.39 s**，完整回答为 **11.53 s**。模型把导航状态从未恢复改为已恢复。
- **常驻 CPU，精简新日志。** 固定说明预热 14.93 s 后，三份精简日志各重算 23、31 或 34 个 token，首 token 为 **4.45–6.55 s**，完整回答为 **13.21–14.78 s**。底盘和导航状态符合样例。雷达样例的原因字段概括为扫描超时，完整日志样例给出更直接的代价地图更新超时。
- **NPU，前 6 层仅 `down`。** 两次均关闭提示词缓存，处理同一份 199 token 输入。首轮首 token 为 71.74 s，其中 NPU 矩阵乘法上下文及权重准备合计 30.46 s。后续首 token 为 **36.41 s**，比常驻 CPU 的第二轮快约 **4%**。六路投影通过抽样检查，峰值 RSS 为 **1392 MiB**，RKNN 缓冲区为 89.85 MiB。两种配置在该样例返回相同文本。

另以模拟 INT8 数据测试 `K=8960, N=1536` 的单路 `down` 投影。固定和动态输入行数 1、32、72、128 均通过输出校验。动态模式下，每次热调度的均值从 128 行的 **95.7 ms** 降到 72 行的 **54.7 ms**，包含 A/C DMA 同步。动态上下文同时注册四种形状的初始化约为 8.45 s，单一 128 行固定形状约为 4.58 s。

### 动态行数整模型对照

同一份 1.5B Q4_K_M、199 token 日志、4 个 CPU 线程和前 6 层 `down` INT8。微批次上限为 128，实际输入两批分别为 128 和 71 行。每组在模型文件预读后启动新的服务进程，连续请求三次，每次关闭前缀缓存并实算 199 个 token。冷启动从启动进程计时，热轮从发出请求计时，两者都在收到第一段可见文本时结束。

- **固定 128 行。** 冷启动 76.707 s，热轮为 36.180 和 36.111 s，中位数 36.146 s。峰值 RSS 1384.8 MiB。
- **动态 128/72 行。** 冷启动 93.243 s，热轮为 38.589 和 37.299 s，中位数 37.944 s。峰值 RSS 1397.3 MiB。
- **尾批算子。** 71 个输入行走 72 行形状时，单路 NPU 核时间从平均 103.5 ms 降到 60.5 ms。前 6 路尾批合计约省 0.26 s。六个 NPU 上下文的创建总时间从 29.75 s 增至 47.74 s。

两组 12 个投影批次的完整输出指纹一致，六次回答的 33 个生成 token 与文本一致。以 CPU 浮点参考抽查尾批时，两组均出现最高 22.68% 的相对 L2 误差。这是该样例上的 INT8 量化偏差。每个权重首次执行仍通过 4% 抽样阈值。硬件分档和对照命令见 [README](../README.md#15b-int8-动态行数)。

原生构建同时产出 INT8 和 FP16。另用 1.5B 的第一层 `gate,up,down` 验证动态 72 行尾批，其中 `gate` 和 `up` 仍各分三个输出块。用 0.5B 的第一层验证固定路径，61 行尾批仍按 128 行执行。

### 59–76 token 的结构化事件

用同一份 1.5B Q4_K_M、模型常驻、CPU 4 线程。四份模拟事件分别涵盖雷达超时、底盘断线且新目标排队、信息不足只有目标收到、新目标进入执行。以未使用前缀缓存的请求验证全部场景，另外用两个变化请求验证复用相同指令开头。请求附带 JSON 语法约束。

- **完整重算。** 59–76 个输入 token 含聊天模板，首 token **11.25–14.55 s**，完整回答 **17.91–22.04 s**。76 token 案例从新进程启动计时为 **16.65 s**。
- **前缀复用。** 复用 48 个 token 后，两次变化请求重算 24 和 28 个 token，首 token **4.70 s** 和 **5.49 s**。
- **结果校验。** 六次输出都能解析成 JSON，四个不同场景中只有一个的三个字段全匹配。雷达样例复述了扫描超时，日志里的直接中止原因是代价地图更新超时。信息不足样例错误填了“底盘在线”和“导航未恢复”，两个字段的预期都是 `null`。缩短前的另一版指令在六次请求中都未生成可解析的 JSON。

复现时在常驻脚本中选择 `--tests events`。此模式使用脚本内的模拟事件。ROS 2 将等待开始的 `ACCEPTED` 与在执行的 `EXECUTING` 分开。底盘和导航的明确状态应直接取自事件或遥测，缺少观测时保留 `null`。[ROS 2 GoalStatus](https://github.com/ros2/rcl_interfaces/blob/jazzy/action_msgs/msg/GoalStatus.msg#L8-L14)

### Cortex-A55 的 Q4 重排算子

板上的 b6051 CPU 库以 `-march=armv8.2-a+dotprod+fp16` 编译。运行日志显示 `DOTPROD=1`、`FP16_VA=1` 和 `REPACK=1`，算子探针报告 `i8mm=0`。该版本的 ARM CPU 重排为 Q4_0 选择 `q4_0_4x4`。[b6051 重排选择代码](https://github.com/ggml-org/llama.cpp/blob/b6051/ggml/src/ggml-cpu/repack.cpp#L1309-L1345)

以同一合成 FP32 权重分别量化为 Q4_K 和 Q4_0。每种算子使用 64 行输入、4 个线程和 7 次热轮，报告运行中位数。

- **1536 → 8960。** 普通 Q4_K **113.54 ms**，普通 Q4_0 **107.73 ms**，重排 Q4_0 **24.83 ms**。
- **8960 → 1536。** 普通 Q4_K **125.09 ms**，普通 Q4_0 **375.35 ms**，重排 Q4_0 **29.36 ms**。

同量化的两条 Q4_0 路径相对 L2 误差小于 0.000001。该测试验证了 GGML 矩阵乘法路径。

### 官方 1.5B GGUF 的 CPU 整模型对照

2026-12-09 在 2 GB 泰山派上依次测试 Q4_K_M 和 Q4_0。两份 Qwen2.5-1.5B-Instruct GGUF 都按发布版本校验了 SHA-256。使用同一个 llama.cpp b6051 服务端、4 个 CPU 线程、512 上下文、128 微批次和贪心解码。每个模型各启动一个新进程，连续测一轮首次请求和两轮热请求，再跑四份结构化事件。每次请求都关闭前缀缓存，日志确认 14 次请求均完整重算输入。[官方 Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [官方 Q4_0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_0.gguf)

以下首 token 和生成指标使用同一份 199 token ROS 提示词。冷轮从进程启动计时，启动前已预读该模型文件。热轮从发出本机 HTTP 请求计时，报告两次的中位数。峰值 RSS 取七次请求结束时的服务端 `VmHWM`。

- **Q4_K_M。** 冷启动首 token **40.56 s**，服务就绪 **2.94 s**。热轮首 token **37.65 s**（37.71 和 37.60 s），完整预填充 **5.29 tok/s**，生成 **3.63 tok/s**，完整响应 **46.74 s**。进程峰值 RSS **1171.5 MiB**。
- **Q4_0。** 冷启动首 token **43.44 s**，服务就绪 **30.02 s**。热轮首 token **9.46 s**（9.55 和 9.37 s），完整预填充 **21.09 tok/s**，生成 **4.73 tok/s**，完整响应 **16.44 s**。进程峰值 RSS **1402.2 MiB**。

两组热轮均生成 33 token。Q4_0 的热首 token 缩短 **74.9%**，生成速度提高 **30.1%**，冷启动多 **2.88 s**，峰值 RSS 增加 **230.7 MiB**。日志显示 Q4_0 加载时创建了 **702.84 MiB** 的 `CPU_REPACK` 权重缓冲区。

五个不同的模拟诊断案例中，两组均为三个字段语义全对 **2/5**、按预期文本逐字段全对 **1/5**、格式符合 JSON 字段约定 **4/5**。统计允许 `local_costmap_update_timeout` 和 `local costmap update timeout` 作为代价地图更新超时的等义写法。两组在精简事件中都把雷达扫描超时写成直接中止原因，都把串口断开写成底盘丢失事件的直接原因，并且都在证据不足时填写了两个布尔状态。样例规模只支持本次回归对照。

复现时对两份模型各运行一次以下命令，分别指定 `MODEL` 和 `FORMAT`，并将 `SERVER` 指向相同的 CPU 版 llama-server。

```bash
cat "$MODEL" > /dev/null
python3 scripts/probe-resident.py "$SERVER" "$MODEL" examples/ros-compact.txt "$FORMAT-server.log" \
    --tests quant-compare --full-prefill-repeats 3 --threads 4 --env TSPI_FFN_LAYERS=0 > "$FORMAT.jsonl"
```

### Q4_0 常驻服务与固定指令缓存

在同一块泰山派上部署 `tspi-qwen-ros.service`，启动固定指令缓存后进入就绪状态。本次从服务进程启动到就绪为 **37.22 s**。测量使用相同的 Q4_0 模型、CPU 4 线程和 512 token 上下文。服务监听 `127.0.0.1:18765`，使用一个推理槽位。两份前缀快照合计约 3.34 MiB，保存在 `/run/tspi-qwen-ros`，由服务在每次启动时重新生成。[llama.cpp 槽位缓存接口](https://github.com/ggml-org/llama.cpp/blob/b6051/tools/server/README.md#post-slotsid_slotactionrestore-restore-the-prompt-cache-of-the-specified-slot-from-a-file)

- **原始 199 token ROS 日志。** 沿用原提示词格式，复用固定指令的 74 token，重算 125 token。两次热请求首 token 为 **6.03 s 和 6.05 s**，包含恢复前缀的开销，中位数 **6.04 s**。在同一个服务进程关闭缓存额外测得 **9.51 s**，确认重算了全部 199 token。
- **四份结构化事件。** 每条先恢复相同的 48 token System Prompt，分别重算 28、24、11 和 24 token。包含缓存恢复的首 token 为 **1.49、1.29、1.02 和 1.32 s**。七次缓存请求的文本均与上一轮无缓存输出一致。五个不同用例中，三个字段语义全对的仍为 **2/5**。
- **常驻内存。** 固定指令预热后的进程 RSS 为 **1305.3 MiB**。测试结束、服务空闲时 RSS 约 **1293.6 MiB**，进程峰值 **1383.6 MiB**，板上 `MemAvailable` 约 **650 MiB**。

板上的 systemd 单元及脚本位于 `/opt/tspi-qwen-ros`。本机诊断入口从标准输入读取一段结构化事件并返回 JSON。

```bash
systemctl status tspi-qwen-ros.service
printf '%s\n' 'odom=30Hz; abort reason=costmap update timeout; goal accepted; executing.' | \
    python3 /opt/tspi-qwen-ros/serve-ros-prefix.py diagnose
```

当前常驻服务的上下文为 2048 token。普通聊天运行 `qwen-chat`，每轮按提示词占用分配生成预算，最多输出 1024 token。达到生成上限时，终端会在回复后提示。

用已启动的服务复测以下命令。脚本为每次请求单独恢复固定指令，按服务端实际重算的 token 数确认缓存命中。

```bash
python3 /opt/tspi-qwen-ros/probe-cached-service.py /opt/tspi-qwen-ros/ros-compact.txt \
    --baseline /path/to/q40.jsonl
```

## Qwen2.5-0.5B 实测

以下测试使用 [Qwen 官方 Qwen2.5-0.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)。

### 189 token：仅预填充

| 运行配置 | 冷预填充 | 热预填充 | 热预填充速度 | 进程峰值 RSS |
| --- | ---: | ---: | ---: | ---: |
| 原始 CPU（不固定 FFN 布局） | 13.894 s | 13.851 s | 13.65 tok/s | 527 MiB |
| CPU（前 8 层 FFN 保持普通布局） | 13.885 s | 13.927 s | 13.57 tok/s | 527 MiB |
| NPU INT8（前 16 层，门槛 32） | 10.454 s | 6.881 s | 27.47 tok/s | 842 MiB |
| NPU FP16（前 8 层，门槛 32，验证开启） | 18.565 s | 10.877 s | 17.38 tok/s | 815 MiB |

单次独立进程，先跑一次真实提示词作为冷轮，再清空 KV 运行一次热轮。四种配置的首 token ID 都是 `105544`；仅预填充模式不验证后续生成的序列。相对原始 CPU，16 层 INT8 热预填充约 **2.01 倍**；这个记录没有 16 层普通布局的 CPU 对照。FP16 与 8 层布局匹配的 CPU 相比，热预填充约 **1.28 倍**，但冷轮更慢；该 FP16 冷轮还执行了逐权重校验，包含校验和初始化的额外成本。

FP16 对每个权重抽取 64 项，与反量化后的 CPU 参考结果比较；24 个权重的相对 L2 误差约 **0.0046%–0.0364%**。这只是算子抽样，不是端到端精度评估。INT8 实际执行 48 个 FFN 权重，进程报告缓存/缓冲区保留约 300 MiB；8 层 FP16 实际执行 24 个权重，保留约 258 MiB。保留量和进程峰值 RSS 是不同指标。

### 393 token：完整 ROS 2 日志提示词

| 运行配置 | 冷预填充 | 热预填充 | 热预填充速度 | 从启动模型加载到首 token | CPU 解码 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 CPU | 29.238 s | 29.197 s | 13.46 tok/s | 30.927 s | 7.96 tok/s |
| NPU INT8（前 16 层，门槛 32） | 18.102 s | 14.586 s | 26.94 tok/s | 20.000 s | 7.81 tok/s |

同一 ChatML、贪心采样、最多生成 80 token；两边都在 37 个 token 后遇到相同的结束 token，实际序列一致。热预填充约 **2.00 倍**，冷首 token 时间缩短 **35%**。生成只提到雷达读取和代价地图更新超时，漏答了底盘状态和恢复后是否有新目标。本次结果不能作为日志分析准确率的证明。

#### 16 层与 24 层 INT8 对照

两组依次启动各自的进程，运行同一份 393 token 示例，每组各测一次冷轮与热轮。两组均用 4 个 CPU 线程、128 微批次上限、32 行 NPU 门槛和 520 MiB RKNN 缓冲区预算。板上使用 RKNPU 0.9.8 和 `librknnrt.so` 2.3.2。

| NPU 配置 | 冷预填充 | 热预填充 | 进程启动到首 token | CPU 解码 | 进程峰值 RSS | 系统最低 MemAvailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 层 INT8 | 18.09 s | 14.49 s | 20.00 s | 7.93 tok/s | 846 MiB | 1079.5 MiB |
| 24 层 INT8 | 13.47 s | 8.20 s | 15.39 s | 7.56 tok/s | 982 MiB | 939.8 MiB |

热预填充时间缩短 **43%**，峰值 RSS 增加约 **136 MiB**。两组生成的 37 个 token 及结束标记一致。24 层设置下，日志记录了 **69 路不同的 FFN 投影**实际走 NPU，RKNN 矩阵缓冲区保留约 **431 MiB**。这个推理入口只请求最后一个位置的 logits，llama.cpp b6051 在最后一层 FFN 前只保留该位置，行数低于 32，所以最后一层 FFN 由 CPU 执行。系统可用内存随其他运行负载变化。[llama.cpp 的 Qwen2 计算图](https://github.com/ggml-org/llama.cpp/blob/b6051/src/llama-model.cpp#L7958-L7979)

24 层运行的 RKNN 统计中，首次创建矩阵乘法上下文、准备和绑定权重等开销合计约 **5.21 s**。这些数据来自一冷一热两轮，可用于决定是否进一步测试启动预热和权重缓存。

## 复现

~~~bash
MODEL=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf

# 短提示词：单独运行每种配置，进程内先测冷轮，再测一轮热轮。
TSPI_FFN_LAYERS=0 TSPI_FFN_PREFILL_ONLY=1 \
  bash scripts/bench.sh cpu "$MODEL" examples/ros-short-prompt.txt 1 24 4
TSPI_FFN_LAYERS=8 TSPI_FFN_PREFILL_ONLY=1 \
  bash scripts/bench.sh cpu "$MODEL" examples/ros-short-prompt.txt 1 24 4
TSPI_FFN_LAYERS=16 TSPI_FFN_MIN_ROWS=32 TSPI_FFN_PREFILL_ONLY=1 QWEN_RKNN_FFN_BUDGET_MB=340 \
  bash scripts/bench.sh int8 "$MODEL" examples/ros-short-prompt.txt 1 24 4
TSPI_FFN_LAYERS=8 TSPI_FFN_MIN_ROWS=32 TSPI_FFN_PREFILL_ONLY=1 TSPI_FFN_VERIFY=1 QWEN_RKNN_FFN_BUDGET_MB=340 \
  bash scripts/bench.sh fp16 "$MODEL" examples/ros-short-prompt.txt 1 24 4

# 长提示词：CPU 原始基线和前 16 层 INT8，各一个新的进程。
TSPI_RAW_CHATML=1 TSPI_FFN_LAYERS=0 \
  bash scripts/bench.sh cpu "$MODEL" examples/ros-log-prompt.txt 1 80 4
TSPI_RAW_CHATML=1 TSPI_FFN_LAYERS=16 TSPI_FFN_MIN_ROWS=32 QWEN_RKNN_FFN_BUDGET_MB=360 \
  bash scripts/bench.sh int8 "$MODEL" examples/ros-log-prompt.txt 1 80 4

# 16/24 层对照采用同一 520 MiB 预算。
for layers in 16 24; do
  TSPI_RAW_CHATML=1 TSPI_FFN_LAYERS="$layers" TSPI_FFN_MIN_ROWS=32 \
    TSPI_FFN_MICROBATCH=128 TSPI_FFN_OPS=gate,up,down QWEN_RKNN_FFN_BUDGET_MB=520 \
    bash scripts/bench.sh int8 "$MODEL" examples/ros-log-prompt.txt 1 80 4
done
~~~

为了测算子替换本身的收益，再测一份布局匹配的 CPU：只把 `int8` 改成 `cpu`，保留相同的层数和 `TSPI_FFN_OPS`。两边应使用相同模型、提示词、线程、`TSPI_FFN_MICROBATCH` 和生成上限；每组独立进程交替运行多次，报中位数及范围。系统页缓存没有清空，**冷轮**指进程内的首次推理，而非断电冷启动；**热轮**重做整个提示词，只保留模型与 NPU 权重缓存，不复用上一轮的 KV。验证开关用于单独的精度实验；纯计时请取消 `TSPI_FFN_VERIFY`。

从 JSONL 分别比较 `phase:"warmup"` 和 `phase:"measured"`；比较模型输出时看完整 `token_ids` 和 `stop_token`。从 stderr 检查 `FFN_NPU_GRAPH` 的 `distinct_executed_weights` 与 `FFN_NPU_CALLS`，避免把纯 CPU 回退当成 NPU 结果。`TSPI_FFN_MIN_ROWS` 控制送往 NPU 的最小行数，单 token 解码继续走 CPU。
