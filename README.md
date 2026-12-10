# 泰山派 Qwen 推理与 RK3566 NPU Prefill

泰山派可以用 CPU 常驻运行 Qwen2.5‑1.5B‑Instruct Q4_0。项目提供 `qwen-chat` 终端、带 System Prompt 缓存的 ROS 诊断和板上性能记录。先看 [Q4_0 常驻服务](#q4_0-常驻服务) 可以直接部署 CPU 版本。

在泰山派 RK3566 上，用 Rockchip **RKNN MatMul API** 加速 Qwen2.5‑Instruct 的部分 FFN 计算。INT8 后端支持 0.5B 和 1.5B 的 FFN 尺寸，FP16 后端支持 0.5B。llama.cpp 加载原始 GGUF，将选定层的 `gate`、`up`、`down` 投影在提示词预填充阶段交给 NPU。逐 token 解码由 CPU 执行。

这是基于 GGUF 和 RKNN MatMul 的独立实验。仓库提供源码、构建脚本和模拟 ROS 输入，模型和板卡依赖请按构建步骤获取。第三方依赖的条款见 [NOTICE](NOTICE.md)。

## 实测结果

在 2 GB 内存的泰山派 RK3566（4 核 Cortex-A55、llama.cpp b6051、CPU 4 线程）上，主要实测对比如下：

| 模型与配置 | 输入场景 | 热预填充 / 热首 token | 解码速度 | 进程峰值 RSS | 定位 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5‑0.5B Q4_K_M · CPU 基线 | 393 tok ROS 日志 | 29.20 s（13.46 tok/s） | 7.96 tok/s | — | 0.5B CPU 基线 |
| Qwen2.5‑0.5B Q4_K_M · NPU INT8 24 层 | 393 tok ROS 日志 | **8.20 s** | 7.56 tok/s | 982 MiB | 0.5B NPU 加速验证 |
| Qwen2.5‑1.5B Q4_K_M · CPU | 199 tok 精简日志 | 37.65 s（5.29 tok/s） | 3.63 tok/s | 1171.5 MiB | 1.5B 原始量化基线 |
| Qwen2.5‑1.5B Q4_0 · CPU (`CPU_REPACK`) | 199 tok 精简日志 | **9.46 s**（21.09 tok/s） | **4.73 tok/s** | 1402.2 MiB | A55 重排 4× 提速 |
| Qwen2.5‑1.5B Q4_0 · 常驻 + Prefix Cache | 199 tok 原日志（重算 125 tok） | **6.04 s**（含恢复） | 4.73 tok/s | 1383.6 MiB | 常驻前缀复用 |
| Qwen2.5‑1.5B Q4_0 · 常驻 + Prefix Cache | 59–76 tok 结构化事件（重算 11–28 tok） | **1.02–1.49 s**（含恢复） | 4.73 tok/s | 1383.6 MiB | **板端推荐部署方案** |

在 **Qwen2.5‑0.5B‑Instruct Q4_K_M** 上用 4 个 CPU 线程运行 393 token ROS 2 模拟日志：INT8 NPU 配置从 16 层扩大到 24 层后，预热后的预填充从 **14.49 s 降到 8.20 s**，首次推理从进程启动到首 token 的时间从 **20.00 s 降到 15.39 s**，相比纯 CPU 基线（**29.20 s**）明显提速。24 层配置实际执行了 69 路 NPU FFN 投影，进程峰值 RSS 约 **982 MiB**，两种 INT8 配置生成的 37 个 token 及结束标记一致。

在 **Qwen2.5‑1.5B‑Instruct** 上，2 GB 泰山派更适合使用 **Q4_0（利用 A55 的 `CPU_REPACK`）+ 常驻 Prefix Cache** 的纯 CPU 方案，完整数据、对照范围和 FP16 结果见 [实测与复现](docs/benchmarks.md)。

## 构建

需要 Linux ARM64、带可用 RKNPU 驱动的 RK3566、CMake、C++17 编译器、llama.cpp b6051 的源码和共享库，以及 RKNN Toolkit2 v2.3.2 中的 `rknn_api.h`、`rknn_matmul_api.h`。ARM64 的 `librknnrt.so` 使用板卡上已有的兼容版本，运行账户须有权访问板卡的 NPU。对照脚本还需要 Python 3。[llama.cpp b6051](https://github.com/ggml-org/llama.cpp/releases/tag/b6051) · [RKNN Toolkit2 v2.3.2](https://github.com/airockchip/rknn-toolkit2/releases/tag/v2.3.2)

先构建 llama.cpp 共享库：

~~~bash
git clone --depth 1 --branch b6051 https://github.com/ggml-org/llama.cpp.git /path/to/llama.cpp
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build /path/to/llama.cpp/build -j2 --target llama
~~~

再从本仓库根目录运行：

~~~bash
cmake -S . -B build \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build \
  -DRKNN_INCLUDE_DIR=/path/to/rknn/include \
  -DRKNN_LIBRARY=/path/to/librknnrt.so
cmake --build build -j2
~~~

产物在 `build/bin/`：`ffn_runner`、`libtspi_qwen_ffn_int8.so` 和 `libtspi_qwen_ffn_fp16.so`。两个库由脚本用进程级 `LD_PRELOAD` 加载；原型依赖 b6051 的 GGML 动态符号，按单进程单次模型加载与单槽位推理设计（不支持在同一进程中卸载并重载模型）。

## Q4_0 常驻服务

泰山派上的 CPU 服务使用 Qwen2.5-1.5B-Instruct Q4_0、4 个线程和 2048 token 上下文。需要 Linux ARM64、systemd、Python 3.9 或更新版本。按上面的 llama.cpp 配置步骤准备 b6051，然后构建服务端。

~~~bash
cmake --build /path/to/llama.cpp/build -j2 --target llama-server
~~~

下载大小为 1,066,227,232 字节的官方 Q4_0 文件。将服务端和模型放在服务账户能读取的目录中，例如 `/userdata` 下的项目目录。[固定版本 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_0.gguf)

~~~bash
SERVER=/path/to/llama.cpp/build/bin/llama-server
MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf
printf '%s  %s\n' dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb "$MODEL" | sha256sum -c -
sudo bash scripts/install-ros-service.sh "$SERVER" "$MODEL"
~~~

安装完成后，脚本会创建 `tspi-qwen` 系统用户与组，启用开机自启的 `tspi-qwen-ros.service`，预热固定指令的前缀缓存，并在 `127.0.0.1:18765` 提供推理。使用 `root` 或将普通用户加入 `tspi-qwen` 组（`sudo usermod -aG tspi-qwen "$USER"` 并重新登录）后，即可运行 `qwen-chat` 开始多轮对话；输入 `/clear` 清空历史，输入 `/exit` 或按 `Ctrl+D` 退出。

本机 ROS 诊断使用缓存的 System Prompt，接收一条结构化事件并返回 JSON。

~~~bash
printf '%s\n' 'odom=30Hz; abort reason=costmap update timeout; goal accepted; executing.' | \
  python3 /opt/tspi-qwen-ros/serve-ros-prefix.py diagnose
systemctl status tspi-qwen-ros.service
~~~

[时延和内存实测](docs/benchmarks.md#q4_0-常驻服务与固定指令缓存)

## 快速运行

下载 `qwen2.5-0.5b-instruct-q4_k_m.gguf` 并核对下面的 SHA-256。[Qwen 官方模型文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e/qwen2.5-0.5b-instruct-q4_k_m.gguf)

~~~text
74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db
~~~

~~~bash
MODEL=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
TSPI_RAW_CHATML=1 TSPI_FFN_LAYERS=24 TSPI_FFN_MIN_ROWS=32 QWEN_RKNN_FFN_BUDGET_MB=520 \
  bash scripts/bench.sh int8 "$MODEL" examples/ros-log-prompt.txt 1 80 4
~~~

这个命令运行一轮首次推理和一轮预热后推理。每轮在标准输出记录预填充、首 token、解码速度、token ID 和生成文本，NPU 统计写到标准错误。给普通文本提示词时省略 `TSPI_RAW_CHATML`，程序会应用模型的聊天模板。

若需要给 ROS 节点预留更多内存，可用 `TSPI_FFN_LAYERS=16`，并把 `QWEN_RKNN_FFN_BUDGET_MB` 设为 `360`。该变量以 MiB 为单位约束 RKNN 缓冲区预算；**为防止基准测试中静默回退 CPU 污染结果，超出预算或 NPU 投影失败时进程会直接中止，而非自动回退 CPU**。`TSPI_FFN_VERIFY` 接受 `0` 或 `1`（默认 `0`）。CPU、INT8 和 FP16 的复现命令见 [实测与复现](docs/benchmarks.md)。

## Qwen2.5‑1.5B‑Instruct

下载 `qwen2.5-1.5b-instruct-q4_k_m.gguf`，文件大小为 1,117,320,736 字节。[Qwen 官方固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf)

~~~text
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
~~~

1.5B 的 `gate` 和 `up` 各输出 8960 列。INT8 后端分成 4096、4096 和 768 列运行，再按原始位置拼接输出。`down` 一次处理 1536 列。用这个模型时需要重新构建本版本的 INT8 后端。

在这块 2 GB 泰山派上，1.5B 建议默认使用 CPU。前 2 层 INT8 将同一条 393 token 日志的热预填充从 75.50 s 降到 71.77 s，进程峰值 RSS 从约 1028 MiB 增至 1399 MiB。完整数据见 [实测与复现](docs/benchmarks.md)。

指定重复次数为 `0` 可以只做一次推理。命令接收普通文本日志，运行器套用模型的聊天模板，并输出一条包含回答和耗时的 JSON。

~~~bash
MODEL=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
TSPI_FFN_LAYERS=0 bash scripts/bench.sh cpu "$MODEL" examples/ros-compact.txt 0 96 4
~~~

测试 INT8 时可使用已通过样本精度检查的两层配置。

~~~bash
TSPI_FFN_LAYERS=2 TSPI_FFN_MIN_ROWS=32 TSPI_FFN_VERIFY=1 QWEN_RKNN_FFN_BUDGET_MB=135 \
  bash scripts/bench.sh int8 "$MODEL" examples/ros-compact.txt 0 96 4
~~~

用已格式化的 `examples/ros-log-prompt.txt` 时加上 `TSPI_RAW_CHATML=1`。测试预热后的速度时，用至少一次重复。

### 模型常驻与前缀缓存

用 llama.cpp b6051 的 `llama-server` 在本机保留一个推理槽位。将固定说明放在提示词开头，将最新日志放在最后。连续请求同一槽位时，`cache_prompt` 复用一致的 token 前缀。泰山派实测，末尾换成一条新导航事件后只需重算 12 个 token，首 token 为 **2.39 s**。先预热固定说明，再分析三份不同的精简日志，首 token 为 **4.45–6.55 s**。[服务接口](https://github.com/ggml-org/llama.cpp/blob/b6051/tools/server/README.md#post-completion-given-a-prompt-it-returns-the-predicted-completion) · [详细实测](docs/benchmarks.md)

复现实验会启动一个临时回环服务，结束后自动退出。先在 llama.cpp 的构建目录中构建 `llama-server`，再从本项目运行以下命令。

~~~bash
python3 scripts/probe-resident.py /path/to/llama-server "$MODEL" \
  examples/ros-compact.txt server.log
~~~

### 1.5B INT8 动态行数

启动进程前设置 `TSPI_FFN_DYNAMIC_ROWS=1`，让 1.5B 的 INT8 投影在 72 行和 128 行两种形状间切换。两种形状共用已量化的权重缓冲。默认使用固定 128 行。下列对照使用前 6 层的 `down` 投影，一轮新进程加两轮预热后重算。脚本关闭该对照的前缀缓存，并单独输出从进程启动到首 token 的时间。额外行数检查会记录各批次的抽样误差和完整投影输出指纹。每个权重首次执行时仍使用 4% 的抽样相对误差阈值。

~~~bash
SERVER=/path/to/llama-server
MODEL=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
for dynamic in 0 1; do
  cat "$MODEL" > /dev/null
  python3 scripts/probe-resident.py "$SERVER" "$MODEL" examples/ros-compact.txt \
    "server-rows-$dynamic.log" --tests prefill --full-prefill-repeats 3 \
    --preload build/bin/libtspi_qwen_ffn_int8.so \
    --override '^blk\.[0-5]\.ffn_down\.weight$=CPU' \
    --env TSPI_FFN_LAYERS=6 --env TSPI_FFN_OPS=down --env TSPI_FFN_MIN_ROWS=32 \
    --env TSPI_FFN_VERIFY=1 --env TSPI_FFN_VERIFY_ALL_ROWS=1 \
    --env QWEN_RKNN_FFN_BUDGET_MB=115 --env TSPI_FFN_DYNAMIC_ROWS="$dynamic" \
    > "rows-$dynamic.jsonl"
done
~~~

## 可选 Docker 开发环境（`ros2-dev-workflow`）

如需在开发机上统一运行 ROS 2 诊断脚本、验证脚本或使用 ARM64 交叉编译工具链，可直接启动可选开发容器（不影响泰山派板端原生部署；真实 RKNN NPU 推理仍需在 RK3566 硬件上执行）：

~~~bash
# Linux / macOS / WSL2
./scripts/run_dev.sh
./scripts/run_dev.sh python3 -m py_compile scripts/*.py scripts/qwen-chat
~~~

~~~powershell
# Windows (PowerShell + Docker Desktop)
.\scripts\run_dev.ps1
~~~

也支持在 VS Code 中通过 `.devcontainer/devcontainer.json` 直接 **Reopen in Container**。
