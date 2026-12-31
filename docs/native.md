# V8.1.1 混合架构与部署

## 从训练到实时检测

1. 使用原有 Python 工作流完成训练。在「部署与远程」选择可信的本地检测或分割权重，选择 ONNX，点击「导出并验证」。
2. 安装原生组件后，导出程序会先用 Python 验证 CPU FP32 前向计算，再启动部署包内的 Rust 引擎验证模型加载。只有两项成功才发布目录。暂存文件在失败时自动清理。
3. 点击「用于实时检测」，或在「模型应用」选择部署包的 `model.onnx` 并读取类别。切换不会自动打开摄像头。输入边长按导出规格锁定，设备列表显示「自动」、CPU 和可用的 GPU 引擎。选择引擎后再开始检测。
4. 选择本地视频或 USB 摄像头，勾选出现事件类别并开始检测。SEG 实时预览按目标框计数。图片自动标注继续使用 `.pt`。

只有来自可信来源的部署包才应运行。模型 SHA-256 用于检查文件和清单是否一致，无法证明发布者身份。

## 设备检测与缓存

- 「读取模型类别」会在所选 Python 环境中启动独立程序，枚举 CUDA 设备并尝试注册执行提供程序。重新读取可刷新设备。下拉框的提示会给出检测失败的原因。设备编号由 CUDA 决定。
- 新建 ONNX 配置的「自动」优先 TensorRT，其次 CUDA，最后 CPU。若选择时可用但构建模型失败，请根据错误信息检查运行库或手动切换。手动指定的设备不可用时不会悄悄改用另一设备。旧版 ONNX 的数字配置保留为 CUDA，留空仍为 CPU。PT 保留自己的设备设置。
- 目标机需准备与 ONNX Runtime 匹配的 NVIDIA 驱动、CUDA、cuDNN 和 TensorRT。部署包勾选 NVIDIA 组件后附带 ONNX Runtime 的 GPU 插件，外部 NVIDIA 运行库单独安装。验证组合为 Windows x64、RTX 5060 Laptop GPU、ONNX Runtime 1.28.0、CUDA 13、TensorRT 10.16.1.11。
- 桌面端会查找所选环境的 tensorrt_libs 和 torch/lib。也可将 TENSORRT_ROOT 指向官方 TensorRT 解压目录或直接包含 nvinfer_10.dll、nvonnxparser_10.dll 的目录。构建时可追加 -TensorRTPath 指向 DLL 所在目录，写入本机 native-bin/tensorrt-path.txt。显式环境变量优先。独立部署时可将运行库置于 EXE 同级的 tensorrt_libs 目录，或使用 TENSORRT_ROOT 和进程 PATH。
- 桌面端首次构建时显示等待秒数，允许停止，等待上限为 15 分钟。加载完成后显示实际引擎及缓存状态。缓存位于 %LOCALAPPDATA%\Muwen\trt-v1，可用 MUWEN_TRT_CACHE 指向专用绝对目录。请只用本机可信、非共享的缓存目录。缓存键包含模型 SHA-256、GPU UUID、CUDA 驱动 API 版本、TensorRT 版本和 ONNX Runtime DLL 指纹。
- 启动时检查缓存文件摘要，未完成或损坏的条目会重建。相同条目正在构建时，其他进程会报告占用。升级显卡驱动、运行库或需要释放空间时，可在关闭全部推理进程后清空专用缓存。缓存不随模型发布。
- 本机 YOLO11n 640 的两轮单图验证中，首次构建并出图分别耗时 74.4 秒、62.6 秒，第二次自动选中 TensorRT 并复用缓存后分别为 3.5 秒、1.4 秒。每次均检出 5 个目标。耗时包括程序启动、模型加载及图片读写。此数据只适用于该次测试。

## 独立 Windows 部署

复制整个部署包，保留 `manifest.json`、模型、EXE、DLL 和许可文件。目标机的单图推理无需 Python。请在可写的部署包目录中运行以下 PowerShell 命令。

~~~powershell
.\vision-runtime.exe D:\images\sample.jpg --conf 0.25
.\vision-runtime.exe --probe
.\vision-runtime.exe D:\images\sample.jpg --device auto
.\vision-runtime.exe D:\images\sample.jpg --device cuda:0
.\vision-runtime.exe D:\images\sample.jpg --device tensorrt:0
~~~

每次生成独立的 `predictions/run-*` 目录，含 `preview.png` 和 `results.json`。JSON 包含类别、置信度、原图像素坐标 xyxy 与耗时，SEG 预览叠加实例掩膜。支持 JPEG、PNG 和 BMP。分割预览采用原型网格近邻采样，不能作为逐像素等价的训练标签。

- 默认打包 CPU 运行库。需要独立 GPU 推理时，使用装有 onnxruntime-gpu 的导出环境，勾选「附带 NVIDIA 推理组件」。目标机需匹配的驱动、CUDA 和 cuDNN。不要在同一环境叠装 CPU 与 GPU 版 ONNX Runtime。
- 独立 EXE 未传 --device 时仍使用 CPU。results.json 中 device 记录所选引擎，cache 为 built、hit、none 或 off。ONNX Runtime 可以把部分不受支持的算子分配给 CPU。
- 仅处理平台导出的单输入静态 FP32 检测和分割模型，输入为 1×3×S×S。支持常规 YOLO 输出 [1,4+类别数+掩膜通道数,N] 和端到端输出 [1,N,6+掩膜通道数]。常规输出使用同类 NMS，IoU 为 0.7，最多保留 300 个目标。端到端输出不重复 NMS。形状不支持或有歧义时拒绝解码。导出验证不保证每个第三方模型的解码语义。
- 目标机若使用原来的 Python 脚本，请参阅[部署指南](deployment.md)。TorchScript 仍走 Python。

## 构建与回退

工具箱可从纯 Python 安装启动。原生组件需另行构建，Git 仅保存源码、依赖锁文件和构建脚本。Windows x64 构建使用 Python 3.11、Rust stable、Cargo 和 Maturin。MSVC 工具链需要相应的 C++ 构建工具，GNU 构建使用 Rust 自带的链接器。先退出正在加载扩展的工具箱。

~~~powershell
python -m pip install maturin
pwsh -NoProfile -File build_native.ps1 -Python (Get-Command python).Source
pwsh -NoProfile -File launch_tool.ps1 -CheckOnly
~~~

脚本将发行版 wheel、`vision_native.pyd` 和 `vision-runtime.exe` 放入仓库的 `native-bin`，无需全局安装扩展。ONNX 运行库从所选 Python 环境获取，本次验证使用 ONNX Runtime 1.28.0。独立 EXE 使用动态加载，缺少 DLL 时请检查部署包是否完整。

在新的 PowerShell 会话中执行以下命令可临时停用原生组件。关闭该会话即可恢复默认行为。原有训练、标注、数据集浏览、PT 检测和 Python 部署脚本可继续使用。

~~~powershell
$env:VISION_BACKEND = "python"
python yolo_tool.py
~~~

## 代码与数据路径

| 入口 | 分工 |
|---|---|
| vision_backend.py 和 rust/python-bindings | 检查扩展 API 版本。未安装或不兼容时使用 Python。PyO3 在批量扫描、哈希和缩略图计算时释放 GIL。 |
| dataset_library.py 和 rust/vision-core | 每批 64 张按输入顺序并行计算 SHA-256、查找最新标注，Python 负责重复标记、图片校验和复核版本。YOLO 数值解析失败后交回 Python 生成错误信息。 |
| 缩略图 | JPEG 走 Pillow，RGB 格式的 PNG、BMP 可用 Rust。只缓存小图，绘制标注前读缓存。缓存位于 %LOCALAPPDATA%/Muwen/thumbs-v1，以文件路径、标识、修改时间、字节数、尺寸和后端区分，按分区清理。关闭工具箱后可删除缓存目录。 |
| live_worker.py 和 native_runtime.py | Python OpenCV 负责采集、事件及预览。Rust 常驻进程逐帧接收 8 字节小端宽高和 BGR 数据，逐行返回 JSON。控制管道关闭会停止采集。桌面端只执行本机安装的 EXE，并加载所选环境的 DLL。 |
| rust/vision-runtime | 校验模型后加载 ONNX Runtime。负责等比缩放和填充、解码、坐标还原、框和分割预览。训练、Qt 和 SQLite 仍由 Python 管理。 |

## 可复现的本机测试

~~~powershell
python benchmarks/pipeline.py --images 300 --repeat 5
python benchmarks/runtime.py D:\bundle\model.onnx D:\images\bus.jpg --compare --video
python benchmarks/runtime.py D:\bundle\model.onnx D:\images\bus.jpg --device 0 --repeat 40
python docs/smoke_deploy.py
# 可选，需要 NVIDIA 设备和可信的 ONNX 部署包，使用独立的临时缓存测试中断、构建和复用
python docs/smoke_tensorrt.py D:\bundle\model.onnx D:\images\bus.jpg
python benchmarks/runtime.py D:\bundle\model.onnx D:\images\bus.jpg --device tensorrt:0 --video --compare
cargo test --manifest-path rust/Cargo.toml --workspace --release --locked
~~~

以下为 v8.0 基线。在 Ryzen 9 8940HX 和 RTX 5060 笔记本上，300 张合成 1080p JPEG 的扫描中位数为 Rust 450 ms、Python 620 ms，均为 5 次。Rust 路径的 24 张 JPEG 缩略图首次生成约 269 ms，命中缓存后中位数约 54 ms。首次生成和缓存读取的收益由两种后端共享。

下表使用 YOLO11n，输入边长 640，重复传输同一张 bus.jpg 解码帧 40 次，含管道传输、预处理、推理和解码。采集、Qt 绘制、事件落盘和训练均未计入。

| 设备 | 含启动首帧 | 热运行中位数 | P95 |
|---|---:|---:|---:|
| CPU | 429 ms | 45.39 ms | 55.18 ms |
| CUDA 0 | 2167 ms | 21.95 ms | 30.55 ms |

同图与 Python Ultralytics 的 ONNX CPU 推理对照，YOLO11n CUDA 和 YOLO26n CPU 各匹配到 5 个框，最大角点差分别为 0.30 和 0.25 像素。另用临时 YOLO11 检测和分割模型测试导出、独立执行和原有脚本。以上为单机功能与耗时测试，不能据此推断训练加速或业务数据集精度。
