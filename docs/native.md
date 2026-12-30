# v8.0 混合架构与部署

## 从训练到实时检测

1. 使用原有 Python 工作流完成训练。在「部署与远程」选择可信的本地检测或分割权重，选择 ONNX，点击「导出并验证」。
2. 安装原生组件后，导出程序会先用 Python 验证 CPU FP32 前向计算，再启动部署包内的 Rust 引擎验证模型加载。只有两项成功才发布目录。暂存文件在失败时自动清理。
3. 点击「用于实时检测」，或在「模型应用」选择部署包的 `model.onnx` 并读取类别。切换不会自动打开摄像头。输入边长按导出规格锁定，设备留空或填 `cpu` 使用 CPU，填 `0` 使用第一张 NVIDIA GPU。
4. 选择本地视频或 USB 摄像头，勾选出现事件类别并开始检测。SEG 实时预览按目标框计数。图片自动标注继续使用 `.pt`。

只有来自可信来源的部署包才应运行。模型 SHA-256 用于检查文件和清单是否一致，无法证明发布者身份。

## 独立 Windows 部署

复制整个部署包，保留 `manifest.json`、模型、EXE、DLL 和许可文件。目标机的单图推理无需 Python。请在可写的部署包目录中运行以下 PowerShell 命令。

~~~powershell
.\vision-runtime.exe D:\images\sample.jpg --conf 0.25
.\vision-runtime.exe D:\images\sample.jpg --device cuda:0
~~~

每次生成独立的 `predictions/run-*` 目录，含 `preview.png` 和 `results.json`。JSON 包含类别、置信度、原图像素坐标 xyxy 与耗时，SEG 预览叠加实例掩膜。支持 JPEG、PNG 和 BMP。分割预览采用原型网格近邻采样，不能作为逐像素等价的训练标签。

- 默认打包 CPU 运行库。需要独立 GPU 推理时，使用装有 onnxruntime-gpu 的导出环境，勾选「附带 NVIDIA 推理组件」。目标机需匹配的驱动、CUDA 和 cuDNN。不要在同一环境叠装 CPU 与 GPU 版 ONNX Runtime。
- `--device tensorrt:0` 是可选接口，另需匹配的 TensorRT 运行库。本机缺少 nvinfer_10.dll，未验证成功。请求的执行提供程序无法注册时会报错。ONNX Runtime 仍可为不支持的算子分配 CPU。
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
cargo test --manifest-path rust/Cargo.toml --workspace --release --locked
~~~

在 Ryzen 9 8940HX 和 RTX 5060 笔记本上，300 张合成 1080p JPEG 的扫描中位数为 Rust 450 ms、Python 620 ms，均为 5 次。Rust 路径的 24 张 JPEG 缩略图首次生成约 269 ms，命中缓存后中位数约 54 ms。首次生成和缓存读取的收益由两种后端共享。

下表使用 YOLO11n，输入边长 640，重复传输同一张 bus.jpg 解码帧 40 次，含管道传输、预处理、推理和解码。采集、Qt 绘制、事件落盘和训练均未计入。

| 设备 | 含启动首帧 | 热运行中位数 | P95 |
|---|---:|---:|---:|
| CPU | 429 ms | 45.39 ms | 55.18 ms |
| CUDA 0 | 2167 ms | 21.95 ms | 30.55 ms |

同图与 Python Ultralytics 的 ONNX CPU 推理对照，YOLO11n CUDA 和 YOLO26n CPU 各匹配到 5 个框，最大角点差分别为 0.30 和 0.25 像素。另用临时 YOLO11 检测和分割模型测试导出、独立执行和原有脚本。以上为单机功能与耗时测试，不能据此推断训练加速或业务数据集精度。
