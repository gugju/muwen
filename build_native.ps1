param([string]$Python = "python", [string]$TensorRTPath)
if ($TensorRTPath) {
    $TensorRTPath = (Resolve-Path -LiteralPath $TensorRTPath -ErrorAction Stop).Path
    foreach ($dll in "nvinfer_10.dll", "nvonnxparser_10.dll") {
        if (-not (Test-Path -LiteralPath (Join-Path $TensorRTPath $dll) -PathType Leaf)) {
            throw "TensorRTPath must point to the directory containing $dll"
        }
    }
}
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYO3_PYTHON = (Get-Command $Python).Source
    if ((rustc -vV) -match "host: x86_64-pc-windows-gnu") {
        $gnu = Join-Path (rustc --print sysroot) "lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained"
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = Join-Path $gnu "x86_64-w64-mingw32-gcc.exe"
        $env:PATH = "$gnu;$env:PATH"
        $env:RUSTFLAGS = "-C link-self-contained=yes"
    }
    $dest = Join-Path $PSScriptRoot "native-bin"
    New-Item -ItemType Directory -Force $dest | Out-Null
    cargo build --manifest-path rust/Cargo.toml --locked --release -p vision-runtime
    if ($LASTEXITCODE) { throw "Rust runtime build failed" }
    $target = (cargo metadata --manifest-path rust/Cargo.toml --no-deps --format-version 1 | ConvertFrom-Json).target_directory
    Copy-Item -LiteralPath (Join-Path $target "release/vision-runtime.exe") -Destination $dest -Force
    maturin build --release --locked -m rust/python-bindings/Cargo.toml -i $env:PYO3_PYTHON --out $dest
    if ($LASTEXITCODE) { throw "maturin build failed" }
    @'
from pathlib import Path
import zipfile
root = Path("native-bin")
wheel = max(root.glob("vision_native-*.whl"), key=lambda p: p.stat().st_mtime_ns)
with zipfile.ZipFile(wheel) as archive:
    module, = [file for file in archive.namelist() if file.endswith(".pyd")]
    tmp = root / "vision_native.tmp"
    tmp.write_bytes(archive.read(module))
    tmp.replace(root / "vision_native.pyd")
import vision_backend as backend
assert backend.native and backend.native.API_VERSION == 2
print("Rust extension ready", backend.native.__file__)
'@ | & $env:PYO3_PYTHON -
    if ($LASTEXITCODE) { throw "Rust extension check failed" }
    if ($TensorRTPath) {
        Set-Content -Encoding utf8 -LiteralPath (Join-Path $dest "tensorrt-path.txt") -Value $TensorRTPath
    }
} finally {
    Pop-Location
}
