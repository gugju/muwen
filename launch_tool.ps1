param(
    [string]$PythonExe = '',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
# Keep this launcher ASCII-only for Windows PowerShell 5.1 as well as pwsh 7.

function Show-InstallHelp([string]$Message, [string]$Interpreter) {
    Write-Host $Message -ForegroundColor Yellow
    Write-Host 'Customer-provided environment required. Nothing is downloaded or installed automatically.'
    Write-Host 'Python: https://www.python.org/downloads/'
    Write-Host 'Miniconda: https://docs.conda.io/projects/miniconda/en/latest/'
    Write-Host 'GPU / PyTorch: https://pytorch.org/get-started/locally/'
    if ($Interpreter) {
        Write-Host ('Install GUI dependencies in this environment: "' + $Interpreter + '" -m pip install PySide6 Pillow')
    }
    Write-Host 'Training dependencies and annotation editors can be installed separately; see README.md.'
    if (-not $CheckOnly) { [void](Read-Host 'Press Enter to close') }
}

if (-not $PythonExe) {
    $configPath = Join-Path $PSScriptRoot 'config.json'
    if (Test-Path -LiteralPath $configPath -PathType Leaf) {
        try {
            $savedConfig = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($savedConfig.gui_python_exe -and (Test-Path -LiteralPath $savedConfig.gui_python_exe -PathType Leaf)) {
                $PythonExe = [string]$savedConfig.gui_python_exe
            } elseif ($savedConfig.python_exe -and (Test-Path -LiteralPath $savedConfig.python_exe -PathType Leaf)) {
                $PythonExe = [string]$savedConfig.python_exe
            }
        } catch { }
    }
}
if (-not $PythonExe) {
    $candidatePaths = @(
        'D:\00software\anaconda\envs\yolo\python.exe',
        (Join-Path $env:USERPROFILE 'anaconda3\envs\yolo\python.exe'),
        (Join-Path $env:USERPROFILE 'miniconda3\envs\yolo\python.exe'),
        (Join-Path $env:ProgramData 'anaconda3\envs\yolo\python.exe')
    )
    $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pathPython) { $candidatePaths += $pathPython.Source }
    foreach ($candidate in $candidatePaths) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $PythonExe = $candidate
            break
        }
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    Show-InstallHelp 'Python was not found. Install your environment, then select its python.exe.' ''
    exit 2
}
try {
    # Avoid embedded quotes: PowerShell 5.1's legacy native argument binder
    # strips them, unlike PowerShell 7's standard argument passing.
    $probeOutput = & $PythonExe -c 'import PySide6; from PIL import Image' 2>&1
    $probeExit = $LASTEXITCODE
} catch {
    $probeOutput = $_.Exception.Message
    $probeExit = 1
}
if ($probeExit -ne 0) {
    Write-Host ($probeOutput | Out-String)
    Show-InstallHelp 'The selected Python cannot load PySide6 / Pillow.' $PythonExe
    exit 3
}
Write-Host ('GUI environment ready: ' + $PythonExe)
if ($CheckOnly) { exit 0 }

$windowPython = Join-Path (Split-Path -Parent $PythonExe) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $windowPython -PathType Leaf)) { $windowPython = $PythonExe }
$entryPoint = Join-Path $PSScriptRoot 'yolo_tool.py'
# pythonw already avoids a console. Hidden also suppresses Qt's main window.
Start-Process -FilePath $windowPython -ArgumentList ('"' + $entryPoint + '"') -WorkingDirectory $PSScriptRoot -WindowStyle Normal
