#requires -Version 7.0
<#
.SYNOPSIS
在 Windows x64 构建可离线使用的飞行工坊。只写入两个全新目录。
.DESCRIPTION
准备 WebView2 SDK（解压 Microsoft.Web.WebView2 1.0.3405.78）、MinGW-w64、
.NET Framework 4.8、Node 20 以上版本和 Python 3.13 x64。运行时需要 WebView2。
在 studio 目录运行 npm install 和独立环境的 python -m pip install -r requirements.txt。
DracoLicense 指向本地 Google Draco 的许可证文本。示例可选，省略时从用户自己的模型开始。
.EXAMPLE
./build.ps1 -Destination ../portable -Work ../buildtemp -WebView2 ../sdk -DracoLicense ../Draco.txt
#>
param(
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string]$Work,
    [Parameter(Mandatory)][string]$WebView2,
    [Parameter(Mandatory)][string]$DracoLicense,
    [string]$Python='python.exe',
    [string]$Compiler='g++.exe',
    [string]$Forward=(Join-Path $PSScriptRoot '..\forward'),
    [string]$Modules=(Join-Path $PSScriptRoot 'node_modules'),
    [string]$Demo,
    [string]$Primary
)
$ErrorActionPreference='Stop'
if(!$IsWindows -or ![Environment]::Is64BitProcess){throw '请在 Windows x64 中运行'}
function Get-FullName([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}
function Get-NewDirectory([string]$Path) {
    $path=Get-FullName $Path
    if(Test-Path -LiteralPath $path){throw "目录已存在，请另选位置 $path"}
    if(!(Test-Path -LiteralPath (Split-Path -Parent $path) -PathType Container)){throw "父目录不存在 $path"}
    return $path
}
function Copy-NewFile([string]$From,[string]$To) {
    [System.IO.File]::Copy($From,$To,$false)
}
$src=$PSScriptRoot
$out=Get-NewDirectory $Destination
$b=Get-NewDirectory $Work
if($out.TrimEnd('\') -eq $b.TrimEnd('\')){throw '构建和交付目录必须分开'}
$py=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$gcc=(Get-Command $Compiler -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$csc=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$sdk=(Resolve-Path -LiteralPath $WebView2).Path
$nodeModules=(Resolve-Path -LiteralPath $Modules).Path
$engine=(Resolve-Path -LiteralPath $Forward).Path
if((Split-Path -Leaf $engine) -cne 'forward'){throw '成像包目录名称必须为 forward'}
$draco=(Resolve-Path -LiteralPath $DracoLicense).Path
$ui=Join-Path $out '界面'
$licenses=Join-Path $out '许可'
$views=@((Join-Path $src 'build.js'),$ui,$nodeModules)
if($Demo){$views+=(Resolve-Path -LiteralPath $Demo).Path}
if($Primary){
    if(!$Demo){throw '指定主示例时请同时提供原示例'}
    $views+=(Resolve-Path -LiteralPath $Primary).Path
}
$lib=Join-Path $sdk 'lib\net462'
$core=Join-Path $lib 'Microsoft.Web.WebView2.Core.dll'
$forms=Join-Path $lib 'Microsoft.Web.WebView2.WinForms.dll'
$loader=Join-Path $sdk 'runtimes\win-x64\native\WebView2Loader.dll'
foreach($file in @($csc,$core,$forms,$loader,$draco,"$engine\build.py","$engine\raycore.cpp")){
    if(!(Test-Path -LiteralPath $file -PathType Leaf)){throw "缺少依赖 $file"}
}
$required=@('PYINSTALLER_CONFIG_DIR','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','TMP','TEMP','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','PYTHONUTF8','PYTHONPATH')
$previous=@{}
foreach($key in $required){$previous[$key]=[Environment]::GetEnvironmentVariable($key)}
New-Item -ItemType Directory -Path $out,$b,$licenses,"$out\生成结果" | Out-Null
Push-Location -LiteralPath $b
try {
    $env:PYINSTALLER_CONFIG_DIR=Join-Path $b 'config'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $env:TMP=$b
    $env:TEMP=$b
    $env:PYTHONNOUSERSITE='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:PYTHONUTF8='1'
    $env:PYTHONPATH=Split-Path -Parent $engine
    $toolInfo=& $py -B -c 'import sys,struct,sysconfig,cv2,numpy,PyInstaller,json; assert sys.version_info[:2]==(3,13) and struct.calcsize("P")==8 and hasattr(cv2,"aruco");print(json.dumps([sys.base_prefix,sysconfig.get_path("purelib")]))'
    if($LASTEXITCODE){throw '检查 Python 版本及构建依赖'}
    $basePy,$site=($toolInfo | ConvertFrom-Json)
    & node @views
    if($LASTEXITCODE){throw '界面构建失败'}
    & $py -B "$engine\build.py" --output $b --compiler $gcc
    if($LASTEXITCODE){throw '成像库编译失败'}
    & $py -B -m PyInstaller --onedir --noupx --name FlightRender --contents-directory lib --distpath $out --workpath $b --specpath $b --paths (Split-Path -Parent $engine) --add-binary "$b\raycore.dll;forward" --exclude-module scipy --exclude-module PIL --exclude-module matplotlib --exclude-module tkinter --log-level WARN "$src\capture.py"
    if($LASTEXITCODE){throw '成像器打包失败'}
    & "$src\icon.ps1" -OutputFile "$b\flight.ico"
    foreach($file in @($core,$forms,$loader)){Copy-NewFile $file (Join-Path $out (Split-Path -Leaf $file))}
    $argsApp=@('/nologo','/target:winexe','/platform:x64','/optimize+','/codepage:65001',"/out:$out\飞行工坊.exe",'/r:System.dll','/r:System.Core.dll','/r:System.Web.Extensions.dll','/r:System.Drawing.dll','/r:System.Windows.Forms.dll',"/r:$core","/r:$forms","/win32icon:$b\flight.ico")
    & $csc @argsApp "$src\Studio.cs" "$src\Frames.cs"
    if($LASTEXITCODE){throw '桌面入口编译失败'}
    foreach($libName in @('three','three-mesh-bvh','lucide')){Copy-NewFile "$nodeModules\$libName\LICENSE" "$licenses\$libName.txt"}
    Copy-NewFile "$nodeModules\meshoptimizer\LICENSE.md" "$licenses\meshoptimizer.txt"
    Copy-NewFile $draco "$licenses\Draco.txt"
    Copy-NewFile "$basePy\LICENSE.txt" "$licenses\Python.txt"
    foreach($name in @('LICENSE','NOTICE')){Copy-NewFile "$sdk\$name.txt" "$licenses\WebView2_$name.txt"}
    foreach($pkg in @('numpy-2.2.6','opencv_python_headless-4.12.0.88')){
        Copy-NewFile "$site\$pkg.dist-info\LICENSE.txt" "$licenses\$pkg-LICENSE.txt"
    }
    Copy-NewFile "$site\opencv_python_headless-4.12.0.88.dist-info\LICENSE-3RD-PARTY.txt" "$licenses\opencv_python_headless-4.12.0.88-LICENSE-3RD-PARTY.txt"
    foreach($name in @('飞行工坊.exe','界面\index.html','界面\studio.js','FlightRender\FlightRender.exe','FlightRender\lib\forward\raycore.dll')){
        if((Get-Item -LiteralPath "$out\$name").Length -eq 0){throw "空文件 $name"}
    }
    Write-Output "已生成 $out\飞行工坊.exe"
} finally {
    Pop-Location
    foreach($key in $required){[Environment]::SetEnvironmentVariable($key,$previous[$key])}
}
