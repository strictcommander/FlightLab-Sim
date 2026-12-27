# 从界面中的折纸飞机路径生成 Windows 多尺寸图标。
param([Parameter(Mandatory=$true)][string]$OutputFile)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
function New-PlaneGlyph([int]$Size) {
    $image = New-Object System.Drawing.Bitmap($Size, $Size)
    $graphics = [System.Drawing.Graphics]::FromImage($image)
    $graphics.SmoothingMode = 'AntiAlias'
    $graphics.ScaleTransform($Size / 42.0, $Size / 42.0)
    $layers = @(
        @{ Color = '#1D5EE4'; Vertices = @(2,24,36,5,40,6,24,37,20,36,17,26) }
        @{ Color = '#73C5FF'; Vertices = @(7,24,34,10,18,26) }
        @{ Color = '#123E99'; Vertices = @(17,26,36,7,22,28,20,36) }
        @{ Color = '#1D5EE4'; Vertices = @(3,30,14,28,8,34) }
    )
    foreach ($layer in $layers) {
        $brush = New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml($layer.Color))
        [System.Drawing.PointF[]]$points = for ($i=0; $i -lt $layer.Vertices.Count; $i+=2) {
            [System.Drawing.PointF]::new($layer.Vertices[$i], $layer.Vertices[$i+1])
        }
        $graphics.FillPolygon($brush, $points)
        $brush.Dispose()
    }
    $stream = [System.IO.MemoryStream]::new()
    $image.Save($stream, [System.Drawing.Imaging.ImageFormat]::Png)
    $result = $stream.ToArray()
    $stream.Dispose()
    $image.Dispose()
    $graphics.Dispose()
    return ,$result
}
$levels = @(16, 24, 32, 48, 64, 128, 256)
$blocks = @{}
$writer = [System.IO.BinaryWriter]::new([System.IO.File]::Open($OutputFile, 'CreateNew'))
try {
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]$levels.Count)
    $cursor = 6 + $levels.Count * 16
    foreach ($size in $levels) {
        $blocks[$size] = New-PlaneGlyph $size
        $sizeByte = [byte]($size % 256)
        $writer.Write($sizeByte)
        $writer.Write($sizeByte)
        $writer.Write([uint16]0)
        $writer.Write([uint16]1)
        $writer.Write([uint16]32)
        $writer.Write([int]$blocks[$size].Length)
        $writer.Write([int]$cursor)
        $cursor += $blocks[$size].Length
    }
    foreach ($size in $levels) { $writer.Write([byte[]]$blocks[$size]) }
} finally {
    $writer.Dispose()
}
