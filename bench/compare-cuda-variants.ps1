param(
    [ValidateRange(1, 2147483647)]
    [int]$Runs = 5,

    [ValidateRange(1, 2147483647)]
    [int]$Stride = 4,

    [string]$Output = 'cuda-variants.csv',

    [switch]$SampleOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cli = Join-Path $root 'build-cuda/Release/pcb_cli.exe'
if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw 'Build the CUDA CLI first.' }
$weights = Join-Path $root 'weights.bin'
if (-not (Test-Path -LiteralPath $weights -PathType Leaf)) {
    $weights = Join-Path $root 'artifacts/weights.bin'
}
$pair = Join-Path $root 'DeepPCB/PCBData/group20085/20085/20085291'

function New-Mosaic($Source, $Destination) {
    $image = [System.Drawing.Bitmap]::new($Source)
    try {
        $mosaic = [System.Drawing.Bitmap]::new(3 * $image.Width, 3 * $image.Height)
        try {
            $graphics = [System.Drawing.Graphics]::FromImage($mosaic)
            try {
                for ($y = 0; $y -lt 3; $y++) {
                    for ($x = 0; $x -lt 3; $x++) {
                        $graphics.DrawImageUnscaled($image, $x * $image.Width, $y * $image.Height)
                    }
                }
            } finally { $graphics.Dispose() }
            $mosaic.Save($Destination, [System.Drawing.Imaging.ImageFormat]::Png)
        } finally { $mosaic.Dispose() }
    } finally { $image.Dispose() }
}

function Invoke-Detector($Arguments) {
    $json = & $cli @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Detector failed with exit code $LASTEXITCODE." }
    $json | ConvertFrom-Json
}

function Box-Key($Box) {
    "$($Box.x),$($Box.y),$($Box.w),$($Box.h),$($Box.class_id)"
}

function Measure-Workload($Name, $TestImage, $ReferenceImage) {
    Write-Host "Measuring $Name at stride $Stride"
    $common = @('detect', '--weights', $weights, '--test', $TestImage,
                '--ref', $ReferenceImage, '--stride', $Stride)
    $serial = Invoke-Detector ($common + @('--backend', 'serial'))
    $expected = @{}
    foreach ($box in $serial.detections) { $expected[(Box-Key $box)] = $box.score }
    $baselineMs = $previousMs = 0.0

    foreach ($variant in 'baseline', 'shared-weights', 'tiled', 'streams', 'cooperative') {
        Write-Host "  $variant"
        $gpu = Invoke-Detector ($common + @('--backend', 'cuda', '--cuda-variant', $variant,
                                            '--warmup', '1', '--runs', $Runs))
        $scan = $gpu.summary.scan_ms
        if ($scan.mean -le 0) { throw "Expected a positive scan time for $variant." }
        if ($variant -eq 'baseline') { $baselineMs = $scan.mean }
        $matches = $gpu.window_count -eq $serial.window_count -and
                   @($gpu.detections).Count -eq $expected.Count
        $matched = @{}
        $maxDelta = 0.0
        foreach ($box in $gpu.detections) {
            $key = Box-Key $box
            if (-not $expected.ContainsKey($key) -or $matched.ContainsKey($key)) {
                $matches = $false
                continue
            }
            $matched[$key] = $true
            $maxDelta = [math]::Max($maxDelta, [math]::Abs($expected[$key] - $box.score))
        }
        $throughput = @($gpu.runs | ForEach-Object { 1000.0 * $gpu.window_count / $_.scan_ms })
        $throughputMean = ($throughput | Measure-Object -Average).Average
        $varianceSum = ($throughput | ForEach-Object {
            [math]::Pow($_ - $throughputMean, 2)
        } | Measure-Object -Sum).Sum
        $stepSpeedup = if ($previousMs -gt 0 -and $variant -ne 'cooperative') { $previousMs / $scan.mean }

        [pscustomobject]@{
            Workload = $Name
            Stride = $Stride
            Windows = $gpu.window_count
            Runs = $Runs
            Variant = $variant
            Tiled = $gpu.cuda_tiled
            SetupMs = $gpu.cuda_setup_ms
            ScanMeanMs = $scan.mean
            ScanStdDevMs = $scan.stddev
            TotalMeanMs = $gpu.summary.total_ms.mean
            TotalStdDevMs = $gpu.summary.total_ms.stddev
            KernelSumMeanMs = ($gpu.runs.cuda_kernel_ms | Measure-Object -Average).Average
            DownloadSumMeanMs = ($gpu.runs.cuda_download_ms | Measure-Object -Average).Average
            WindowsPerSecondMean = $throughputMean
            WindowsPerSecondStdDev = [math]::Sqrt($varianceSum / $throughput.Count)
            SpeedupVsBaseline = $baselineMs / $scan.mean
            SpeedupVsPrevious = $stepSpeedup
            MaxMatchedScoreDiff = $maxDelta
            DetectionsMatchSerial = $matches -and $maxDelta -le 1e-4
        }
        $previousMs = $scan.mean
    }
}

$testImage = "${pair}_test.jpg"
$referenceImage = "${pair}_temp.jpg"
$rows = @(Measure-Workload 'sample' $testImage $referenceImage)
if (-not $SampleOnly) {
    Add-Type -AssemblyName System.Drawing
    $prefix = Join-Path ([IO.Path]::GetTempPath()) ("pcb-" + [guid]::NewGuid())
    $largeTest = "$prefix-test.png"
    $largeRef = "$prefix-ref.png"
    try {
        New-Mosaic $testImage $largeTest
        New-Mosaic $referenceImage $largeRef
        $rows += @(Measure-Workload 'mosaic-3x3' $largeTest $largeRef)
    } finally {
        Remove-Item -LiteralPath $largeTest, $largeRef -ErrorAction SilentlyContinue
    }
}

$rows | Export-Csv -LiteralPath $Output -NoTypeInformation
$rows | Format-Table Workload, Variant, Tiled, ScanMeanMs, SpeedupVsBaseline, SpeedupVsPrevious, DetectionsMatchSerial
if ($rows | Where-Object { -not $_.DetectionsMatchSerial }) {
    throw "CUDA detections differed from serial. See $Output."
}
