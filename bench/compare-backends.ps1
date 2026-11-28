param(
    [ValidateRange(1, 2147483647)]
    [int]$Threads = 4,

    [ValidateRange(1, 2147483647)]
    [int]$Runs = 5,

    [ValidateSet('static', 'dynamic')]
    [string]$Schedule = 'static',

    [switch]$Cuda
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cli = Join-Path $root 'build/Release/pcb_cli.exe'
if ($Cuda) {
    $cli = Join-Path $root 'build-cuda/Release/pcb_cli.exe'
}
$weights = Join-Path $root 'weights.bin'
if (-not (Test-Path -LiteralPath $weights -PathType Leaf)) {
    $weights = Join-Path $root 'artifacts/weights.bin'
}
$pair = Join-Path $root 'DeepPCB/PCBData/group20085/20085/20085291'
$common = @('detect', '--weights', $weights, '--test', "${pair}_test.jpg",
            '--ref', "${pair}_temp.jpg", '--warmup', '1', '--runs', $Runs)

$serialJson = & $cli @common --backend serial
if ($LASTEXITCODE -ne 0) { throw "Serial benchmark failed (exit $LASTEXITCODE)." }
$serial = $serialJson | ConvertFrom-Json

$openmpJson = & $cli @common --backend openmp --threads $Threads --schedule $Schedule
if ($LASTEXITCODE -ne 0) { throw "OpenMP benchmark failed (exit $LASTEXITCODE)." }
$openmp = $openmpJson | ConvertFrom-Json

$serialMs = $serial.summary.total_ms.mean
$openmpMs = $openmp.summary.total_ms.mean
if ($serialMs -le 0 -or $openmpMs -le 0) { throw 'Expected positive benchmark times.' }

[pscustomobject]@{
    RunsPerBackend   = $Runs
    Schedule         = $Schedule
    RequestedThreads = $Threads
    ActualTeams      = $openmp.runs.team_size -join ', '
    SerialMeanMs     = [math]::Round($serialMs, 2)
    OpenMPMeanMs     = [math]::Round($openmpMs, 2)
    Speedup          = [math]::Round($serialMs / $openmpMs, 2)
    DetectionsMatch  = (ConvertTo-Json -InputObject $serial.detections -Compress) -ceq
                       (ConvertTo-Json -InputObject $openmp.detections -Compress)
}

if ($Cuda) {
    $cudaJson = & $cli @common --backend cuda
    if ($LASTEXITCODE -ne 0) { throw "CUDA benchmark failed (exit $LASTEXITCODE)." }
    $gpu = $cudaJson | ConvertFrom-Json
    $cudaMs = $gpu.summary.total_ms.mean
    if ($cudaMs -le 0) { throw 'Expected a positive CUDA benchmark time.' }

    $sortFields = 'x', 'y', 'w', 'h', 'class_id'
    $expected = @($serial.detections | Sort-Object -Property $sortFields)
    $actual = @($gpu.detections | Sort-Object -Property $sortFields)
    $mismatches = [math]::Abs($expected.Count - $actual.Count)
    $maxScoreDelta = 0.0
    for ($i = 0; $i -lt [math]::Min($expected.Count, $actual.Count); $i++) {
        $cpuBox = $expected[$i]
        $gpuBox = $actual[$i]
        if ($cpuBox.x -ne $gpuBox.x -or $cpuBox.y -ne $gpuBox.y -or
            $cpuBox.w -ne $gpuBox.w -or $cpuBox.h -ne $gpuBox.h -or
            $cpuBox.class_id -ne $gpuBox.class_id) {
            $mismatches++
            continue
        }
        $maxScoreDelta = [math]::Max($maxScoreDelta, [math]::Abs($cpuBox.score - $gpuBox.score))
    }

    [pscustomobject]@{
        CudaMeanMs          = [math]::Round($cudaMs, 2)
        CudaSetupMs         = [math]::Round($gpu.cuda_setup_ms, 2)
        SpeedupVsSerial     = [math]::Round($serialMs / $cudaMs, 2)
        SpeedupVsOpenMP     = [math]::Round($openmpMs / $cudaMs, 2)
        WindowCountsMatch   = $serial.window_count -eq $gpu.window_count -and
                              $serial.window_count -eq $openmp.window_count
        SerialDetections    = $expected.Count
        CudaDetections      = $actual.Count
        MaxMatchedScoreDiff = $maxScoreDelta
        CudaDetectionsMatch = $mismatches -eq 0 -and $maxScoreDelta -le 1e-4
    }
}
