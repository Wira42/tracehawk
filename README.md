# PCB defect inspection

Run the training notebook to produce artifacts/weights.bin and artifacts/parity_fixture.npz.

## Build on Ubuntu/Linux

```bash
sudo apt install -y build-essential cmake python3-venv wget
mkdir -p third_party && wget -O third_party/stb_image.h https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 bench/check_parity.py build/pcb_cli --artifacts .
```

On Linux there is no `Release/` folder and no `.exe`: the binaries are `build/pcb_cli` and `build/libpcb.so`. Images are decoded with stb_image (JPEG/PNG/BMP), using the same grayscale formula as Pillow; JPEG decoders can differ by a level or two, so scores may differ by about 1e-4. For CUDA use `-DPCB_ENABLE_CUDA=ON` with `build-cuda`. The PowerShell scripts in `bench/` are Windows-only.

## Build the serial CLI

Use Visual Studio 2022 with the Desktop development with C++ workload, Windows SDK, and CMake. From Developer PowerShell at the project root:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Run and verify

```powershell
$pair = "DeepPCB/PCBData/group20085/20085/20085291"
./build/Release/pcb_cli.exe detect --weights artifacts/weights.bin --test "${pair}_test.jpg" --ref "${pair}_temp.jpg" --warmup 1 --runs 5
python bench/check_parity.py build/Release/pcb_cli.exe
```

The CLI writes JSON to stdout. Use --help for options. Images must be aligned and have equal dimensions. Detections are fixed 32×32 windows with zero-based coordinates, class ID 1 for open or 2 for short, and softmax confidence. The default thresholds are starting values for validation.

Scan time includes patch extraction, inference, and confidence filtering. Total time covers scan and NMS. Weight loading and decoding are reported separately. Reported standard deviations are population values. Parity uses raw fixture pixels and requires Python with NumPy.


## Compare OpenMP with serial

The build uses the MSVC OpenMP runtime. Run this from the project root on the same image pair and weights:

```powershell
$cli = "./build/Release/pcb_cli.exe"
$pair = "DeepPCB/PCBData/group20085/20085/20085291"
$common = @("detect", "--weights", "artifacts/weights.bin", "--test", "${pair}_test.jpg",
            "--ref", "${pair}_temp.jpg", "--warmup", "1", "--runs", "5")
$serial = & $cli @common | ConvertFrom-Json
foreach ($schedule in "static", "dynamic") {
    foreach ($threads in 1, 2, 4, 8, 16) {
        $parallel = & $cli @common --backend openmp --threads $threads --schedule $schedule | ConvertFrom-Json
        [pscustomobject]@{
            Schedule = $schedule
            RequestedThreads = $threads
            ActualTeams = $parallel.runs.team_size -join ","
            MeanMs = $parallel.summary.total_ms.mean
            Speedup = $serial.summary.total_ms.mean / $parallel.summary.total_ms.mean
        }
    }
}
```

OpenMP defaults to four threads and static scheduling. Parallel dispatch and ordered candidate collection are included in scan time. NMS runs serially for both backends.

## Build and compare CUDA

Use Developer PowerShell for VS 2022 with the NVIDIA CUDA Toolkit and its Visual Studio integration installed. The `native` architecture setting below requires CMake 3.24 or newer and a visible NVIDIA GPU.

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 -DPCB_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-cuda --config Release
ctest --test-dir build-cuda -C Release --output-on-failure
python bench/check_parity.py build-cuda/Release/pcb_cli.exe --artifacts . --backend cuda
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\bench\compare-backends.ps1 -Cuda
```

Use `--artifacts artifacts` for the parity check if the notebook exports are in that folder. The benchmark looks for weights in the repo root first, then in `artifacts/`.

CUDA setup is reported separately in `cuda_setup_ms`. CUDA scan time includes kernel execution, result transfers, and CPU confidence filtering. The benchmark reports both CUDA speedups and checks box coordinates, classes, and score differences against serial.

### Measure the CUDA optimization stages

Rebuild the CUDA Release target, then run the sweep from PowerShell on a machine with an accessible NVIDIA GPU:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\bench\compare-cuda-variants.ps1
```

The sweep compares the sample DeepPCB pair and a temporary 3 × 3 mosaic at stride 4, with one warmup and five timed runs per variant. It writes `cuda-variants.csv` and checks every result against serial. Pass `-SampleOnly -Runs 1` for a quick run or `-SampleOnly -Stride 32` to exercise the untiled fallback.

The stages are `baseline` (one thread per window and global weights), `shared-weights`, `tiled` (shared image pixels), and `streams` (pinned result buffers and two streams). The existing `cooperative` kernel is reported separately and remains the default for the CLI and Gradio. Use `--cuda-variant NAME` with `--backend cuda` to select a stage in either CLI command.

Speedup uses host wall-clock scan time. Kernel and download columns sum CUDA event durations across batches, which can overlap in the streams variant. Download timing on pageable buffers can include host staging. Use a source-level GPU profile of the tiled kernel to decide whether convolution warrants a separate im2col + GEMM experiment.

Verify the trained fixture for every variant with Python and NumPy:

```powershell
foreach ($variant in 'baseline', 'shared-weights', 'tiled', 'streams', 'cooperative') {
    python bench/check_parity.py build-cuda/Release/pcb_cli.exe --artifacts . --backend cuda --cuda-variant $variant
    if ($LASTEXITCODE -ne 0) { throw "Parity failed for $variant." }
}
```

## Local Gradio app

Build the Release configuration and export the weights first. The build commands above produce `libpcb.dll` alongside the CLI. Gradio calls the DLL through Python `ctypes`. From the repo root in PowerShell with 64-bit Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gradio.txt
.\.venv\Scripts\python.exe app.py
```

Open the local URL printed by Gradio. Upload an aligned test and reference pair, select a backend, and click **Detect**. For the sample above, upload `20085291_test.jpg` and `20085291_temp.jpg`. Blue boxes mark opens and orange boxes mark shorts. Gradio tries `build-cuda/Release/libpcb.dll` first, then `build/Release/libpcb.dll`. CUDA appears when the loaded DLL was built with CUDA enabled.

If the DeepPCB samples are installed, select an example to fill both image inputs. Set the stride and OpenMP thread count, then click **Detect** for one backend or **Compare backends** for side-by-side overlays. Comparison speedup uses native scan plus NMS time relative to serial. CUDA setup is shown separately. The app warms up CUDA before launch when available and displays a message if warmup fails.

## Detection accuracy

`bench/accuracy.py` scores detections against the DeepPCB annotations (`<id>.txt` in the `_not` folder,
one `x1 y1 x2 y2 label` per line). Labels 1 (open) and 2 (short) are scored; labels 3–6 are defect types
the model does not know, and a detection on one of them is left out of precision. A 32 × 32 detection is
correct when the centre of an unmatched defect of the same class lies inside it (one-to-one, by confidence).
A second box on an already matched defect counts as a false positive.

- **Precision**: share of the detections that are real open/short defects.
- **Recall**: share of the annotated open/short defects that were found.
- **F1**: the harmonic mean of the two, reported as the single accuracy percentage.

Whole test split (500 pairs; detections are identical for every backend):

```bash
python3 bench/eval_accuracy.py --data DeepPCB/PCBData --threshold 0.99
```

It writes `results/accuracy.csv` (per image) and `results/accuracy_summary.json`. The Gradio app shows
that summary at the top, finds the annotation of a DeepPCB pair by its ID (or takes an uploaded `.txt`),
draws annotated open/short defects in green and other types in gray, marks every detection as
correct, false alarm, or other defect type, and adds an F1 column to **Compare backends**.

### Retrained model for full-image scanning

`train_cnn.ipynb` trains on centred defect patches and only three random normal patches per image,
so the full scan raises many false alarms. `train_cnn_hardneg.py` keeps the architecture, split, and
`weights.bin` format, adds jittered defect patches and 60 normal patches per image, mines hard
negatives twice, and picks the threshold on the validation split. It writes `weights.bin`,
`pcb_cnn.pt`, `parity_fixture.npz`, and `threshold.json` (read by the app as the default threshold).

```bash
python3 train_cnn_hardneg.py --data DeepPCB/PCBData --out artifacts_hardneg
python3 bench/check_parity.py build/pcb_cli --artifacts artifacts_hardneg
```

Test split, 500 pairs, stride 4, NMS IoU 0.3:

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| `train_cnn.ipynb` | 0.5 | 3.8% | 99.4% | 7.4% |
| `train_cnn_hardneg.py` | 0.99 (chosen on validation) | 46.2% | 92.2% | 61.6% |

Scan time does not depend on the weight values, so the speed benchmarks are unchanged.
