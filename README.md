# TraceHawk

Inspect aligned PCB test and reference images for broken traces (*opens*) and unintended bridges (*shorts*). Run the same CNN on a serial CPU, OpenMP, or CUDA.

## Build

**Windows** · Use Developer PowerShell for Visual Studio 2022 with the Desktop development with C++ workload, Windows SDK, and CMake.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

**Ubuntu/Linux** · Install `build-essential`, `cmake`, and `python3-venv`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

**CUDA** · Install the NVIDIA CUDA Toolkit and its Visual Studio integration on Windows. Use `build-cuda` instead of `build` in the commands above and add `-DPCB_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real` to the configure command. Replace `86` with your GPU's compute capability without the dot. Check it with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

## Run the Gradio demo

Use 64-bit Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gradio.txt
.\.venv\Scripts\python.exe app.py
```

On Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-gradio.txt
.venv/bin/python app.py
```

Open the local URL, upload an aligned image pair, and click **Detect** or **Compare backends**. To enable the bundled example selector and run the benchmarks below, clone [DeepPCB](https://github.com/tangsanli5201/DeepPCB) into `DeepPCB/` at the repo root.

Model weights and the parity fixture are included at the repo root. To retrain, run [train_cnn.ipynb](train_cnn.ipynb). It exports to `artifacts/`. Move the new weights to the repo root if you want the demo and benchmark scripts to pick them up.

## Benchmark and verify

On Windows, run from the repo root. Omit `-Cuda` to compare only serial and OpenMP.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\bench\compare-backends.ps1 -Cuda
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\bench\compare-cuda-variants.ps1
```

The CUDA sweep writes `cuda-variants.csv` and checks detections against serial. Use `-SampleOnly -Runs 1` for a quick run. For CLI options, run `pcb_cli --help`. The executable is at `build/Release/pcb_cli.exe` on Windows or `build/pcb_cli` on Linux.

Run the parity check with Python and NumPy. On Linux, use `build/pcb_cli` in place of the Windows executable.

```powershell
python bench/check_parity.py build/Release/pcb_cli.exe --artifacts .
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
