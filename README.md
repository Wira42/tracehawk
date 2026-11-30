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

For CUDA parity, point the script at the CUDA build and add `--backend cuda`. Use `--cuda-variant NAME` to check a specific variant.
