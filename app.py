"""Local Gradio interface for the native PCB detector."""
import ctypes as ct
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont


BACKENDS = ("serial", "openmp", "cuda")
STRIDES = (2, 4, 8)
THREAD_COUNTS = (1, 2, 4, 8, 16)
# The native library already discards windows below 0.50, so the slider can only raise the cutoff.
MIN_CONFIDENCE = 0.50


class Box(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("x", "y", "w", "h", "class_id")] + [
        ("score", ct.c_float)
    ]


class Timings(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("scan_ms", "total_ms", "cuda_setup_ms")]


def library_path(root, directory):
    """Windows (Visual Studio) puts the DLL in Release/; Linux makefiles put the .so next to the build."""
    if sys.platform == "win32":
        return root / directory / "Release/libpcb.dll"
    return root / directory / "libpcb.so"


def load_library(path):
    library = ct.CDLL(str(path))
    library.pcb_backends.argtypes = []
    library.pcb_backends.restype = ct.c_uint
    library.detect_defects.argtypes = [
        ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t,
        ct.c_int, ct.c_int, ct.c_wchar_p, ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(Box), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(Timings),
        ct.POINTER(ct.c_char), ct.c_size_t,
    ]
    library.detect_defects.restype = ct.c_int
    return library


def read_pair(test, reference):
    if not test or not reference:
        raise ValueError("Upload both the test PCB and its aligned reference.")

    with Image.open(test) as source, Image.open(reference) as template:
        if source.format not in {"JPEG", "PNG", "BMP"} or template.format not in {"JPEG", "PNG", "BMP"}:
            raise ValueError("Upload JPEG, PNG, or BMP images.")
        if source.size != template.size:
            raise ValueError("The test and reference images must have the same dimensions.")
        if min(source.size) < 32:
            raise ValueError("Images must be at least 32 × 32 pixels.")
        overlay = source.convert("RGB")
        test_pixels = source.convert("L").tobytes()
        ref_pixels = template.convert("L").tobytes()

    return overlay, test_pixels, ref_pixels


def infer(library, weights, test_pixels, ref_pixels, width, height, backend, stride, threads):
    if stride not in STRIDES or threads not in THREAD_COUNTS:
        raise ValueError("Select a supported stride and OpenMP thread count.")
    capacity = ((width - 32) // stride + 1) * ((height - 32) // stride + 1)
    boxes = (Box * capacity)()
    count = ct.c_size_t()
    timing = Timings()
    error = ct.create_string_buffer(512)
    result = library.detect_defects(
        test_pixels, len(test_pixels), ref_pixels, len(ref_pixels), width, height,
        str(weights), BACKENDS.index(backend), stride, threads, boxes, capacity,
        ct.byref(count), ct.byref(timing), error, len(error),
    )
    if result:
        raise ValueError(error.value.decode("utf-8", errors="replace") or f"Detector error {result}.")
    return boxes[:count.value], timing


def label_font(size=14):
    """Pillow >= 10.1 can scale its built-in font; older versions fall back to the tiny default."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_number(draw, font, number, x, y, color):
    """Draw a filled number tag at the top-left corner of a box, kept inside the image."""
    text = str(number)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tag_w, tag_h = right - left + 6, bottom - top + 6
    tag_y = y - tag_h if y - tag_h >= 0 else y
    draw.rectangle((x, tag_y, x + tag_w - 1, tag_y + tag_h - 1), fill=color)
    draw.text((x + 3 - left, tag_y + 3 - top), text, fill="white", font=font)


def detect(library, weights, pair, backend, stride, threads, confidence=MIN_CONFIDENCE):
    source, test_pixels, ref_pixels = pair
    overlay = source.copy()
    boxes, timing = infer(library, weights, test_pixels, ref_pixels, *source.size,
                          backend, stride, threads)
    draw = ImageDraw.Draw(overlay)
    font = label_font()
    rows = []
    for box in (b for b in boxes if b.score >= confidence):
        x, y, w, h = box.x, box.y, box.w, box.h
        label, color = {1: ("Open", "#008cff"), 2: ("Short", "#ff8c00")}[box.class_id]
        number = len(rows) + 1
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=2)
        draw_number(draw, font, number, x, y, color)
        rows.append([number, label, box.score, x, y, w, h])

    return overlay, rows, timing


def main():
    root = Path(__file__).resolve().parent
    weights = root / "weights.bin"
    if not weights.is_file():
        weights = root / "artifacts/weights.bin"
    if not weights.is_file():
        raise SystemExit("Export weights.bin from train_cnn.ipynb and place it in the repo root or artifacts/.")

    errors = []
    for directory in ("build-cuda", "build"):
        try:
            library = load_library(library_path(root, directory))
            break
        except (OSError, AttributeError) as error:
            errors.append(str(error))
    else:
        raise SystemExit("Build libpcb (libpcb.dll / libpcb.so) first. See README.md.\n" + "\n".join(errors))
    if errors and library_path(root, "build-cuda").is_file():
        print(f"Could not load the CUDA DLL. Using the CPU DLL. {errors[0]}")
    capabilities = library.pcb_backends()
    backends = [name for i, name in enumerate(BACKENDS) if capabilities & (1 << i)]
    cuda_warning = ""
    if "cuda" in backends:
        patch = bytes(32 * 32)
        try:
            infer(library, weights, patch, patch, 32, 32, "cuda", 4, 4)
        except (ValueError, OSError) as error:
            backends.remove("cuda")
            cuda_warning = f"CUDA warmup failed. {error}"
    elif library_path(root, "build-cuda").is_file() and errors:
        cuda_warning = f"CUDA DLL could not load. {errors[0]}"

    examples = []
    folder = root / "DeepPCB/PCBData/group20085/20085"
    for sample in ("20085291", "20085292"):
        paths = [folder / f"{sample}_{suffix}.jpg" for suffix in ("test", "temp")]
        if all(path.is_file() for path in paths):
            examples.append([str(path) for path in paths])

    def run(test, reference, backend, stride, threads, confidence):
        if backend not in backends:
            return None, [], "Select an available backend."
        try:
            overlay, rows, timing = detect(library, weights, read_pair(test, reference),
                                           backend, stride, threads, confidence)
            count = f"Defects detected: {len(rows)}." if rows else "No defects detected."
            status = f"{count} {backend} · Confidence ≥ {confidence:.2f} · Scan {timing.scan_ms:.2f} ms"
            if backend == "cuda":
                status += f" · CUDA setup {timing.cuda_setup_ms:.2f} ms"
            return overlay, rows, status
        except (OSError, Image.DecompressionBombError) as error:
            return None, [], f"Could not read an image. {error}"
        except MemoryError:
            return None, [], "There is insufficient memory to process this image pair."
        except ValueError as error:
            return None, [], str(error)

    def compare(test, reference, stride, threads, confidence):
        overlays = [None] * len(backends)
        try:
            pair = read_pair(test, reference)
        except (OSError, Image.DecompressionBombError, ValueError, MemoryError) as error:
            return [*overlays, [], str(error) or "Could not read the image pair."]

        summary = []
        serial_ms = None
        for i, backend in enumerate(backends):
            try:
                overlays[i], rows, timing = detect(library, weights, pair, backend, stride, threads, confidence)
            except (ValueError, OSError, MemoryError) as error:
                summary.append([backend, None, None, None, None, None, str(error) or "Detection failed."])
                continue
            if backend == "serial":
                serial_ms = timing.total_ms
            speedup = serial_ms / timing.total_ms if serial_ms and timing.total_ms > 0 else None
            summary.append([
                backend, len(rows), round(timing.scan_ms, 3), round(timing.total_ms, 3),
                round(speedup, 2) if speedup is not None else None,
                round(timing.cuda_setup_ms, 3) if backend == "cuda" else None, "",
            ])
        return [*overlays, summary, ""]

    with gr.Blocks(title="PCB inspection") as app:
        gr.Markdown("# PCB inspection\nUpload aligned images with the same dimensions.")
        with gr.Row():
            test = gr.File(label="Test PCB", file_types=[".jpg", ".jpeg", ".png", ".bmp"])
            reference = gr.File(label="Reference PCB", file_types=[".jpg", ".jpeg", ".png", ".bmp"])
        if examples:
            gr.Examples(examples, [test, reference], cache_examples=False, run_on_click=False)
        if cuda_warning:
            gr.Textbox(value=cuda_warning, label="CUDA status", interactive=False)
        with gr.Row():
            backend = gr.Dropdown(backends, value="serial", label="Backend")
            stride = gr.Dropdown(list(STRIDES), value=4, label="Stride")
            threads = gr.Dropdown(list(THREAD_COUNTS), value=4, label="OpenMP threads")
        confidence = gr.Slider(MIN_CONFIDENCE, 0.99, value=MIN_CONFIDENCE, step=0.01,
                               label="Confidence threshold",
                               info="Only show detections with confidence at or above this value.")
        with gr.Row():
            button = gr.Button("Detect", variant="primary")
            compare_button = gr.Button("Compare backends")
        status = gr.Textbox(label="Result", interactive=False)
        with gr.Row():
            overlay = gr.Image(label="Detected defects", format="png", interactive=False)
            table = gr.Dataframe(headers=["No.", "Class", "Confidence", "X", "Y", "Width", "Height"],
                                 datatype=["number", "str", "number", "number", "number", "number", "number"],
                                 interactive=False)
        with gr.Row():
            comparison_images = [
                gr.Image(label=name, format="png", interactive=False) for name in backends
            ]
        comparison_table = gr.Dataframe(
            headers=["Backend", "Defects", "Scan (ms)", "Total (ms)", "Speedup vs serial",
                     "CUDA setup (ms)", "Error"],
            datatype=["str", "number", "number", "number", "number", "number", "str"],
            interactive=False,
        )
        comparison_status = gr.Textbox(label="Comparison error", interactive=False)
        button.click(run, [test, reference, backend, stride, threads, confidence], [overlay, table, status],
                     concurrency_id="detector", concurrency_limit=1)
        compare_button.click(compare, [test, reference, stride, threads, confidence],
                             [*comparison_images, comparison_table, comparison_status],
                             concurrency_id="detector", concurrency_limit=1)
    app.queue(api_open=False).launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()