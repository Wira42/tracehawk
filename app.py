"""Local Gradio interface for the native PCB detector."""
import ctypes as ct
import json
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from bench.accuracy import KNOWN, evaluate, percent, read_annotations


BACKENDS = ("serial", "openmp", "cuda")
STRIDES = (2, 4, 8)
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)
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


def detect(library, weights, pair, backend, stride, threads, truth=None, threshold=0.5):
    """truth: DeepPCB annotation boxes for this pair, or None. Returns overlay, rows, timing, counts.

    libpcb keeps windows with confidence >= 0.5 and applies NMS. Raising the threshold here, after NMS,
    gives the same boxes as raising it before NMS: greedy NMS only lets a box be suppressed by a box
    with a higher score, and those pass the higher threshold too.
    """
    source, test_pixels, ref_pixels = pair
    overlay = source.copy()
    boxes, timing = infer(library, weights, test_pixels, ref_pixels, *source.size,
                          backend, stride, threads)
    boxes = [box for box in boxes if box.score >= threshold]
    draw = ImageDraw.Draw(overlay)
    counts, outcome = None, [""] * len(boxes)
    if truth is not None:
        counts, verdicts, _ = evaluate([(b.x, b.y, b.w, b.h, b.class_id, b.score) for b in boxes], truth)
        outcome = [{"tp": "✓ Correct", "fp": "✗ False alarm", "ignored": "– Other defect type"}[v] for v in verdicts]
        for x1, y1, x2, y2, label in truth:
            color = "#00b050" if label in KNOWN else "#9e9e9e"
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=3)
    rows = []
    for box, verdict in zip(boxes, outcome):
        x, y, w, h = box.x, box.y, box.w, box.h
        label, color = {1: ("Open", "#008cff"), 2: ("Short", "#ff8c00")}[box.class_id]
        number = len(rows) + 1
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=2)
        rows.append([label, round(box.score, 4), x, y, w, h, verdict])

    return overlay, rows, timing, counts


def accuracy_rows(counts):
    """Precision / recall / F1 table for one image."""
    rows = []
    for name, class_id in (("Open + short", None), *((v.capitalize(), k) for k, v in KNOWN.items())):
        precision, recall, f1 = counts.rates(class_id)
        tp, fp, fn = (counts.tp, counts.fp, counts.fn) if class_id is None else counts.per_class[class_id]
        rows.append([name, tp, fp, fn, percent(precision), percent(recall), percent(f1)])
    return rows


GOOD, MID, LOW = "#16a34a", "#d97706", "#dc2626"


def _tone(value):
    if value is None:
        return "var(--body-text-color-subdued)"
    return GOOD if value >= 0.8 else MID if value >= 0.5 else LOW


def metric_cards(title, subtitle, precision, recall, f1, counts_line=""):
    """Large accuracy panel: F1 as the headline number, precision and recall beside it."""
    def card(label, value, hint, big=False):
        size = "44px" if big else "30px"
        border = f"2px solid {_tone(value)}" if big else "1px solid var(--border-color-primary)"
        return (f'<div style="flex:1;min-width:150px;padding:14px 16px;border-radius:12px;border:{border};'
                f'background:var(--block-background-fill)">'
                f'<div style="font-size:14px;color:var(--body-text-color-subdued)">{label}</div>'
                f'<div style="font-size:{size};font-weight:700;line-height:1.2;color:{_tone(value)}">'
                f'{percent(value)}</div>'
                f'<div style="font-size:13px;color:var(--body-text-color-subdued)">{hint}</div></div>')
    counts = (f'<div style="margin-top:10px;font-size:15px;color:var(--body-text-color)">{counts_line}</div>'
              if counts_line else "")
    return (f'<div style="padding:16px;border-radius:14px;border:1px solid var(--border-color-primary);'
            f'background:var(--background-fill-secondary)">'
            f'<div style="font-size:20px;font-weight:700;color:var(--body-text-color)">{title}</div>'
            f'<div style="font-size:14px;margin-bottom:12px;color:var(--body-text-color-subdued)">{subtitle}</div>'
            f'<div style="display:flex;gap:12px;flex-wrap:wrap">'
            + card("Accuracy (F1)", f1, "balance of precision and recall", big=True)
            + card("Precision", precision, "detections that are real defects")
            + card("Recall", recall, "real defects that were found")
            + f"</div>{counts}</div>")


def empty_card(message):
    return (f'<div style="padding:16px;border-radius:14px;border:1px dashed var(--border-color-primary);'
            f'font-size:15px;color:var(--body-text-color-subdued)">{message}</div>')


def pair_card(counts, truth):
    if counts is None:
        return empty_card("Accuracy for this image: no annotation found. Use a DeepPCB example or upload its .txt file.")
    precision, recall, f1 = counts.rates()
    other = sum(box[4] not in KNOWN for box in truth)
    line = (f"<b>{counts.tp + counts.fn}</b> real open/short defects · "
            f'<b style="color:{GOOD}">{counts.tp} found</b> · '
            f'<b style="color:{LOW}">{counts.fn} missed</b> · '
            f'<b style="color:{MID}">{counts.fp} false alarm{"" if counts.fp == 1 else "s"}</b>'
            + (f" · {other} defects of other types not scored" if other else ""))
    return metric_cards("Accuracy for this image", "Detections compared with the DeepPCB annotation",
                        precision, recall, f1, line)


def dataset_summary(root):
    """Accuracy panel from results/accuracy_summary.json written by bench/eval_accuracy.py, if present."""
    path = root / "results/accuracy_summary.json"
    if not path.is_file():
        return ""
    data = json.loads(path.read_text())
    total = data["all"]
    line = (f"<b>{data['tp'] + data['fn']}</b> real open/short defects · "
            f'<b style="color:{GOOD}">{data["tp"]} found</b> · '
            f'<b style="color:{LOW}">{data["fn"]} missed</b> · '
            f'<b style="color:{MID}">{data["fp"]} false alarm{"" if data["fp"] == 1 else "s"}</b>')
    return metric_cards(f"Model accuracy: DeepPCB test set ({data['pairs']} image pairs)",
                        f"Stride {data['stride']}, confidence threshold {data['threshold']}",
                        total["precision"], total["recall"], total["f1"], line)


LEGEND = (
    '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:14px;color:var(--body-text-color)">'
    + "".join(f'<span><span style="display:inline-block;width:14px;height:14px;border:3px solid {c};'
              f'vertical-align:-3px;margin-right:6px"></span>{t}</span>'
              for c, t in (("#00b050", "Real defect (annotation)"), ("#9e9e9e", "Other defect type, not scored"),
                           ("#008cff", "Detected: open"), ("#ff8c00", "Detected: short")))
    + "</div>"
)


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

    default_threshold = 0.5
    threshold_file = weights.with_name("threshold.json")
    if threshold_file.is_file():
        default_threshold = json.loads(threshold_file.read_text()).get("threshold", 0.5)
    if default_threshold not in THRESHOLDS:
        default_threshold = 0.5

    annotation_index = {path.stem: path for path in (root / "DeepPCB/PCBData").glob("*/*_not/*.txt")}

    def ground_truth(test, annotation):
        """Annotation boxes for the pair: the uploaded .txt, else the DeepPCB file with the same ID."""
        path = annotation
        if not path and test:
            path = annotation_index.get(Path(test).stem.removesuffix("_test"))
        if not path:
            return None, "No annotation found: accuracy needs a DeepPCB pair or an uploaded .txt."
        try:
            return read_annotations(path), ""
        except (OSError, ValueError) as error:
            return None, f"Could not read the annotation. {error}"

    examples = []
    folder = root / "DeepPCB/PCBData/group20085/20085"
    for sample in ("20085291", "20085292"):
        paths = [folder / f"{sample}_{suffix}.jpg" for suffix in ("test", "temp")]
        if all(path.is_file() for path in paths):
            examples.append([str(path) for path in paths])

    def run(test, reference, annotation, backend, stride, threads, threshold):
        if backend not in backends:
            return None, [], "Select an available backend.", [], empty_card("No result.")
        truth, note = ground_truth(test, annotation)
        try:
            overlay, rows, timing, counts = detect(library, weights, read_pair(test, reference),
                                                   backend, stride, threads, truth, threshold)
            count = f"Defects detected: {len(rows)}." if rows else "No defects detected."
            status = f"{count} {backend} · Confidence ≥ {confidence:.2f} · Scan {timing.scan_ms:.2f} ms"
            if backend == "cuda":
                status += f" · CUDA setup {timing.cuda_setup_ms:.2f} ms"
            if counts is not None:
                precision, recall, f1 = counts.rates()
                other = sum(box[4] not in KNOWN for box in truth)
                status += (f"\nAccuracy vs annotation: precision {percent(precision)} · "
                           f"recall {percent(recall)} · F1 {percent(f1)} "
                           f"({counts.tp + counts.fn} open/short defects in the annotation"
                           + (f", {other} of other types not scored" if other else "") + ")")
            else:
                status += f"\n{note}"
            return (overlay, rows, status, accuracy_rows(counts) if counts is not None else [],
                    pair_card(counts, truth))
        except (OSError, Image.DecompressionBombError) as error:
            return None, [], f"Could not read an image. {error}", [], empty_card("No result.")
        except MemoryError:
            return None, [], "There is insufficient memory to process this image pair.", [], empty_card("No result.")
        except ValueError as error:
            return None, [], str(error), [], empty_card("No result.")

    def compare(test, reference, annotation, stride, threads, threshold):
        overlays = [None] * len(backends)
        truth, _ = ground_truth(test, annotation)
        try:
            pair = read_pair(test, reference)
        except (OSError, Image.DecompressionBombError, ValueError, MemoryError) as error:
            return [*overlays, [], str(error) or "Could not read the image pair."]

        summary = []
        serial_ms = None
        for i, backend in enumerate(backends):
            try:
                overlays[i], rows, timing, counts = detect(library, weights, pair, backend, stride, threads, truth, threshold)
            except (ValueError, OSError, MemoryError) as error:
                summary.append([backend, None, None, None, None, None, None, str(error) or "Detection failed."])
                continue
            if backend == "serial":
                serial_ms = timing.total_ms
            speedup = serial_ms / timing.total_ms if serial_ms and timing.total_ms > 0 else None
            summary.append([
                backend, len(rows), round(timing.scan_ms, 3), round(timing.total_ms, 3),
                round(speedup, 2) if speedup is not None else None,
                round(timing.cuda_setup_ms, 3) if backend == "cuda" else None,
                percent(counts.rates()[2]) if counts is not None else "–", "",
            ])
        return [*overlays, summary, ""]

    with gr.Blocks(title="PCB inspection") as app:
        gr.Markdown("# PCB inspection\nUpload aligned images with the same dimensions. "
                    "For DeepPCB pairs the annotation is found automatically; green boxes are the "
                    "annotated open/short defects, gray boxes other defect types.")
        summary_html = dataset_summary(root)
        if summary_html:
            gr.HTML(summary_html)
        with gr.Row():
            test = gr.File(label="Test PCB", file_types=[".jpg", ".jpeg", ".png", ".bmp"])
            reference = gr.File(label="Reference PCB", file_types=[".jpg", ".jpeg", ".png", ".bmp"])
            annotation = gr.File(label="Annotation (optional, DeepPCB .txt)", file_types=[".txt"])
        if examples:
            gr.Examples(examples, [test, reference], cache_examples=False, run_on_click=False)
        if cuda_warning:
            gr.Textbox(value=cuda_warning, label="CUDA status", interactive=False)
        with gr.Row():
            backend = gr.Dropdown(backends, value="serial", label="Backend")
            stride = gr.Dropdown(list(STRIDES), value=4, label="Stride")
            threads = gr.Dropdown(list(THREAD_COUNTS), value=4, label="OpenMP threads")
            threshold = gr.Dropdown(list(THRESHOLDS), value=default_threshold, label="Confidence threshold")
        with gr.Row():
            button = gr.Button("Detect", variant="primary")
            compare_button = gr.Button("Compare backends")
        pair_accuracy = gr.HTML(empty_card("Accuracy for this image appears here after you click Detect."))
        status = gr.Textbox(label="Result", interactive=False)
        gr.HTML(LEGEND)
        with gr.Row():
            overlay = gr.Image(label="Detected defects", format="png", interactive=False)
            table = gr.Dataframe(headers=["Class", "Confidence", "X", "Y", "Width", "Height", "Check"],
                                 datatype=["str", "number", "number", "number", "number", "number", "str"],
                                 interactive=False)
        accuracy_table = gr.Dataframe(
            headers=["Defects", "Correct (TP)", "False alarm (FP)", "Missed (FN)", "Precision", "Recall", "F1"],
            datatype=["str", "number", "number", "number", "str", "str", "str"],
            label="Accuracy per defect class (this image)", interactive=False,
        )
        with gr.Row():
            comparison_images = [
                gr.Image(label=name, format="png", interactive=False) for name in backends
            ]
        comparison_table = gr.Dataframe(
            headers=["Backend", "Defects", "Scan (ms)", "Total (ms)", "Speedup vs serial",
                     "CUDA setup (ms)", "Accuracy (F1)", "Error"],
            datatype=["str", "number", "number", "number", "number", "number", "str", "str"],
            interactive=False,
        )
        comparison_status = gr.Textbox(label="Comparison error", interactive=False)
        button.click(run, [test, reference, annotation, backend, stride, threads, threshold],
                     [overlay, table, status, accuracy_table, pair_accuracy],
                     concurrency_id="detector", concurrency_limit=1)
        compare_button.click(compare, [test, reference, annotation, stride, threads, threshold],
                             [*comparison_images, comparison_table, comparison_status],
                             concurrency_id="detector", concurrency_limit=1)
    app.queue(api_open=False).launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()