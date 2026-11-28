"""Compare the CLI with the trained notebook's exported fixture."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--backend", choices=("serial", "cuda"), default="serial")
    parser.add_argument("--cuda-variant", choices=("baseline", "shared-weights", "tiled", "streams", "cooperative"))
    args = parser.parse_args()
    if args.cuda_variant and args.backend != "cuda":
        parser.error("--cuda-variant requires --backend cuda")
    options = ["--backend", "cuda"] if args.backend == "cuda" else []
    if args.cuda_variant:
        options += ["--cuda-variant", args.cuda_variant]

    with np.load(args.artifacts / "parity_fixture.npz") as fixture:
        patches, expected = fixture["patches"], fixture["logits"]
    with tempfile.TemporaryDirectory() as directory:
        raw = Path(directory) / "patch.bin"
        actual = []
        for patch in patches:
            raw.write_bytes(patch.tobytes())
            result = subprocess.check_output([
                str(args.cli.resolve()), "logits", "--weights",
                str(args.artifacts / "weights.bin"), "--patch", str(raw),
            ] + options)
            actual.append(json.loads(result))
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(np.argmax(actual, axis=1), np.argmax(expected, axis=1))
    print(f"Parity passed for {len(expected)} patches")


if __name__ == "__main__":
    main()

