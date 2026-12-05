#!/usr/bin/env python3
"""
trace_models.py — run layer_tracer over several Ollama models and GPU-offload settings.

Ollama keeps every model as a plain GGUF "blob" on disk. This script reads Ollama's
manifests to find the blob for each model name (e.g. "qwen2.5:7b"), then runs the
tracer on it once per --ngl setting.

Examples
  python3 trace_models.py                                  # default model set, ngl = all / half / CPU
  python3 trace_models.py --models llama3.2:3b qwen2.5:3b --ngl -1 0.5
  python3 trace_models.py --pull                           # `ollama pull` anything missing
  python3 trace_models.py --modes layer node               # also do the per-node (heavy) trace
  python3 trace_models.py --gguf mymodel=/path/to/file.gguf  # trace a GGUF that isn't in Ollama

--ngl values:  -1 = every layer on GPU,  0 = CPU only,  integer = that many layers,
               fraction like 0.5 = that share of the model's layers.
"""
import argparse, json, os, re, shutil, subprocess, sys
from pathlib import Path

# Llama 3 has no 7B, so the 7–8B Llama slot is Llama 3.1 8B. Use llama2:7b for a literal 7B.
DEFAULT_MODELS = ["llama3.2:3b", "llama3.1:8b", "qwen2.5:3b", "qwen2.5:7b"]
MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"


def ollama_models_dirs():
    dirs = []
    if os.environ.get("OLLAMA_MODELS"):
        dirs.append(Path(os.environ["OLLAMA_MODELS"]))
    dirs += [Path.home() / ".ollama" / "models",
             Path("/usr/share/ollama/.ollama/models"),       # Linux systemd install
             Path("/var/lib/ollama/.ollama/models")]
    return [d for d in dirs if (d / "manifests").is_dir()]


def manifest_path(base: Path, name: str) -> Path:
    model, _, tag = name.partition(":")
    tag = tag or "latest"
    parts = model.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", parts[0]]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai"] + parts
    return base.joinpath("manifests", *parts, tag)


def resolve_blob(name: str):
    for base in ollama_models_dirs():
        mp = manifest_path(base, name)
        if not mp.is_file():
            continue
        manifest = json.loads(mp.read_text())
        for layer in manifest.get("layers", []):
            if layer.get("mediaType") == MODEL_MEDIA_TYPE:
                blob = base / "blobs" / layer["digest"].replace(":", "-")
                if blob.is_file():
                    return blob
    return None


def is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def warn_if_ollama_holds_gpu():
    if not shutil.which("ollama"):
        return
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    loaded = [l.split()[0] for l in out.strip().splitlines()[1:] if l.strip()]
    if loaded:
        print(f"[warn] Ollama currently has {loaded} loaded; it holds VRAM and competes for the GPU.\n"
              f"       Free it first:  " + "  ".join(f"ollama stop {m}" for m in loaded), file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help=f"Ollama model names (default: {' '.join(DEFAULT_MODELS)})")
    ap.add_argument("--gguf", nargs="*", default=[], metavar="LABEL=PATH", help="extra GGUF files to trace directly")
    ap.add_argument("--ngl", nargs="+", default=["-1", "0.5", "0"], help="offload settings to sweep")
    ap.add_argument("--modes", nargs="+", default=["layer"], choices=["layer", "node"])
    ap.add_argument("-n", "--n-gen", type=int, default=16, help="tokens to generate per run")
    ap.add_argument("-p", "--prompt", default=None, help="prompt (same for every model, for a fair comparison)")
    ap.add_argument("--tracer", default=str(Path(__file__).parent / "build" / "layer_tracer"))
    ap.add_argument("--out", default="traces")
    ap.add_argument("--pull", action="store_true", help="run `ollama pull` for models not found locally")
    args = ap.parse_args()

    tracer = Path(args.tracer)
    if not tracer.is_file():
        sys.exit(f"tracer not found at {tracer}. Build it first (see README).")

    models = DEFAULT_MODELS if args.models is None else args.models
    targets = []                                    # (label, path)
    for name in models:
        blob = resolve_blob(name)
        if blob is None and args.pull and shutil.which("ollama"):
            print(f"[pull] {name}")
            subprocess.run(["ollama", "pull", name], check=False)
            blob = resolve_blob(name)
        if blob is None:
            print(f"[skip] {name}: not found in Ollama's store (try --pull, or `ollama pull {name}`)", file=sys.stderr)
            continue
        targets.append((name, blob))
    for item in args.gguf:
        label, _, path = item.partition("=")
        targets.append((label, Path(path)))

    if not targets:
        sys.exit("nothing to trace")
    warn_if_ollama_holds_gpu()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    done = []
    for label, path in targets:
        if not is_gguf(path):
            print(f"[skip] {label}: {path} is not a GGUF file", file=sys.stderr)
            continue
        print(f"[model] {label}  ->  {path}")
        for ngl in args.ngl:
            for mode in args.modes:
                csv = out / f"{safe(label)}__ngl{safe(ngl)}__{mode}.csv"
                cmd = [str(tracer), "-m", str(path), "-o", str(csv), "--ngl", ngl,
                       "--mode", mode, "-n", str(args.n_gen), "--label", label]
                if args.prompt:
                    cmd += ["-p", args.prompt]
                r = subprocess.run(cmd)
                if r.returncode == 0:
                    done.append(csv.with_suffix(".json"))
                else:
                    print(f"[fail] {label} ngl={ngl} mode={mode} (exit {r.returncode})", file=sys.stderr)

    # quick summary
    print(f"\n{'model':<16} {'ngl':>5} {'mode':<6} {'layers':>6} {'prefill ms':>11} {'decode ms/tok':>14}")
    for j in done:
        s = json.loads(j.read_text())
        print(f"{s['label']:<16} {s['ngl_requested']:>5} {s['mode']:<6} {s['n_layer']:>6} "
              f"{s['prefill_ms']:>11.1f} {s['decode_ms_per_token']:>14.2f}")
    print(f"\ntraces in {out}/ — next: python3 analyze_traces.py {out}")


if __name__ == "__main__":
    main()
