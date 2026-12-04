"""Convert an official object detector (Hugging Face safetensors) to ONNX for Reframer, and check
that the ONNX model gives the same answers as the original.

Only safetensors weights are loaded (no pickle, so no code can run from the weights file).
Run it in an isolated venv with CPU PyTorch:

    python -m venv tools/.export-venv
    tools/.export-venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    tools/.export-venv/Scripts/python -m pip install "transformers>=4.57" safetensors onnx onnxruntime pillow
    tools/.export-venv/Scripts/python reframer-rs/tools/export_detector.py tools/models/dfine-small-coco [TEST_IMAGE]

Expects MODEL_DIR/source/{model.safetensors,config.json,preprocessor_config.json} (downloaded from
the official repo at a pinned commit, see MODEL_DIR/source/SOURCE). Writes MODEL_DIR/model.onnx,
MODEL_DIR/labels.json and MODEL_DIR/preprocess.json, and appends checksums to MODEL_DIR/SHA256SUMS.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForObjectDetection


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    mdir = Path(sys.argv[1])
    src = mdir / "source"
    pre = json.loads((src / "preprocessor_config.json").read_text())
    h, w = pre["size"]["height"], pre["size"]["width"]
    model = AutoModelForObjectDetection.from_pretrained(src, use_safetensors=True).eval()
    # transformers' runtime shape assertions (torch_compilable_check) have no ONNX equivalent; they
    # only validate input sizes, so they're skipped for the export. The comparison below still
    # checks the ONNX model against the unmodified PyTorch model.
    for name, mod in list(sys.modules.items()):
        if name.startswith("transformers.models.") and hasattr(mod, "torch_compilable_check"):
            setattr(mod, "torch_compilable_check", lambda *a, **k: None)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values=pixel_values)
            return o.logits, o.pred_boxes

    # a real frame if given (better check than noise), else noise
    if len(sys.argv) > 2:
        from PIL import Image
        img = np.asarray(Image.open(sys.argv[2]).convert("RGB").resize((w, h)), np.float32) / 255.0
    else:
        img = np.random.default_rng(0).random((h, w, 3), np.float32)
    if pre.get("do_normalize"):
        img = (img - np.array(pre["image_mean"], np.float32)) / np.array(pre["image_std"], np.float32)
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].copy())

    out = mdir / "model.onnx"
    # torch.export-based exporter: handles these detectors' deformable attention correctly (the old
    # tracing exporter produced a model whose detections differed from PyTorch's)
    # Fixed batch of 1: these detectors specialise on the batch size during export (D-FINE pins it,
    # RF-DETR's batch>1 output stopped matching PyTorch), so Reframer runs views one at a time.
    prog = torch.onnx.export(
        Wrap(model).eval(), (x,), input_names=["pixel_values"], output_names=["logits", "pred_boxes"],
        opset_version=18, dynamo=True, external_data=False,
    )
    prog.optimize()
    prog.save(str(out))
    # DirectML (Windows GPU backend) rejects Reshape with allowzero=1, which the exporter sets on
    # every reshape. The flag only matters when a target shape contains a literal 0 (a zero-sized
    # dimension), which never happens here: every dimension, batch included, is at least 1.
    import onnx
    om = onnx.load(str(out))
    n_fixed = 0
    for node in om.graph.node:
        if node.op_type == "Reshape":
            for a in node.attribute:
                if a.name == "allowzero" and a.i == 1:
                    a.i = 0
                    n_fixed += 1
    onnx.save(om, str(out))
    print(f"  DirectML compatibility: cleared allowzero on {n_fixed} Reshape nodes")
    # Pre-compute constant subgraphs (positional encodings use Cos on constants, which neither
    # DirectML nor the DirectML package's CPU fallback can run). Basic-level optimisations are
    # provider-independent, so the folded model runs on any backend.
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    folded = out.with_suffix(".folded.onnx")
    so.optimized_model_filepath = str(folded)
    ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    folded.replace(out)
    left = sum(1 for n in onnx.load(str(out)).graph.node if n.op_type in ("Cos", "Sin"))
    print(f"  constant folding done; Cos/Sin nodes left: {left}")

    # same answers? compare top detections and raw outputs
    with torch.no_grad():
        tl, tb = Wrap(model).eval()(x)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ol, ob = sess.run(None, {"pixel_values": x.numpy()})
    dl = float(np.abs(ol - tl.numpy()).max())
    db = float(np.abs(ob - tb.numpy()).max())
    top_t = set(np.argsort(-tl.numpy()[0].max(-1))[:20].tolist())
    top_o = set(np.argsort(-ol[0].max(-1))[:20].tolist())
    print(f"{mdir.name}: max |logit diff| {dl:.2e}, max |box diff| {db:.2e}, top-20 queries agree {len(top_t & top_o)}/20")
    assert dl < 1e-2 and db < 1e-3, "ONNX output differs from PyTorch"

    labels = {int(k): v for k, v in model.config.id2label.items()}
    (mdir / "labels.json").write_text(json.dumps(labels, indent=1))
    (mdir / "preprocess.json").write_text(json.dumps({
        "width": w, "height": h, "rescale": pre.get("rescale_factor", 1 / 255),
        "normalize": bool(pre.get("do_normalize")), "mean": pre.get("image_mean"), "std": pre.get("image_std"),
        "num_classes": int(ol.shape[-1]), "queries": int(ol.shape[1]),
    }, indent=1))
    with open(mdir / "SHA256SUMS", "a") as f:
        for p in (out, mdir / "labels.json", mdir / "preprocess.json"):
            f.write(f"{sha256(p)} *{p.name}\n")
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB), {len(labels)} labels")


if __name__ == "__main__":
    main()
