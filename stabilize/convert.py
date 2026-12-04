#!/usr/bin/env python
"""SpyNet -> TFLite conversion for interpolate-app. Single entry point.

    python convert.py

Prereqs (in the project venv): torch (CPU), tensorflow-cpu, numpy, and the
weights file network-sintel-final.pytorch next to this script (official
source: https://content.sniklaus.com/github/pytorch-spynet/network-sintel-final.pytorch).

Runs two stages as subprocesses (torch and TF never share a process):
  stage 1  torch_side.py — loads the weights (weights_only=True), dumps
           weights.npz, and computes PyTorch reference flows for the two
           validation pairs (ref_*.npy, in_*.npy).
  stage 2  tf_side.py    — builds the TF graph at the fixed 256x320
           contract, transplants the weights, exports spynet.tflite
           (float32), and validates it against the reference flows
           (validation.txt).

Contract of spynet.tflite:
  inputs  'serving_default_img0:0' and 'serving_default_img1:0',
          float32 [1, 256, 320, 3] NHWC, RGB 0..1 (ImageNet normalization
          folded into the graph; the reference Network is fed BGR and
          flips back to RGB in its Preprocess, so RGB-in/normalize is
          the exact equivalent)
  output  'StatefulPartitionedCall:0', float32 [1, 256, 320, 2],
          flow in pixel units at 320x256, channels (dx, dy):
          flow(p) is the displacement of the content at p from img0 to
          img1, i.e. backwarping img1 at p + flow(p) reproduces img0.
  NOTE: Interpreter.get_input_details() lists img1 BEFORE img0 —
  always select input tensors by name, never by position.

Licenses: the sniklaus/pytorch-spynet code is GPL v3; the SpyNet weights
are free for non-commercial and scientific research purposes per the
original SPyNet authors (anuragranj/spynet) — see the repo README.
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(stage):
    print(f"=== {stage} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, stage)], check=True)


def main():
    run("torch_side.py")
    run("tf_side.py")
    path = os.path.join(HERE, "spynet.tflite")
    data = open(path, "rb").read()
    print(f"spynet.tflite: {len(data)} bytes")
    print(f"sha256: {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
