#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_gpu.py  —  check that the GPU backend gives exactly the CPU (OpenCV) result

For every image in  input img/ :
  step by step : denoise, blur sigma=SMOOTH_SIG, blur sigma=BG_SIG, close, open
                 (each step gets the same input on CPU and GPU, outputs must be equal)
  end to end   : the key and spot list from extract_key, for the original and
                 for --perturb N perturbed copies (as used by intra-HD)

Run after changing puf_extract_gpu.py or upgrading OpenCV / CuPy.
Writes nothing; PUF_최종결과/ is not touched.

Run:   python verify_gpu.py               # originals + 2 perturbed copies each
       python verify_gpu.py --perturb 0   # originals only
Exit code: 0 = all identical, 1 = something differs
"""
import sys
import numpy as np
import cv2

import puf_extract as E
import puf_extract_gpu as G
import puf_metrics as M

CPU, GPU = E.CpuOps, G.GpuOps
failures = 0


def check(label, cpu_out, gpu_out):
    """Print OK / MISMATCH for one comparison; count mismatches."""
    global failures
    a, b = np.asarray(cpu_out), GPU.to_host(gpu_out)
    if a.shape == b.shape and np.array_equal(a, b):
        print("   OK        %s" % label)
        return
    failures += 1
    if a.shape != b.shape:
        print("   MISMATCH  %s  (shape %s vs %s)" % (label, a.shape, b.shape))
    else:
        diff = np.abs(a.astype(np.int64) - b.astype(np.int64))
        print("   MISMATCH  %s  (%d values differ, max diff %d)"
              % (label, int((diff > 0).sum()), int(diff.max())))


def check_steps(raw):
    """Each heavy step on its own, CPU and GPU fed the same input."""
    img = E.crop_square(raw)
    nlm = (E.DENOISE_H, E.DENOISE_H, E.NLM_TEMPLATE, E.NLM_SEARCH)
    den = CPU.denoise(img, *nlm)
    check("denoise (NLM)", den, GPU.denoise(img, *nlm))

    gray = cv2.cvtColor(den, cv2.COLOR_BGR2GRAY)
    sm = CPU.blur(gray, E.SMOOTH_SIG)
    check("blur sigma=%s" % E.SMOOTH_SIG, sm, GPU.blur(GPU.to_device(gray), E.SMOOTH_SIG))
    bg = CPU.blur(sm, E.BG_SIG)
    check("blur sigma=%s" % E.BG_SIG, bg, GPU.blur(GPU.to_device(sm), E.BG_SIG))

    contrast = np.clip(bg.astype(np.int16) - sm.astype(np.int16), 0, 255).astype(np.uint8)
    binar = (contrast > E.FLOOR).astype(np.uint8) * 255
    closed = CPU.morph_close(binar, E.CLOSE_K)
    check("close k=%d" % E.CLOSE_K, closed, GPU.morph_close(GPU.to_device(binar), E.CLOSE_K))
    check("open k=%d" % E.OPEN_K, CPU.morph_open(closed, E.OPEN_K),
          GPU.morph_open(GPU.to_device(closed), E.OPEN_K))


def check_key(label, raw):
    """Whole pipeline on each backend: same key and same spots."""
    key_c, cells_c, info_c = E.extract_key(raw, ops=CPU)
    key_g, cells_g, info_g = E.extract_key(raw, ops=GPU)
    check("key  " + label, key_c, key_g)
    global failures
    if info_c["meta"] != info_g["meta"] or cells_c != cells_g:
        failures += 1
        print("   MISMATCH  spots  %s" % label)


def main():
    n_perturb = 2
    if "--perturb" in sys.argv:
        n_perturb = int(sys.argv[sys.argv.index("--perturb") + 1])
    imgs = E.list_images()
    if not imgs:
        sys.exit("no images in " + E.INPUT_DIR)

    for name, path in imgs:
        raw = E.imread_u(path)
        print("\n%s" % name)
        check_steps(raw)
        check_key("original", raw)
        for i in range(n_perturb):
            check_key("perturbed #%d" % (i + 1), M.perturb(raw))

    print("\n%s" % ("ALL IDENTICAL: GPU == CPU" if failures == 0
                     else "%d MISMATCH(ES): GPU differs from CPU" % failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
