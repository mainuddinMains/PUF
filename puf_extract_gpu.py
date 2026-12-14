#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
puf_extract_gpu.py  —  GPU (CuPy) backend for puf_extract.py

The pipeline itself lives only in puf_extract.py. This file supplies GPU
versions of its four heavy operations, as the class GpuOps at the bottom:

  denoise      = cv2.fastNlMeansDenoisingColored    -> CUDA kernel `nlm`
  blur         = cv2.GaussianBlur (uint8)           -> CUDA kernels `grow` + `gcol`
  morph_close  = cv2.morphologyEx(MORPH_CLOSE)      -> CUDA kernel `morph`
  morph_open   = cv2.morphologyEx(MORPH_OPEN)       -> CUDA kernel `morph`

Every kernel copies OpenCV's own integer arithmetic, so the output is
identical to the CPU version bit for bit. verify_gpu.py checks this; run it
after changing anything here, or after upgrading OpenCV.

Use:   python run_all.py --gpu            (calls puf_extract.set_backend("gpu"))
       E.extract_key(raw, ops=GpuOps)    (one image)
Needs: cupy-cuda13x, an NVIDIA GPU
"""
import math
import numpy as np
import cv2
import cupy as cp

# NLM thread layout. Change these here only: the kernel and the launch
# both read them, so they cannot get out of step.
TILE = 32                 # one block = TILE x TILE output pixels
PPT = 4                   # output pixels per thread (stacked in one column)
SHARED_LIMIT = 48 * 1024  # static shared memory per block allowed by CUDA

# ===========================================================================
# 1) Non-local means denoising  (cv2.fastNlMeansDenoisingColored)
# ===========================================================================
# What NLM computes, for every pixel p:
#   for each offset d in the search window (search x search):
#     dist(d) = sum over the template window (template x template) of
#               squared differences between the patch at p and the patch at p+d
#     w(d)    = lut[dist(d) >> SHIFT]                (weight table, see _nlm_lut)
#   out(p) = round( sum_d w(d) * I(p+d)  /  sum_d w(d) )
#
# How the work is split:
#   grid  = image cut into TILE x TILE tiles, one block per tile
#   block = TILE x (TILE/PPT) threads; each thread owns PPT pixels in a column
#
# Python prepends  #define TILE, PPT, SH, TT, SHIFT, CN  (see _nlm_kernel),
# so the C code below has no Python formatting in it.
_NLM_BODY = r"""
#define B   (SH + TT)             // border a tile needs: search radius + template radius
#define NT  (TILE * TILE / PPT)   // threads per block
#define SW  (TILE + 2*B)          // side of the tile + border held in sI
#define DW  (TILE + 2*TT)         // side of the tile + template border held in sD

extern "C" __global__ void nlm(const unsigned char* __restrict__ ext,   // (H+2B) x (W+2B) x CN, reflect-101 padded
                               const int H, const int W,
                               const int* __restrict__ lut,             // dist >> SHIFT  ->  integer weight
                               unsigned char* __restrict__ out)         // H x W x CN
{
    __shared__ unsigned char sI[SW][SW][CN];  // input pixels of this tile + border
    __shared__ int sD[DW][DW];                // squared pixel difference for the current offset
    __shared__ int sR[DW][TILE];              // sD summed over TEMPLATE columns

    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TILE + tx;
    const int x0 = blockIdx.x * TILE, y0 = blockIdx.y * TILE;   // tile corner in the image
    const int EW = W + 2*B, EH = H + 2*B;                       // padded image size
    const int yb = ty * PPT;                                    // first tile row of this thread

    // (0) all threads together copy the tile + border into shared memory, once
    for (int k = tid; k < SW * SW; k += NT) {
        int ry = k / SW, rx = k % SW;
        int gy = min(y0 + ry, EH - 1), gx = min(x0 + rx, EW - 1);
        for (int c = 0; c < CN; c++) sI[ry][rx][c] = ext[(gy * EW + gx) * CN + c];
    }
    __syncthreads();

    // running totals for this thread's PPT pixels, kept in registers
    int est[PPT][CN], wsum[PPT];
    for (int p = 0; p < PPT; p++) { wsum[p] = 0; for (int c = 0; c < CN; c++) est[p][c] = 0; }

    for (int dy = -SH; dy <= SH; dy++) {
        for (int dx = -SH; dx <= SH; dx++) {
            // (1) squared difference between each pixel and the pixel (dy,dx) away,
            //     for the tile plus a template-radius border; threads share the entries
            for (int k = tid; k < DW * DW; k += NT) {
                int r = k / DW, q = k % DW;
                int d = 0;
                for (int c = 0; c < CN; c++) {
                    int a = sI[r + B - TT][q + B - TT][c];
                    int b = sI[r + B - TT + dy][q + B - TT + dx][c];
                    d += (a - b) * (a - b);
                }
                sD[r][q] = d;
            }
            __syncthreads();

            // (2) horizontal sums over the template width
            for (int k = tid; k < DW * TILE; k += NT) {
                int r = k / TILE, q = k % TILE, s = 0;
                for (int i = 0; i < 2*TT + 1; i++) s += sD[r][q + i];
                sR[r][q] = s;
            }
            __syncthreads();

            // (3) vertical sum of (2) = the full patch distance for the thread's first pixel;
            //     each next pixel down: add the new bottom row, drop the old top row
            int dist = 0;
            for (int i = 0; i < 2*TT + 1; i++) dist += sR[yb + i][tx];
            for (int p = 0; p < PPT; p++) {
                if (p > 0) dist += sR[yb + p + 2*TT][tx] - sR[yb + p - 1][tx];
                // (4) distance -> weight, then add the weighted shifted pixel
                int w = __ldg(&lut[dist >> SHIFT]);
                for (int c = 0; c < CN; c++) est[p][c] += w * (int)sI[yb + p + B + dy][tx + B + dx][c];
                wsum[p] += w;
            }
            __syncthreads();   // before the next offset overwrites sD / sR
        }
    }

    // (5) weighted average, rounded integer division (OpenCV divByWeightsSum)
    const int x = x0 + tx;
    for (int p = 0; p < PPT; p++) {
        const int y = y0 + yb + p;
        if (y < H && x < W) {
            unsigned uw = (unsigned)wsum[p];
            for (int c = 0; c < CN; c++) {
                unsigned v = ((unsigned)est[p][c] + uw / 2) / uw;
                out[(y * W + x) * CN + c] = (unsigned char)(v > 255 ? 255 : v);
            }
        }
    }
}
"""

_NLM_KERNELS = {}
_LUT_CACHE = {}


def _bin_shift(template):
    """Smallest p with 2**p >= template**2 (OpenCV almost_template_window_size_sq_bin_shift)."""
    p = 0
    while (1 << p) < template * template:
        p += 1
    return p


def _nlm_shared_bytes(cn, template, search):
    """Shared memory one block of the nlm kernel uses (sI + sD + sR)."""
    tt, b = template // 2, search // 2 + template // 2
    sw, dw = TILE + 2 * b, TILE + 2 * tt
    return sw * sw * cn + dw * dw * 4 + dw * TILE * 4


def _nlm_kernel(cn, template, search):
    """Compile (once per setting) the nlm kernel for cn channels and these window sizes."""
    key = (cn, template, search)
    if key not in _NLM_KERNELS:
        assert TILE % PPT == 0, "TILE must be a multiple of PPT"
        smem = _nlm_shared_bytes(cn, template, search)
        if smem > SHARED_LIMIT:
            raise ValueError("NLM template=%d search=%d needs %d bytes of shared memory "
                             "per block (limit %d): lower TILE" % (template, search, smem, SHARED_LIMIT))
        defines = dict(TILE=TILE, PPT=PPT, SH=search // 2, TT=template // 2,
                       SHIFT=_bin_shift(template), CN=cn)
        header = "".join("#define %s %d\n" % kv for kv in defines.items())
        _NLM_KERNELS[key] = cp.RawKernel(header + _NLM_BODY, "nlm")
    return _NLM_KERNELS[key]


def _nlm_lut(h, cn, template, search):
    """OpenCV's weight table almost_dist2weight (integer weights).

    Copied from the FastNlMeansDenoisingInvoker constructor in OpenCV
    modules/photo/src/fast_nlmeans_denoising_invoker.hpp:
      - fixed_point_mult = INT_MAX / (search^2 * 255): the largest weight scale
        for which  sum of (weight * 255)  over all search^2 offsets still fits
        in an int, so `est` in the kernel cannot overflow
      - index = dist >> bin_shift, a cheap stand-in for dist / template^2
      - weight = round(fixed_point_mult * exp(-dist / (h^2 * cn))), half to even
      - weights below 0.001 * fixed_point_mult are set to 0 (WEIGHT_THRESHOLD)
    """
    key = (float(h), cn, template, search)
    if key not in _LUT_CACHE:
        shift = _bin_shift(template)
        mult = float(1 << shift) / (template * template)    # almost_dist2actual_dist_multiplier
        fpm = 2147483647 // (search * search * 255)          # fixed_point_mult
        n = int(255 * 255 * cn / mult + 1)                    # table length (max distance)
        hh = float(np.float32(h) * np.float32(h))             # OpenCV squares h as float
        dist = np.arange(n, dtype=np.float64) * mult
        w = np.rint(fpm * np.exp(-dist / (hh * cn))).astype(np.int64)   # cvRound = half to even
        w[w < 0.001 * fpm] = 0                                # WEIGHT_THRESHOLD
        _LUT_CACHE[key] = cp.asarray(w.astype(np.int32))
    return _LUT_CACHE[key]


def nlm_gpu(src, h, template, search):
    """cv2.fastNlMeansDenoising on a 1- or 2-channel uint8 cupy array (H x W [x cn])."""
    cn = 1 if src.ndim == 2 else src.shape[2]
    H, W = src.shape[:2]
    b = search // 2 + template // 2
    pad = ((b, b), (b, b)) + (((0, 0),) if cn > 1 else ())
    ext = cp.ascontiguousarray(cp.pad(src, pad, mode="reflect"))   # numpy "reflect" = BORDER_REFLECT_101
    out = cp.empty_like(src)
    grid = ((W + TILE - 1) // TILE, (H + TILE - 1) // TILE)
    block = (TILE, TILE // PPT)
    _nlm_kernel(cn, template, search)(
        grid, block, (ext, np.int32(H), np.int32(W), _nlm_lut(h, cn, template, search), out))
    return out


def denoise_colored_gpu(img, h, h_color, template, search):
    """= cv2.fastNlMeansDenoisingColored(img, None, h, h_color, template, search).

    Same steps as OpenCV (modules/photo/src/denoising.cpp): BGR -> Lab,
    denoise L with h and a,b together (2 channels) with h_color, Lab -> BGR.
    Takes and returns a numpy BGR image.
    """
    lab = cp.asarray(cv2.cvtColor(img, cv2.COLOR_LBGR2Lab))
    out = cp.empty_like(lab)
    out[:, :, 0] = nlm_gpu(cp.ascontiguousarray(lab[:, :, 0]), h, template, search)
    out[:, :, 1:3] = nlm_gpu(cp.ascontiguousarray(lab[:, :, 1:3]), h_color, template, search)
    return cv2.cvtColor(cp.asnumpy(out), cv2.COLOR_Lab2LBGR)


# ===========================================================================
# 2) GaussianBlur and 3) morphology : one thread per output pixel
# ===========================================================================
# grid = (ceil(W/256), H) blocks of 256 threads: blockIdx.y is the image row.
_PIXEL_SRC = r"""
__device__ __forceinline__ int refl101(int i, int n) {      // BORDER_REFLECT_101
    if (i < 0) i = -i;
    if (i >= n) i = 2*n - 2 - i;
    return i;
}

// Gaussian, horizontal pass. Kernel taps are integers summing to 256, so
// u8 * tap is exact 8.8 fixed point. Max 255*256: fits easily in an int.
extern "C" __global__ void grow(const unsigned char* __restrict__ src, int* __restrict__ dst,
                                const int H, const int W, const int* __restrict__ k,
                                const int r, const int lo, const int hi)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W) return;
    const unsigned char* row = src + (size_t)y * W;
    int acc = 0;
    for (int i = lo; i <= hi; i++) acc += __ldg(&k[i]) * (int)row[refl101(x + i - r, W)];
    dst[(size_t)y * W + x] = acc;
}

// Gaussian, vertical pass on the 8.8 values -> 16.16 (max 255*256*256 < 2^31),
// then round half up back to u8, as OpenCV's fixed-point path does.
extern "C" __global__ void gcol(const int* __restrict__ src, unsigned char* __restrict__ dst,
                                const int H, const int W, const int* __restrict__ k,
                                const int r, const int lo, const int hi)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W) return;
    int acc = 0;
    for (int i = lo; i <= hi; i++) acc += __ldg(&k[i]) * src[(size_t)refl101(y + i - r, H) * W + x];
    unsigned v = ((unsigned)acc + 32768u) >> 16;
    dst[(size_t)y * W + x] = (unsigned char)(v > 255 ? 255 : v);
}

// Grey dilate (is_max=1) or erode (is_max=0). The structuring element comes as
// n (dy,dx) offsets. Pixels outside the image are skipped, which is what
// OpenCV's default morphology border does.
extern "C" __global__ void morph(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
                                 const int H, const int W, const int* __restrict__ offs,
                                 const int n, const int is_max)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W) return;
    int v = is_max ? 0 : 255;
    for (int i = 0; i < n; i++) {
        int yy = y + offs[2*i], xx = x + offs[2*i + 1];
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        int p = src[(size_t)yy * W + xx];
        v = is_max ? max(v, p) : min(v, p);
    }
    dst[(size_t)y * W + x] = (unsigned char)v;
}
"""

_PIXEL_MOD = None
ROW_THREADS = 256          # threads per block for the per-pixel kernels


def _pixel_kernel(name):
    global _PIXEL_MOD
    if _PIXEL_MOD is None:
        _PIXEL_MOD = cp.RawModule(code=_PIXEL_SRC)
    return _PIXEL_MOD.get_function(name)


def _row_grid(H, W):
    return ((W + ROW_THREADS - 1) // ROW_THREADS, H), (ROW_THREADS,)


_GK_CACHE = {}


def _gauss_kernel_u8(sigma):
    """The integer kernel (taps sum to 256) OpenCV uses for 8-bit GaussianBlur.

    Copied from OpenCV modules/imgproc/src/smooth.dispatch.cpp
    (createGaussianKernels / getGaussianKernelBitExact):
      - ksize = round(sigma * 3 * 2 + 1) | 1   for 8-bit images
      - taps are rounded one by one, each carrying the previous rounding error
        forward, and the centre tap takes whatever makes the sum exactly 256
    Returns (taps on the GPU, radius, first non-zero tap, last non-zero tap).
    """
    if sigma in _GK_CACHE:
        return _GK_CACHE[sigma]
    n = int(round(sigma * 3 * 2 + 1)) | 1
    scale2x = -0.125 / (sigma * sigma)
    n2 = (n - 1) // 2
    vals, s = [], 0.0
    for i in range(n2):
        x = 1 - n + 2 * i
        t = math.exp(float(x * x) * scale2x)
        vals.append(t)
        s += t
    s = s * 2.0 + 1.0
    mul1 = 1.0 / s
    k = [0] * n
    err, tot = 0.0, 0
    for i in range(n2):                                          # carry the rounding error
        adj = vals[i] * mul1 * 256.0 + err
        v0 = round(adj)                                          # half to even (cvRound)
        err = adj - v0
        k[i] = k[n - 1 - i] = v0
        tot += v0
    k[n2] = 256 - 2 * tot
    nz = [i for i, v in enumerate(k) if v != 0]                  # zero taps add nothing: skip them
    res = (cp.asarray(np.array(k, np.int32)), n2, nz[0], nz[-1])
    _GK_CACHE[sigma] = res
    return res


def gaussian_blur_gpu(src, sigma):
    """= cv2.GaussianBlur(src, (0, 0), sigma) for a uint8 2-D cupy array."""
    H, W = src.shape
    k, r, lo, hi = _gauss_kernel_u8(float(sigma))
    tmp = cp.empty((H, W), cp.int32)
    out = cp.empty((H, W), cp.uint8)
    grid, block = _row_grid(H, W)
    args = (np.int32(H), np.int32(W), k, np.int32(r), np.int32(lo), np.int32(hi))
    _pixel_kernel("grow")(grid, block, (src, tmp) + args)
    _pixel_kernel("gcol")(grid, block, (tmp, out) + args)
    return out


_SE_CACHE = {}


def _se_offsets(ksize):
    """Ellipse structuring element as a flat list of (dy, dx) offsets."""
    if ksize not in _SE_CACHE:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        a = ksize // 2
        ys, xs = np.nonzero(se)
        offs = np.stack([ys - a, xs - a], 1).astype(np.int32).ravel()
        _SE_CACHE[ksize] = (cp.asarray(offs), len(ys))
    return _SE_CACHE[ksize]


def _morph(src, ksize, is_max):
    H, W = src.shape
    offs, n = _se_offsets(ksize)
    out = cp.empty_like(src)
    grid, block = _row_grid(H, W)
    _pixel_kernel("morph")(grid, block, (src, out, np.int32(H), np.int32(W), offs,
                                         np.int32(n), np.int32(is_max)))
    return out


def morph_close_gpu(src, ksize):
    """= cv2.morphologyEx(src, MORPH_CLOSE, ellipse ksize): dilate, then erode."""
    return _morph(_morph(src, ksize, 1), ksize, 0)


def morph_open_gpu(src, ksize):
    """= cv2.morphologyEx(src, MORPH_OPEN, ellipse ksize): erode, then dilate."""
    return _morph(_morph(src, ksize, 0), ksize, 1)


# ===========================================================================
# The backend puf_extract.py uses (same methods as puf_extract.CpuOps)
# ===========================================================================
class GpuOps:
    name = "GPU (CuPy)"
    xp = cp
    to_device = staticmethod(cp.asarray)
    to_host = staticmethod(cp.asnumpy)
    denoise = staticmethod(denoise_colored_gpu)
    blur = staticmethod(gaussian_blur_gpu)
    morph_close = staticmethod(morph_close_gpu)
    morph_open = staticmethod(morph_open_gpu)
