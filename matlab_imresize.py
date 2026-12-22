"""
MATLAB-equivalent imresize (bicubic, antialiasing on) for 2-D arrays.

Reproduces imresize(A, [h w]) under MATLAB's defaults: method 'bicubic' and
Antialiasing true. The details that actually change the output bits:

  * antialiasing widens the kernel and scales its amplitude only along a
    dimension that is being reduced; a growing dimension uses plain cubic;
  * out-of-range source indices are mirrored half-sample symmetrically, the
    way MATLAB's aux = [1:L, L:-1:1] modular indexing does, not clamped;
  * MATLAB resizes the dimension with the smaller scale factor first;
  * for an integer-class input the result is rounded and saturated after
    each dimension pass, not only at the end.
"""

import numpy as np


def round_half_up(x):
    """MATLAB's rounding: halves go away from zero, not to the even neighbour.

    numpy's round is banker's rounding, which differs from MATLAB on exact
    .5 ties and shifts a handful of pixels per image by one level.
    """
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def _cubic(x):
    # MATLAB's bicubic kernel (Keys, a = -0.5).
    ax = np.abs(x)
    ax2 = ax * ax
    ax3 = ax2 * ax

    f = (1.5 * ax3 - 2.5 * ax2 + 1.0) * (ax <= 1.0)
    f = f + (-0.5 * ax3 + 2.5 * ax2 - 4.0 * ax + 2.0) * ((ax > 1.0) & (ax <= 2.0))

    return f


def _contributions(in_length, out_length, scale, kernel_width=4.0):
    """Weights and source indices for one dimension, as MATLAB computes them."""
    antialias = scale < 1.0

    if antialias:
        kernel_width = kernel_width / scale

    # Output coordinates mapped back to input space, with the half-pixel
    # offset that aligns sample centres.
    x = np.arange(1, out_length + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)

    left = np.floor(u - kernel_width / 2.0)

    p = int(np.ceil(kernel_width)) + 2
    indices = left[:, None] + np.arange(p, dtype=np.float64)[None, :]

    delta = u[:, None] - indices
    weights = scale * _cubic(scale * delta) if antialias else _cubic(delta)

    norm = np.sum(weights, axis=1, keepdims=True)
    weights = np.divide(weights, norm, out=np.zeros_like(weights), where=norm != 0)

    # Half-sample symmetric mirroring: aux = [1..L, L..1], 1-based, modular.
    aux = np.concatenate([np.arange(1, in_length + 1), np.arange(in_length, 0, -1)])
    idx = np.mod(indices.astype(np.int64) - 1, len(aux))
    indices = aux[idx] - 1  # back to 0-based

    # Drop columns that are zero for every output sample.
    keep = np.any(weights != 0, axis=0)

    return weights[:, keep], indices[:, keep].astype(np.intp)


def _resize_along_dim(A, dim, weights, indices):
    # The gather below acts on axis 1, so axis 0 is handled by transposing.
    if dim == 0:
        A = A.T

    out = np.einsum('ijk,jk->ij', A[:, indices], weights, optimize=True)

    if dim == 0:
        out = out.T

    return out


def imresize(A, output_shape):
    """Resize a 2-D array to output_shape = (height, width), as MATLAB does.

    uint8 in, uint8 out, with rounding and saturation after each dimension
    pass. Floating-point input is returned as float64.
    """
    A = np.asarray(A)
    is_int = A.dtype == np.uint8

    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    in_h, in_w = A.shape

    scale = (out_h / in_h, out_w / in_w)

    work = A.astype(np.float64)

    plan = {
        0: _contributions(in_h, out_h, scale[0]),
        1: _contributions(in_w, out_w, scale[1]),
    }

    # Smaller scale factor first, as MATLAB orders the passes.
    order = [0, 1] if scale[0] <= scale[1] else [1, 0]

    for dim in order:
        weights, indices = plan[dim]
        work = _resize_along_dim(work, dim, weights, indices)

        if is_int:
            work = np.clip(round_half_up(work), 0, 255)

    return work.astype(np.uint8) if is_int else work
