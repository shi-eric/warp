# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes
import io
import mmap
import sys
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np

import warp as wp
from warp._src.types import array_t
from warp.tests.unittest_utils import *


def _fake_large(device, n=2**31 + 16, dtype=wp.int8):
    """Build a large 1-D array over a small buffer.

    Only safe for code paths that never dereference past the buffer, such as metadata checks
    or calls that are expected to raise. The buffer holds at least one element of the largest
    dtype used by the tests.
    """
    backing = wp.zeros(16, dtype=wp.int8, device=device)
    return backing, wp.array(ptr=backing.ptr, shape=(n,), dtype=dtype, device=device)


def test_large_rejected_by_32bit_paths(test, device):
    _backing, a = _fake_large(device)
    for call in (lambda: a[0:4], lambda: a.reshape((2**30 + 8, 2)), lambda: a.view(wp.uint8)):
        with test.assertRaisesRegex(ValueError, "2147483664"):
            call()


class _OwnDescriptorSubclass(wp.array):
    """Return a prepacked descriptor with the array's current metadata."""

    def __ctype__(self):
        desc = array_t()
        desc.data = self.ptr
        desc.ndim = self.ndim
        for i in range(self.ndim):
            desc.shape[i] = self.shape[i]
            desc.strides[i] = self.strides[i]
        return desc


def test_large_overriding_subclass_rejected(test, device):
    backing = wp.zeros(16, dtype=wp.int8, device=device)
    big = _OwnDescriptorSubclass(ptr=backing.ptr, shape=(2**31 + 16,), dtype=wp.int8, device=device)
    lengths = wp.empty(2, dtype=wp.int64, device=device)
    pattern = str(2**31 + 16)

    with test.assertRaisesRegex(RuntimeError, r"argument 'x'.*" + pattern):
        wp.launch(_length32, dim=1, inputs=[big], outputs=[lengths], device=device)

    s = _HasArray()
    with test.assertRaisesRegex(TypeError, r"Struct field 'a'.*" + pattern):
        s.a = big

    wide_stride = _OwnDescriptorSubclass(ptr=backing.ptr, shape=(2,), strides=(2**32,), dtype=wp.int8, device=device)
    with test.assertRaisesRegex(RuntimeError, "stride.*4294967296"):
        wp.launch(_length32, dim=1, inputs=[wide_stride], outputs=[lengths], device=device)

    small = _OwnDescriptorSubclass(ptr=backing.ptr, shape=(8,), dtype=wp.int8, device=device)
    wp.launch(_length32, dim=1, inputs=[small], outputs=[lengths], device=device)
    np.testing.assert_array_equal(lengths.numpy(), [8, 8])
    s.a = small
    test.assertEqual(s.a.shape, (8,))


@wp.struct
class _HasArray:
    a: wp.array[wp.int8]


def test_large_rejected_elsewhere(test, device):
    _backing, a = _fake_large(device)
    _fbacking, f = _fake_large(device, dtype=wp.float32)
    _ibacking, big_indices = _fake_large(device, dtype=wp.int32)
    small = wp.zeros(4, dtype=wp.int8, device=device)
    small_indices = wp.zeros(4, dtype=int, device=device)
    pattern = str(2**31 + 16)

    # struct field assignment
    s = _HasArray()
    with test.assertRaisesRegex(ValueError, pattern):
        s.a = a

    # indexed arrays: large data array and large index array
    with test.assertRaisesRegex(ValueError, pattern):
        wp.indexedarray(a, [small_indices])
    with test.assertRaisesRegex(ValueError, pattern):
        wp.indexedarray(small, [big_indices])

    # utilities that pass sizes to native code as C ints
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.array_sum(f)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.array_inner(f, f)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.array_scan(f, f)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.array_cast(f, a)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.radix_sort_pairs(f, f, f.size)
    with test.assertRaisesRegex(ValueError, str(big_indices.size - 1)):
        wp.utils.segmented_sort_pairs(f, f, 4, big_indices)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.segmented_sort_pairs(f, f, 4, big_indices, big_indices)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.utils.runlength_encode(f, f, big_indices)

    # BVH construction passes the array length as a C int
    _bounds_backing, bounds = _fake_large(device, dtype=wp.vec3)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.Bvh(bounds, bounds)

    wp.synchronize_device(device)


def test_native_count_bounds(test, device):
    backing = wp.full(4, 7.0, dtype=float, device=device)
    big = wp.array(ptr=backing.ptr, shape=(65536, 65536), dtype=float, device=device)
    for call in (
        lambda: wp.utils.array_scan(big, big),
        lambda: wp.utils.array_sum(big),
        lambda: wp.utils.array_inner(big, big),
        lambda: wp.utils.runlength_encode(big, big, big),
    ):
        with test.assertRaisesRegex(ValueError, str(big.size)):
            call()
    test.assertEqual(wp.utils.array_sum(big, value_count=2), 14.0)
    test.assertEqual(wp.utils.array_inner(big, big, count=2), 98.0)

    out = wp.zeros(1, dtype=float, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        with test.assertRaisesRegex(ValueError, str(big.size)):
            wp.utils.array_scan(big, big)
        with test.assertRaisesRegex(ValueError, str(big.size)):
            wp.utils.array_sum(big, out=out)
        wp.utils.array_sum(backing, out=out)
    wp.capture_launch(capture.graph)
    test.assertEqual(out.numpy()[0], 28.0)

    for stride in (2**32, -(2**32)):
        x = wp.array(ptr=backing.ptr, shape=(2,), strides=(stride,), dtype=float, device=device)
        y = wp.empty(2, dtype=float, device=device)
        with test.assertRaisesRegex(ValueError, str(stride)):
            wp.utils.array_scan(x, y)
        with test.assertRaisesRegex(ValueError, str(stride)):
            wp.utils.array_scan(y, x)
        with test.assertRaisesRegex(ValueError, str(stride)):
            wp.utils.array_sum(x, axis=0)
        with test.assertRaisesRegex(ValueError, str(stride)):
            wp.utils.array_inner(y, x, axis=0)
        test.assertEqual(wp.utils.array_sum(x, value_count=1), 7.0)
        test.assertEqual(wp.utils.array_inner(x, x, count=1), 49.0)
    np.testing.assert_array_equal(backing.numpy(), [7.0] * 4)


def test_bounded_large_utilities(test, device):
    def large_view(storage, stride=None):
        return wp.array(ptr=storage.ptr, shape=(2**31 + 1,), strides=stride, dtype=storage.dtype, device=device)

    backing = wp.array([1.0, 9.0, 2.0, 9.0], dtype=wp.float32, device=device)
    x = large_view(backing, (8,))
    test.assertEqual(wp.utils.array_sum(x, value_count=2), 3.0)
    test.assertEqual(wp.utils.array_inner(x, x, count=2), 5.0)

    broadcast = large_view(backing, (0,))
    test.assertEqual(wp.utils.array_sum(broadcast, value_count=3), 3.0)
    test.assertEqual(wp.utils.array_inner(broadcast, broadcast, count=3), 3.0)

    vectors = wp.array([[1, 2, 3], [4, 5, 6]], dtype=wp.vec3, device=device)
    reversed_vectors = wp.array(
        ptr=vectors.ptr + 12, shape=(2,), strides=(-12,), capacity=vectors.capacity, dtype=wp.vec3, device=device
    )
    np.testing.assert_array_equal(wp.utils.array_sum(reversed_vectors), [5.0, 7.0, 9.0])
    test.assertEqual(wp.utils.array_inner(reversed_vectors, reversed_vectors), 91.0)

    keys = wp.array([3, 1, 0, 0], dtype=int, device=device)
    values = wp.array([7, 9, 0, 0], dtype=int, device=device)
    offsets = wp.array([0, 2], dtype=int, device=device)
    for sort, args in ((wp.utils.radix_sort_pairs, ()), (wp.utils.segmented_sort_pairs, (offsets,))):
        keys.assign([3, 1, 0, 0])
        values.assign([7, 9, 0, 0])
        sort(large_view(keys), large_view(values), 2, *args)
        np.testing.assert_array_equal(keys.numpy()[:2], [1, 3])
        np.testing.assert_array_equal(values.numpy()[:2], [9, 7])

    copied = wp.zeros_like(keys)
    wp.utils.array_cast(large_view(keys), large_view(copied), count=2)
    wp.utils.array_cast(large_view(values), large_view(copied), count=0)
    np.testing.assert_array_equal(copied.numpy(), [1, 3, 0, 0])

    runs = wp.zeros_like(keys)
    lengths = wp.zeros_like(keys)
    count = wp.utils.runlength_encode(large_view(keys), large_view(runs), large_view(lengths), value_count=2)
    test.assertEqual(count, 2)
    np.testing.assert_array_equal(runs.numpy()[:2], [1, 3])
    np.testing.assert_array_equal(lengths.numpy()[:2], [1, 1])
    with test.assertRaisesRegex(RuntimeError, "input size"):
        wp.utils.runlength_encode(keys, runs, lengths, value_count=5)
    with test.assertRaisesRegex(RuntimeError, "contiguous"):
        wp.utils.runlength_encode(keys[::2], runs, lengths)
    with test.assertRaisesRegex(RuntimeError, "storage for one element"):
        wp.utils.runlength_encode(keys, runs, lengths, run_count=wp.empty(0, dtype=int, device=device))


def test_large_rejected_by_volume(test, device):
    # The native Volume builders take the point count as a C int; each entry point raises first.
    _backing, big = _fake_large(device, dtype=wp.vec3i)
    small = wp.array([[0, 0, 0], [8, 8, 8]], dtype=wp.vec3i, device=device)
    _mbacking, big_mask = _fake_large(device, dtype=wp.int32)
    pattern = str(2**31 + 16)

    with test.assertRaisesRegex(ValueError, pattern):
        wp.Volume.allocate_by_tiles(big, voxel_size=0.1, device=device)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.Volume.allocate_by_voxels(big, voxel_size=0.1, device=device)
    with test.assertRaisesRegex(ValueError, pattern):
        wp.Volume.allocate_by_tiles(small, voxel_size=0.1, point_mask=big_mask, device=device)

    for allocate in (wp.Volume.allocate_by_tiles, wp.Volume.allocate_by_voxels):
        volume = allocate(small, voxel_size=0.1, rebuildable=True, device=device)
        with test.assertRaisesRegex(ValueError, pattern):
            volume.rebuild(big)
    wp.synchronize_device(device)


def test_large_rejected_by_mesh_and_hash_grid(test, device):
    backing = wp.zeros(16, dtype=wp.int8, device=device)
    pattern = str(2**31 + 16)
    indices = wp.array([0, 0, 0], dtype=wp.int32, device=device)
    grid = wp.HashGrid(4, 4, 4, device=device)
    # A plain array, and a subclass whose own __ctype__() would wrap the length without a check.
    for cls in (wp.array, _OwnDescriptorSubclass):
        big = cls(ptr=backing.ptr, shape=(2**31 + 16,), dtype=wp.vec3, device=device)
        with test.subTest(cls=cls.__name__):
            with test.assertRaisesRegex(ValueError, pattern):
                wp.Mesh(points=big, indices=indices)
            with test.assertRaisesRegex(ValueError, pattern):
                grid.build(big, radius=1.0)
    with test.assertRaisesRegex(ValueError, pattern):
        grid.reserve(2**31 + 16)
    wp.synchronize_device(device)


def test_large_noncontiguous_copy_rejected(test, device):
    backing = wp.zeros(16, dtype=wp.int8, device=device)
    pattern = str(2**31 + 16)
    for cls in (wp.array, _OwnDescriptorSubclass):
        strided = cls(ptr=backing.ptr, shape=(2**31 + 16,), strides=(2,), dtype=wp.int8, device=device)
        test.assertFalse(strided.is_contiguous)
        with test.subTest(cls=cls.__name__):
            with test.assertRaisesRegex(ValueError, pattern):
                wp.copy(strided, strided)
    np.testing.assert_array_equal(backing.numpy(), np.zeros(16, dtype=np.int8))


def test_large_zero_stride_gradient(test, device):
    a = wp.empty(2**31, dtype=wp.float32, strides=(0,), device=device, requires_grad=True)
    grad_element = wp.array(ptr=a.grad.ptr, shape=(1,), dtype=a.grad.dtype, device=device)
    test.assertEqual(grad_element.numpy().item(), 0.0)

    a.grad.fill_(2.0)
    test.assertEqual(grad_element.numpy().item(), 2.0)
    tape = wp.Tape()
    tape.record_func(lambda: None, arrays=[a])
    tape.zero()
    test.assertEqual(grad_element.numpy().item(), 0.0)


def test_large_copy_on_tape_rejected(test, device):
    backing, big = _fake_large(device, dtype=wp.float32)
    grad_backing, big_grad = _fake_large(device, dtype=wp.float32)
    big.grad = big_grad
    small = wp.ones(4, dtype=float, device=device, requires_grad=True)
    small.grad.fill_(2.0)
    pattern = "cannot be recorded"
    # A one-element copy fits inside the backing buffers even if it is not rejected.
    with wp.Tape(), test.assertRaisesRegex(ValueError, pattern):
        wp.copy(big, small, count=1)
    np.testing.assert_array_equal(backing.numpy(), np.zeros(16))
    np.testing.assert_array_equal(grad_backing.numpy(), np.zeros(16))

    with wp.Tape(), test.assertRaisesRegex(ValueError, pattern):
        wp.copy(small, big, count=1)
    np.testing.assert_array_equal(small.numpy(), np.ones(4))
    np.testing.assert_array_equal(small.grad.numpy(), np.full(4, 2.0))

    # copies of small arrays are still recorded and differentiated
    small.grad.zero_()
    src = wp.array([1.0, 2.0, 3.0, 4.0], dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.copy(small, src)
    tape.backward(grads={small: wp.ones_like(small)})
    np.testing.assert_array_equal(src.grad.numpy(), np.ones(4))


def test_large_rejected_by_texture(test, device):
    _backing, big = _fake_large(device, dtype=wp.float32)
    with test.assertRaisesRegex(ValueError, str(big.size)):
        wp.Texture1D(big, device=device)


@wp.kernel(module="unique")
def _mixed_generic_large(x: wp.largearray[float], y: wp.array[float], scale: Any):
    y[0] = x[len(x) - wp.int64(1)] * float(scale)


@wp.kernel
def _array_length(x: Any, out: wp.array[wp.int64]):
    out[0] = wp.int64(len(x))
    out[1] = wp.int64(x.shape[0])


_length_large = wp.overload(_array_length, {"x": wp.largearray[wp.int8]})
_length_large_float = wp.overload(_array_length, {"x": wp.largearray[float]})
_length32 = wp.overload(_array_length, {"x": wp.array[wp.int8]})


@wp.kernel(module="unique")
def _generic_large(x: wp.largearray[Any], out: wp.array[wp.int64]):
    out[0] = len(x)
    out[1] = wp.int64(x[0])


def test_launch_generic_large(test, device):
    out = wp.empty(2, dtype=wp.int64, device=device)
    for dtype, size in ((wp.int32, 3), (wp.float32, 2**31 + 1)):
        backing = wp.full(1, 7, dtype=dtype, device=device)
        x = wp.array(ptr=backing.ptr, shape=(size,), strides=(0,), dtype=dtype, device=device)
        wp.launch(_generic_large, dim=1, inputs=[x, out], device=device)
        np.testing.assert_array_equal(out.numpy(), [size, 7])

    with test.assertRaisesRegex(TypeError, "type mismatch"):
        wp.launch(_generic_large, dim=1, inputs=[wp.empty((1, 1), device=device), out], device=device)


def test_ordinary_descriptor_stride(test, device):
    backing = wp.zeros(1, dtype=wp.int8, device=device)
    out = wp.empty(2, dtype=wp.int64, device=device)
    for stride in (2**31 - 1, -(2**31), 2**31, -(2**31) - 1):
        x = wp.array(ptr=backing.ptr, dtype=wp.int8, shape=(2,), strides=(stride,), device=device)
        if -(2**31) <= stride < 2**31:
            wp.launch(_length32, dim=1, inputs=[x, out], device=device)
            np.testing.assert_array_equal(out.numpy(), [2, 2])
        else:
            with test.assertRaisesRegex(ValueError, rf"stride.*{stride}.*dimension 0"):
                wp.launch(_length32, dim=1, inputs=[x, out], device=device)


def test_launch_mixed_signature(test, device):
    small = wp.full(1, 3.0, dtype=float, device=device)
    # Read a logical index above INT32_MAX without allocating a multi-GiB array.
    backing = wp.full(1, 5.0, dtype=float, device=device)
    big = wp.array(ptr=backing.ptr, shape=(2**31 + 1,), strides=(0,), dtype=float, device=device)
    y = wp.empty(1, dtype=float, device=device)
    for x, expected in ((small, 6.0), (big, 10.0)):
        with test.subTest(size=x.size):
            wp.launch(_mixed_generic_large, dim=1, inputs=[x, y, 2], device=device)
            np.testing.assert_array_equal(y.numpy(), [expected])

    with test.assertRaisesRegex(RuntimeError, rf"argument 'y'.*{big.size}"):
        wp.launch(_mixed_generic_large, dim=1, inputs=[big, big, 2], device=device)


def test_launch_type_errors(test, device):
    out = wp.empty(2, dtype=wp.int64, device=device)
    two_d = wp.zeros((2, 2), dtype=float, device=device)
    with test.assertRaisesRegex(RuntimeError, "dimension"):
        wp.launch(_length_large_float, dim=1, inputs=[two_d], outputs=[out], device=device)

    data = wp.zeros(4, dtype=float, device=device)
    indices = wp.array([0, 1], dtype=int, device=device)
    with test.assertRaisesRegex(RuntimeError, "expects an array"):
        wp.launch(_length_large_float, dim=1, inputs=[wp.indexedarray(data, [indices])], outputs=[out], device=device)

    with test.assertRaisesRegex(RuntimeError, "dtype"):
        wp.launch(_length_large_float, dim=1, inputs=[indices], outputs=[out], device=device)

    with test.assertRaisesRegex(RuntimeError, "expects an array"):
        wp.launch(_length_large_float, dim=1, inputs=[np.zeros(4, dtype=np.float32)], outputs=[out], device=device)

    for stride in (2**31, -(2**31) - 1):
        x = wp.array(ptr=data.ptr, shape=(1,), strides=(stride,), dtype=float, device=device)
        with test.subTest(stride=stride), test.assertRaisesRegex(RuntimeError, "stride"):
            wp.launch(_length_large_float, dim=1, inputs=[x], outputs=[out], device=device)

    # gradients passed to an adjoint launch are checked the same way
    with test.assertRaisesRegex(RuntimeError, "adjoint argument 'x'.*dimension"):
        wp.launch(
            _length_large_float, dim=1, inputs=[data], outputs=[out], adj_inputs=[two_d], adjoint=True, device=device
        )


class _PlainSubclass(wp.array):
    pass


def test_launch_array_subclass(test, device):
    backing, big = _fake_large(device)
    lengths = wp.empty(2, dtype=wp.int64, device=device)
    for shape in (backing.shape, big.shape):
        with test.subTest(shape=shape):
            plain = _PlainSubclass(ptr=backing.ptr, shape=shape, dtype=wp.int8, device=device)
            wp.launch(_length_large, dim=1, inputs=[plain], outputs=[lengths], device=device)
            np.testing.assert_array_equal(lengths.numpy(), [shape[0], shape[0]])

            custom = _OwnDescriptorSubclass(ptr=backing.ptr, shape=shape, dtype=wp.int8, device=device)
            with test.assertRaisesRegex(RuntimeError, "custom descriptor"):
                wp.launch(_length_large, dim=1, inputs=[custom], outputs=[lengths], device=device)


def test_array_length_overloads(test, device):
    backing, big = _fake_large(device, n=2**31)
    out = wp.empty(2, dtype=wp.int64, device=device)
    limit32 = wp.array(ptr=backing.ptr, shape=(2**31 - 1,), dtype=wp.int8, device=device)
    for kernel, x in ((_length32, limit32), (_length_large, big)):
        wp.launch(kernel, dim=1, inputs=[x], outputs=[out], device=device)
        np.testing.assert_array_equal(out.numpy(), [x.size, x.size])

    with test.assertRaisesRegex(RuntimeError, r"argument 'x'.*2147483648"):
        wp.launch(_length32, dim=1, inputs=[big], outputs=[out], device=device)


# Kernel access to largearray. All of these use small real arrays.


@wp.kernel
def _rw(x: wp.largearray[float], y: wp.largearray[float]):
    i = wp.tid_linear()
    y[i] = 2.0 * x[i]
    y[i] += 1.0


@wp.kernel(module="unique")
def _rw_at(x: wp.largearray[float], y: wp.largearray[float], i: Any):
    y[i] = 2.0 * x[i]
    y[i] += 1.0


def test_read_write(test, device):
    x = wp.array(np.arange(8, dtype=np.float32), device=device)
    for step in (1, 2):
        with test.subTest(step=step):
            expected = np.zeros(8 * step)
            expected[::step] = 2.0 * np.arange(8) + 1.0
            y = wp.zeros(expected.size, dtype=float, device=device)
            wp.launch(_rw, dim=8, inputs=[x, y[::step]], device=device)
            np.testing.assert_array_equal(y.numpy(), expected)


def test_index_types(test, device):
    for dtype in (wp.int16, wp.int32, wp.uint32, wp.int64, wp.uint64):
        with test.subTest(dtype=dtype):
            x = wp.array([2.0, 3.0], dtype=float, device=device, requires_grad=True)
            y = wp.zeros_like(x)
            with wp.Tape() as tape:
                wp.launch(_rw_at, dim=1, inputs=[x, y, dtype(1)], device=device)
            tape.backward(grads={y: wp.ones_like(y)})
            np.testing.assert_array_equal(y.numpy(), [0.0, 7.0])
            np.testing.assert_array_equal(x.grad.numpy(), [0.0, 2.0])


def test_wide_negative_index(test, device):
    # With this logical length, 1 - 2**32 wraps to element 3. Narrowing it to int32
    # would select element 1. Both fit in the backing buffers in both passes.
    def large_view(backing):
        return wp.array(ptr=backing.ptr, shape=(2**32 + 2,), dtype=backing.dtype, device=device)

    x = wp.array([0.0, 2.0, 0.0, 5.0], dtype=float, device=device)
    y = wp.zeros_like(x)
    dx = wp.zeros_like(x)
    dy = wp.array([0.0, 0.0, 0.0, 1.0], dtype=float, device=device)
    inputs = [large_view(x), large_view(y), wp.int64(1 - 2**32)]
    wp.launch(_rw_at, dim=1, inputs=inputs, device=device)
    wp.launch(_rw_at, dim=1, inputs=inputs, adj_inputs=[large_view(dx), large_view(dy), 0], adjoint=True, device=device)
    np.testing.assert_array_equal(y.numpy(), [0.0, 0.0, 0.0, 11.0])
    np.testing.assert_array_equal(dx.numpy(), [0.0, 0.0, 0.0, 2.0])


@wp.kernel
def _negative(x: wp.largearray[float], out: wp.array[float]):
    out[0] = x[-1]
    out[1] = x[wp.int64(-2)]
    x[-1] = 42.0


def test_negative_index(test, device):
    x = wp.array(np.arange(8, dtype=np.float32), device=device)
    out = wp.zeros(2, dtype=float, device=device)
    wp.launch(_negative, dim=1, inputs=[x, out], device=device)
    np.testing.assert_array_equal(out.numpy(), [7.0, 6.0])
    result = x.numpy()
    test.assertEqual(result[7], 42.0)
    np.testing.assert_array_equal(result[0:7], np.arange(7))


@wp.kernel(module="unique", module_options={"mode": "debug"}, enable_backward=False)
def _debug_uint64_index(x: wp.largearray[wp.vec2], out: wp.array[wp.vec2], i: wp.uint64, operation: int):
    if operation == 0:
        out[0] = x[i]
    elif operation == 1:
        x[i] = wp.vec2(1.0)
    elif operation == 2:
        wp.atomic_add(x, i, wp.vec2(1.0))
    else:
        x[i].x += 1.0


@wp.kernel(module="unique")
def _lit_atomic(x: wp.largearray[float]):
    wp.atomic_add(x, 2147483652, 1.0)


@wp.kernel(module="unique")
def _lit_negative(x: wp.largearray[float], out: wp.array[float]):
    out[0] = x[-2147483652]


@wp.kernel(module="unique")
def _lit_component(x: wp.largearray[wp.vec2], v: float):
    x[2147483652][1] += v


def test_large_literal_index_rejected(test, device):
    x = wp.zeros(8, dtype=float, device=device)
    out = wp.zeros(1, dtype=float, device=device)
    xv = wp.zeros(8, dtype=wp.vec2, device=device)
    message = r"2147483652.*32-bit"
    cases = (
        (_lit_atomic, [x]),
        (_lit_negative, [x, out]),
        (_lit_component, [xv, 1.0]),
    )
    for kernel, inputs in cases:
        with test.subTest(kernel=kernel.key):
            with test.assertRaisesRegex(wp.WarpCodegenError, message):
                wp.launch(kernel, dim=1, inputs=inputs, device=device)


@wp.kernel(module="unique")
def _len_into_int32(x: wp.largearray[float], out: wp.array[wp.int32]):
    n = wp.int32(0)
    n = len(x)
    out[0] = n


@wp.kernel(module="unique")
def _shape_const_index(x: wp.largearray[float], out: wp.array[wp.int64]):
    out[0] = x.shape[1]


@wp.kernel(module="unique")
def _shape_var_index(x: wp.largearray[float], d: int, out: wp.array[wp.int64]):
    out[0] = x.shape[d]


def test_shape_type_errors(test, device):
    x = wp.zeros(5, dtype=float, device=device)
    out = wp.zeros(2, dtype=wp.int64, device=device)

    # len() of a largearray is int64, so it does not fit a variable declared int32
    with test.assertRaisesRegex(wp.WarpCodegenTypeError, r"int32.*int64"):
        wp.launch(_len_into_int32, dim=1, inputs=[x, wp.zeros(1, dtype=wp.int32, device=device)], device=device)

    # a largearray shape has one dimension, so any index other than the constant 0 is rejected
    with test.assertRaisesRegex(wp.WarpCodegenError, r"shape.*constant 0"):
        wp.launch(_shape_const_index, dim=1, inputs=[x, out], device=device)
    with test.assertRaisesRegex(wp.WarpCodegenError, r"shape.*constant 0"):
        wp.launch(_shape_var_index, dim=1, inputs=[x, 0, out], device=device)


@wp.kernel(module="unique")
def _atomic_reduce(
    floats: wp.array[float],
    ints: wp.array[wp.int32],
    float_results: wp.largearray[float],
    int_results: wp.largearray[wp.int32],
):
    i = wp.tid()
    f = floats[i]
    x = ints[i]
    wp.atomic_add(float_results, 0, f)
    wp.atomic_sub(float_results, 1, f)
    wp.atomic_min(float_results, 2, f)
    wp.atomic_max(float_results, 3, f)
    wp.atomic_and(int_results, 0, x)
    wp.atomic_or(int_results, 1, x)
    wp.atomic_xor(int_results, 2, x)


@wp.kernel
def _atomic_swap(acc: wp.largearray[float], out: wp.array[float]):
    out[0] = wp.atomic_cas(acc, 0, 1.0, 5.0)
    out[1] = wp.atomic_cas(acc, 0, 1.0, 9.0)
    out[2] = wp.atomic_exch(acc, 1, 3.0)
    out[3] = wp.atomic_exch(acc, 1, 4.0)


def test_atomics(test, device):
    floats = wp.array([-20.0, 3.0, 15.0, 9.0], dtype=float, device=device)
    ints = wp.array([3, 7, 13, 11], dtype=wp.int32, device=device)
    float_results = wp.array([0.0, 0.0, 1000.0, -1000.0], dtype=float, device=device)
    int_results = wp.array([-1, 0, 0], dtype=wp.int32, device=device)
    wp.launch(
        _atomic_reduce, dim=floats.size, inputs=[floats, ints], outputs=[float_results, int_results], device=device
    )
    np.testing.assert_array_equal(float_results.numpy(), [7.0, -7.0, -20.0, 15.0])
    np.testing.assert_array_equal(int_results.numpy(), [1, 15, 2])

    acc = wp.ones(2, dtype=float, device=device)
    out = wp.empty(4, dtype=float, device=device)
    wp.launch(_atomic_swap, dim=1, inputs=[acc], outputs=[out], device=device)
    np.testing.assert_array_equal(out.numpy(), [1.0, 5.0, 1.0, 3.0])
    np.testing.assert_array_equal(acc.numpy(), [5.0, 4.0])


@wp.struct
class _Elem:
    a: float
    b: wp.int32


@wp.kernel
def _copy_large(x: Any, y: Any):
    i = wp.tid_linear()
    y[i] = x[i]


@wp.kernel
def _fill_elem(x: wp.array[_Elem]):
    i = wp.tid()
    e = _Elem()
    e.a = float(i) + 0.5
    e.b = i * 3
    x[i] = e


_COPY_OVERLOADS = tuple(
    (dtype, shape, wp.overload(_copy_large, {"x": wp.largearray[dtype], "y": wp.largearray[dtype]}))
    for dtype, shape in ((wp.vec3, (3,)), (wp.mat22, (2, 2)), (wp.int8, ()), (wp.float64, ()), (_Elem, ()))
)


def test_dtypes(test, device):
    n = 6
    for dtype, element_shape, kernel in _COPY_OVERLOADS:
        with test.subTest(dtype=dtype):
            if dtype is _Elem:
                x = wp.zeros(n, dtype=_Elem, device=device)
                wp.launch(_fill_elem, dim=n, inputs=[x], device=device)
            else:
                shape = (n, *element_shape)
                values = np.arange(np.prod(shape)).reshape(shape)
                x = wp.array(values, dtype=dtype, device=device)
            y = wp.zeros(n, dtype=dtype, device=device)
            wp.launch(kernel, dim=n, inputs=[x, y], device=device)
            np.testing.assert_array_equal(y.numpy(), x.numpy())


@wp.func
def _read_large(a: wp.largearray[float], i: wp.int64) -> float:
    return a[i]


@wp.func
def _read32(a: wp.array[float], i: int) -> float:
    return a[i]


@wp.kernel(module="unique")
def _call_read_large_with_array(x: wp.array[float], out: wp.array[float]):
    out[0] = _read_large(x, wp.int64(0))


@wp.kernel(module="unique")
def _call_read32_with_largearray(x: wp.largearray[float], out: wp.array[float]):
    out[0] = _read32(x, 0)


def test_closed_type(test, device):
    x = wp.zeros(4, dtype=float, device=device)
    out = wp.zeros(1, dtype=float, device=device)
    for kernel in (_call_read_large_with_array, _call_read32_with_largearray):
        with test.subTest(kernel=kernel.key), test.assertRaisesRegex(wp.WarpCodegenError, "(?i)largearray"):
            wp.launch(kernel, dim=1, inputs=[x, out], device=device)


@wp.kernel(module="unique")
def _slice_large(x: wp.largearray[float], out: wp.array[float]):
    v = x[0:2]
    out[0] = v[0]


@wp.func
def _take_one(value: float) -> float:
    return value


@wp.kernel(module="unique")
def _starred_slice_large(x: wp.largearray[float], out: wp.array[float]):
    out[0] = _take_one(*x[4294967297:4294967298])


@wp.kernel(module="unique")
def _lower_bound_large(x: wp.largearray[float], out: wp.array[int]):
    out[0] = wp.lower_bound(x, 1.0)


@wp.func(module="unique")
def _return_largearray(x: wp.largearray[float]) -> wp.array[float]:
    return x


@wp.kernel(module="unique")
def _call_return_largearray(x: wp.largearray[float]):
    _return_largearray(x)


def test_return_type_mismatch(test, device):
    # The return-type error names the type the code returns, so wp.largearray needs a printable name.
    x = wp.zeros(4, dtype=float, device=device)
    with test.assertRaisesRegex(wp.WarpCodegenError, r"(?i)return.*largearray"):
        wp.launch(_call_return_largearray, dim=1, inputs=[x], device=device)


def test_unsupported(test, device):
    x = wp.zeros(4, dtype=float, device=device)
    for kernel in (_slice_large, _starred_slice_large):
        with (
            test.subTest(kernel=kernel.key),
            test.assertRaisesRegex(wp.WarpCodegenError, r"wp\.largearray does not support slicing or views\."),
        ):
            wp.launch(kernel, dim=1, inputs=[x, wp.zeros(1, dtype=float, device=device)], device=device)
    with test.assertRaisesRegex(wp.WarpCodegenError, r"lower_bound.*does not support wp\.largearray"):
        wp.launch(_lower_bound_large, dim=1, inputs=[x, wp.zeros(1, dtype=int, device=device)], device=device)

    class _S:
        a: wp.largearray[float]

    with test.assertRaisesRegex(TypeError, r"wp\.largearray is not supported in structs\."):
        wp.struct(_S)


@wp.kernel
def _null_check_k(x: wp.largearray[float], y: wp.largearray[float], out: wp.array[wp.int32]):
    value = 0
    if x:
        value = int(x[0])
    out[0] = value
    if not x:
        out[1] = 1
    if x and y:
        out[2] = 1
    if x or y:
        out[3] = 1
    out[4] = int(x[0]) if x else 0
    while y:
        out[5] = 1
        break


def test_null_check(test, device):
    a = wp.ones(2, dtype=float, device=device)
    b = wp.zeros(2, dtype=float, device=device)
    expected = {
        (False, False): [0, 1, 0, 0, 0, 0],
        (True, False): [1, 0, 0, 1, 1, 0],
        (False, True): [0, 1, 0, 1, 0, 1],
        (True, True): [1, 0, 1, 1, 1, 1],
    }
    for (has_x, has_y), want in expected.items():
        with test.subTest(x=has_x, y=has_y):
            out = wp.zeros(6, dtype=wp.int32, device=device)
            wp.launch(_null_check_k, dim=1, inputs=[a if has_x else None, b if has_y else None, out], device=device)
            np.testing.assert_array_equal(out.numpy(), want)


@wp.func
def _write_bool_operand(x: wp.largearray[float], y: wp.largearray[float], i: int, result: bool) -> bool:
    y[i] = 2.0 * x[i]
    return result


@wp.kernel
def _bool_operands(x: wp.largearray[float], missing: wp.largearray[float], y: wp.largearray[float]):
    ran_and = x and _write_bool_operand(x, y, 0, True) and _write_bool_operand(x, y, 1, False)
    ran_and = ran_and and _write_bool_operand(x, y, 2, True)
    ran_or = missing or _write_bool_operand(x, y, 3, False) or _write_bool_operand(x, y, 4, True)
    ran_or = ran_or or _write_bool_operand(x, y, 5, False)


def test_grad_bool_operands(test, device):
    x = wp.ones(6, dtype=float, device=device, requires_grad=True)
    y = wp.zeros_like(x, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_bool_operands, dim=1, inputs=[x, None], outputs=[y], device=device)
    tape.backward(grads={y: wp.ones_like(y)})
    np.testing.assert_array_equal(y.numpy(), [2.0, 2.0, 0.0, 2.0, 2.0, 0.0])
    np.testing.assert_array_equal(x.grad.numpy(), [2.0, 2.0, 0.0, 2.0, 2.0, 0.0])


def _square_sum(x: wp.largearray[float], loss: wp.array[float]):
    v = _read_large(x, wp.tid_linear())
    loss[0] += v * v


def _scale(x: wp.largearray[float], y: wp.largearray[float]):
    i = wp.tid_linear()
    y[i] = 3.0 * x[i]


_grad_read_k = wp.kernel(_square_sum)
_grad_write_k = wp.kernel(_scale)


@wp.kernel
def _grad_atomic_k(x: wp.largearray[float], y: wp.largearray[float]):
    i = wp.tid()
    wp.atomic_add(y, wp.int64(0), x[i])


@wp.kernel
def _grad_shape_k(x: wp.largearray[float], loss: wp.array[float]):
    i = wp.tid()
    # A negative index wraps by the length of the gradient array too. The length is read after
    # the element, so its reverse statement runs before the element's adjoint.
    v = x[i - 4]
    n = x.shape[0]
    m = len(x)
    loss[0] += v * v * float(n) + float(m)


@wp.kernel
def _grad_vec_k(x: wp.largearray[wp.vec3], y: wp.largearray[wp.vec3]):
    i = wp.tid()
    y[i] = 2.0 * x[i]
    # composite slot updates: atomic add, atomic subtract, and store
    y[i][1] += x[i][0]
    y[i][0] -= x[i][1]
    y[i].z = 4.0 * x[i][2]


_X_NP = np.arange(8, dtype=np.float32) - 3.0


def _loss_grad(kernel, x, device):
    """Launch ``kernel(x, loss)`` on a tape, run it backward from ``loss``, and return the tape."""
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(kernel, dim=x.shape[0], inputs=[x, loss], device=device)
    tape.backward(loss)
    return tape


def test_grad_read_and_replace(test, device):
    x = wp.array(_X_NP, device=device, requires_grad=True)
    tape = _loss_grad(_grad_read_k, x, device)
    old_grad = x.grad
    np.testing.assert_allclose(old_grad.numpy(), 2.0 * _X_NP)

    x.grad = wp.zeros_like(x)
    tape.backward()
    np.testing.assert_allclose(x.grad.numpy(), 2.0 * _X_NP)
    np.testing.assert_allclose(old_grad.numpy(), 2.0 * _X_NP)

    tape.zero()
    np.testing.assert_array_equal(x.grad.numpy(), np.zeros(x.size))


def test_grad_write(test, device):
    x = wp.array(_X_NP, device=device, requires_grad=True)
    y = wp.zeros_like(x, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_grad_write_k, dim=x.size, inputs=[x], outputs=[y], device=device)
    tape.backward(grads={y: wp.ones_like(y)})
    np.testing.assert_allclose(y.numpy(), 3.0 * _X_NP)
    np.testing.assert_allclose(x.grad.numpy(), np.full(8, 3.0))


def test_grad_atomic_add(test, device):
    x = wp.array(_X_NP, device=device, requires_grad=True)
    y = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(_grad_atomic_k, dim=8, inputs=[x, y], device=device)
    tape.backward(grads={y: wp.ones(1, dtype=float, device=device)})
    np.testing.assert_allclose(y.numpy(), [_X_NP.sum()])
    np.testing.assert_allclose(x.grad.numpy(), np.ones(8))


def test_grad_shape(test, device):
    # The gradient array is a view into a zeroed guard buffer, so a gradient written below
    # index 0 lands in the guard instead of outside the allocation.
    x = wp.array(_X_NP, device=device, requires_grad=True)
    guard = wp.zeros(16, dtype=float, device=device)
    x.grad = guard[8:]
    _loss_grad(_grad_shape_k, x, device)
    np.testing.assert_array_equal(guard.numpy()[:8], np.zeros(8))
    np.testing.assert_allclose(x.grad.numpy(), 2.0 * 8.0 * _X_NP)


def test_grad_composite(test, device):
    x = wp.array(np.arange(12, dtype=np.float32).reshape(4, 3), dtype=wp.vec3, device=device, requires_grad=True)
    y = wp.zeros_like(x, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_grad_vec_k, dim=x.size, inputs=[x], outputs=[y], device=device)
    tape.backward(grads={y: wp.full(y.size, wp.vec3(1.0, 2.0, 3.0), device=device)})
    # loss = y . (1, 2, 3) with y = (2 x0 - x1, 2 x1 + x0, 4 x2)
    np.testing.assert_allclose(x.grad.numpy(), np.tile([4.0, 3.0, 12.0], (4, 1)))


# ---------------------------------------------------------------------------------------------
# Interactions with other Warp features.

_R2R = {"deterministic": wp.DeterministicMode.RUN_TO_RUN}


@wp.kernel(module="unique", module_options=_R2R)
def _det_read_grad_large(x: wp.largearray[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = x[i]


def _det_read_large_struct(x: wp.largearray[_Elem], out: wp.array[float]):
    out[wp.tid()] = x[0].a


@wp.kernel(module="unique", module_options=_R2R)
def _det_counter_large(counter: wp.largearray[wp.int32], out: wp.array[wp.int32]):
    i = wp.tid()
    slot = wp.atomic_add(counter, 0, 1)
    out[slot] = i


@wp.func
def _det_bad_index_atomic_large(a: wp.largearray[wp.int32]):
    # Narrowing this literal to int32 would silently update element 1.
    wp.atomic_add(a, 4294967297, 1)


@wp.kernel(module="unique", module_options=_R2R)
def _det_bad_index_atomic_large_kernel(a: wp.largearray[wp.int32]):
    _det_bad_index_atomic_large(a)


@wp.func
def _det_discarded_atomic_large(a: wp.largearray[wp.int32]):
    wp.atomic_add(a, 0, 1)


@wp.kernel(module="unique", module_options=_R2R)
def _det_discarded_atomic_large_kernel(a: wp.largearray[wp.int32]):
    _det_discarded_atomic_large(a)


@wp.kernel(module="unique", module_options=_R2R)
def _det_bitwise_atomic_large(a: wp.largearray[wp.int32]):
    wp.atomic_or(a, 0, 1)


@wp.kernel(module="unique", module_options=_R2R)
def _det_slot_atomic_large(a: wp.largearray[wp.vec2i]):
    a[0][1] += 1


@wp.kernel(module="unique", module_options={**_R2R, "enable_backward": False})
def _det_store_large(x: wp.largearray[float], y: wp.largearray[float], total: wp.array[float]):
    i = wp.tid_linear()
    y[i] = 2.0 * x[i]
    wp.atomic_add(total, 0, x[i])


def test_deterministic(test, device):
    x = wp.zeros(4, dtype=float, device=device, requires_grad=True)
    with test.assertRaisesRegex(wp.WarpDeterminismError, r"gradient.*enable_backward=False"):
        wp.launch(_det_read_grad_large, dim=4, inputs=[x, wp.zeros(4, dtype=float, device=device)], device=device)

    with test.assertRaisesRegex(wp.WarpDeterminismError, "largearray"):
        counter = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(
            _det_counter_large, dim=4, inputs=[counter, wp.zeros(4, dtype=wp.int32, device=device)], device=device
        )

    # Reads and plain stores need no deferred update, and still work.
    x = wp.array(_X_NP, device=device)
    y = wp.zeros_like(x)
    total = wp.zeros(1, dtype=float, device=device)
    wp.launch(_det_store_large, dim=8, inputs=[x, y, total], device=device)
    np.testing.assert_allclose(y.numpy(), 2.0 * _X_NP)
    np.testing.assert_allclose(total.numpy(), [_X_NP.sum()])


def test_deterministic_struct_grad(test, device):
    """Reject struct gradient accumulation while allowing forward-only reads."""
    elem = _Elem()
    elem.a = 2.5
    x = wp.array([elem], dtype=_Elem, device=device, requires_grad=True)
    pattern = r"largearray.*gradient"

    for mode in (wp.DeterministicMode.RUN_TO_RUN, wp.DeterministicMode.GPU_TO_GPU):
        out = wp.zeros(4, dtype=float, device=device, requires_grad=True)
        options = {"deterministic": mode}
        with test.subTest(mode=mode.name, enable_backward=True):
            kernel = wp.kernel(_det_read_large_struct, module="unique", module_options=options, enable_backward=True)
            with test.assertRaisesRegex(wp.WarpDeterminismError, pattern):
                wp.launch(kernel, dim=4, inputs=[x], outputs=[out], device=device)

        with test.subTest(mode=mode.name, enable_backward=False):
            kernel = wp.kernel(_det_read_large_struct, module="unique", module_options=options, enable_backward=False)
            wp.launch(kernel, dim=4, inputs=[x], outputs=[out], device=device)
            np.testing.assert_array_equal(out.numpy(), [2.5, 2.5, 2.5, 2.5])


def test_deterministic_atomic_literal(test, device):
    a = wp.zeros(2, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(wp.WarpCodegenError, r"4294967297.*32-bit"):
        wp.launch(_det_bad_index_atomic_large_kernel, dim=1, inputs=[a], device=device)


def test_deterministic_atomic_fallbacks(test, device):
    a = wp.zeros(1, dtype=wp.int32, device=device)
    vecs = wp.zeros(1, dtype=wp.vec2i, device=device)
    for kernel, arg, operation in (
        (_det_discarded_atomic_large_kernel, a, "atomic_add"),
        (_det_bitwise_atomic_large, a, "atomic_or"),
        (_det_slot_atomic_large, vecs, "atomic_add"),
    ):
        with (
            test.subTest(kernel=kernel.key),
            test.assertRaisesRegex(wp.WarpDeterminismError, rf"largearray.*{operation}"),
        ):
            wp.launch(kernel, dim=1, inputs=[arg], device=device)


_JET = wp.JetSpace(2, width=1)


@wp.kernel
def _jet_k(a: wp.largearray[float], b: wp.largearray[float], out: wp.largearray[float]):
    i = wp.tid()
    u, v = _JET.directional(a[i], b[i], 1.0, 0.0)
    out[i] = (wp.sin(u * v) + u * u).grad[0]


def test_jets(test, device):
    # Forward-mode jet derivative d/da, then reverse mode over it for d2/da2.
    a_np = np.array([0.7, -0.2, 0.4], dtype=np.float32)
    b_np = np.array([-0.4, 0.9, 1.5], dtype=np.float32)
    a = wp.array(a_np, device=device, requires_grad=True)
    b = wp.array(b_np, device=device, requires_grad=True)
    out = wp.zeros_like(a)
    with wp.Tape() as tape:
        wp.launch(_jet_k, dim=a.size, inputs=[a, b], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    np.testing.assert_allclose(out.numpy(), b_np * np.cos(a_np * b_np) + 2.0 * a_np, rtol=1e-5)
    np.testing.assert_allclose(a.grad.numpy(), -(b_np**2) * np.sin(a_np * b_np) + 2.0, rtol=1e-5)


def test_graph_capture(test, device):
    x = wp.array(_X_NP, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        tape = wp.Tape()
        with tape:
            wp.launch(_grad_read_k, dim=8, inputs=[x, loss], device=device)
        tape.backward(loss)

    for replay in range(1, 3):
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(loss.numpy(), [replay * np.sum(_X_NP**2)])
        np.testing.assert_allclose(x.grad.numpy(), replay * 2.0 * _X_NP)


def test_apic_rejected(test, device):
    # CPU graphs always record through APIC; CUDA records through it with apic=True.
    x = wp.array(_X_NP, device=device)
    y = wp.zeros_like(x)
    wp.launch(_grad_write_k, dim=8, inputs=[x, y], device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False):
        with test.assertRaisesRegex(NotImplementedError, r"APIC capture does not yet support wp\.largearray"):
            wp.launch(_grad_write_k, dim=8, inputs=[x, y], device=device)
    wp.synchronize_device(device)


def test_verify_autograd_array_access(test, device):
    with patch.object(wp.config, "verify_autograd_array_access", True):
        scale = wp.kernel(_scale, module="unique")
        a = wp.array(_X_NP, device=device, requires_grad=True)
        b = wp.zeros_like(a)
        c = wp.zeros_like(a)
        with contextlib.redirect_stderr(io.StringIO()) as warnings, wp.Tape():
            wp.launch(scale, dim=a.size, inputs=[a], outputs=[b], device=device)
            wp.launch(scale, dim=a.size, inputs=[c], outputs=[a], device=device)
        test.assertRegex(warnings.getvalue(), r"written to.*already been read")


def test_llvm_cuda(test, device):
    with patch.object(wp.config, "llvm_cuda", True):
        square_sum = wp.kernel(_square_sum, module="unique")
        x = wp.array(_X_NP, device=device, requires_grad=True)
        _loss_grad(square_sum, x, device)
        np.testing.assert_allclose(x.grad.numpy(), 2.0 * _X_NP)


def test_record_cmd(test, device):
    x = wp.array(_X_NP, device=device)
    y = wp.zeros_like(x)
    cmd = wp.launch(_grad_write_k, dim=8, inputs=[x, y], device=device, record_cmd=True)
    cmd.launch()
    np.testing.assert_allclose(y.numpy(), 3.0 * _X_NP)

    # swap an array and shrink the launch
    y2 = wp.zeros_like(x)
    cmd.set_param_at_index(1, y2)
    cmd.set_dim(4)
    cmd.launch()
    np.testing.assert_allclose(y2.numpy(), np.concatenate((3.0 * _X_NP[:4], np.zeros(4))))

    with test.assertRaisesRegex(RuntimeError, "dimension"):
        cmd.set_param_at_index(0, wp.zeros((2, 4), dtype=float, device=device))

    # adjoint parameters go through the same 64-bit packing
    x_grad = wp.zeros_like(x)
    adj = wp.launch(
        _grad_write_k,
        dim=8,
        inputs=[x, y],
        adj_inputs=[x_grad, wp.ones_like(y)],
        device=device,
        adjoint=True,
        record_cmd=True,
    )
    x_grad2 = wp.zeros_like(x)
    adj.set_param_at_index(0, x_grad2, adjoint=True)
    adj.launch()
    np.testing.assert_allclose(x_grad2.numpy(), np.full(8, 3.0))
    np.testing.assert_array_equal(x_grad.numpy(), np.zeros(8))

    _backing, big = _fake_large(device, dtype=wp.float32)
    lengths = wp.empty(2, dtype=wp.int64, device=device)
    length_cmd = wp.launch(_length_large_float, dim=1, inputs=[x], outputs=[lengths], device=device, record_cmd=True)
    length_cmd.set_param_at_index(0, big)
    length_cmd.launch()
    np.testing.assert_array_equal(lengths.numpy(), [big.size, big.size])


@wp.kernel
def _mixed_contiguous(a: wp.array[float], x: wp.largearray[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] * x[i]


def _check_cpu_linear_contiguous_mixed(test):
    device = "cpu"
    # The kernel is eligible for the CPU loop specialized for contiguous wp.array arguments; the
    # strided wp.largearray argument must keep its runtime stride in both passes.
    a = wp.array(np.arange(8, dtype=np.float32) + 1.0, device=device, requires_grad=True)
    x_base = wp.array(np.arange(16, dtype=np.float32), device=device)
    x = x_base[::2]
    x_grad_base = wp.zeros(16, dtype=float, device=device)
    x.grad = x_grad_base[::2]
    out = wp.zeros(8, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(_mixed_contiguous, dim=8, inputs=[a, x, out], device=device)
    tape.backward(grads={out: wp.ones_like(out)})
    np.testing.assert_allclose(out.numpy(), a.numpy() * 2.0 * np.arange(8))
    np.testing.assert_allclose(a.grad.numpy(), 2.0 * np.arange(8))
    np.testing.assert_allclose(x_grad_base.numpy()[::2], a.numpy())
    np.testing.assert_array_equal(x_grad_base.numpy()[1::2], np.zeros(8))


devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()


class TestLargeArray(unittest.TestCase):
    def test_verify_fp_store_over_nonfinite(self):
        result = run_python_subprocess(
            """
import numpy as np
import warp as wp
from warp.tests.test_largearray import _debug_uint64_index

wp.config.verify_fp = True
x = wp.full(1, wp.vec2(float("nan"), float("inf")), device="cpu")
out = wp.zeros(1, dtype=wp.vec2, device="cpu")
wp.launch(_debug_uint64_index, 1, inputs=[x, out, wp.uint64(0), 1], device="cpu")
np.testing.assert_array_equal(x.numpy(), [[1.0, 1.0]])
""",
            hide_gpu=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_debug_unsigned_index_out_of_bounds(self):
        """A large unsigned index trips the bounds assertion before it can wrap."""
        for operation, name in enumerate(("read", "store", "atomic", "slot atomic")):
            with self.subTest(operation=name):
                result = run_python_subprocess(
                    """
import sys
import warp as wp
from warp.tests.test_largearray import _debug_uint64_index

x = wp.zeros(3, dtype=wp.vec2, device="cpu")
out = wp.zeros(1, dtype=wp.vec2, device="cpu")
wp.launch(_debug_uint64_index, 1, inputs=[x, out, wp.uint64(2**32 + 1), int(sys.argv[1])], device="cpu")
""",
                    str(operation),
                    hide_gpu=True,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("Assertion failed", result.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Requires sparse file-backed mappings")
    def test_native_wide_element_offsets(self):
        # Map both possible offsets so an index narrowed to int32 reads a different, valid page.
        stride = 2**30
        with tempfile.TemporaryFile() as file:
            file.truncate(16 * stride + 4)
            with mmap.mmap(file.fileno(), 0) as mapping:
                values = np.ndarray((9,), np.float32, mapping, offset=8 * stride, strides=(stride,))
                values[:] = np.arange(1, 10, dtype=np.float32)
                x = wp.array(values, dtype=float, device="cpu", copy=False)
                out = wp.empty(9, dtype=float, device="cpu")
                wp.utils.array_scan(x, out)
                np.testing.assert_array_equal(out.numpy(), np.cumsum(values))
                self.assertEqual(wp.utils.array_sum(x), 45.0)
                self.assertEqual(wp.utils.array_inner(x, x), 285.0)

    def test_numpy_descriptor_stride(self):
        x = np.lib.stride_tricks.as_strided(np.zeros(1, dtype=np.int8), shape=(2,), strides=(2**32,))
        out = wp.empty(2, dtype=wp.int64, device="cpu")
        with self.assertRaisesRegex(ValueError, "stride.*4294967296"):
            wp.launch(_length32, dim=1, inputs=[x, out], device="cpu")

    def test_allocation_capacity_overflow(self):
        size_t_range = ctypes.c_size_t(-1).value + 1
        for strides, byte_step in ((None, 4), ((8,), 8), ((np.int64(8),), 8)):
            with self.subTest(strides=strides):
                with self.assertRaisesRegex(ValueError, "allocation size.*size_t"):
                    wp.empty((size_t_range // byte_step + 1,), dtype=wp.int32, strides=strides, device="cpu")

    def test_annotation(self):
        self.assertEqual(wp.largearray[float].ndim, 1)
        self.assertEqual(wp.largearray[float].dtype, wp.float32)
        with self.assertRaises(TypeError):
            wp.largearray[float, 2]
        for kwargs in ({"shape": 4, "dtype": float}, {"dtype": float}, {"dtype": Any}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                wp.largearray(**kwargs)

    def test_array_struct_field_abi(self):
        """Keep the exported NumPy dtype for an existing array field the same size."""
        self.assertEqual(np.dtype(_HasArray.numpy_dtype())["a"].itemsize, 56)

    def test_cpu_blocks(self):
        device = "cpu"
        # Seven elements exercise a full block of four and a partial block.
        values = _X_NP[:7]
        x = wp.array(values, device=device, requires_grad=True)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with patch.object(wp.config, "enable_cpu_blocks", True):
            with wp.Tape() as tape:
                wp.launch(_grad_read_k, dim=x.size, inputs=[x], outputs=[loss], device=device, block_dim=4)
            tape.backward(loss)
        np.testing.assert_allclose(loss.numpy(), [np.sum(values**2)])
        np.testing.assert_allclose(x.grad.numpy(), 2.0 * values)

    def test_cpu_linear_contiguous_mixed(self):
        _check_cpu_linear_contiguous_mixed(self)

    def test_cpu_linear_contiguous_largearray(self):
        device = "cpu"
        for step, grad_step in ((1, 1), (2, 2), (1, 2)):
            with self.subTest(step=step, grad_step=grad_step):
                values = np.arange(4 * step, dtype=np.float32)
                x = wp.array(values, device=device)[::step]
                y = wp.empty(4, dtype=float, device=device)
                grad = wp.zeros(4 * grad_step, dtype=float, device=device)
                wp.launch(_grad_write_k, dim=4, inputs=[x], outputs=[y], device=device, block_dim=1)
                np.testing.assert_array_equal(y.numpy(), 3.0 * values[::step])
                wp.launch(
                    _grad_write_k,
                    dim=4,
                    inputs=[x],
                    outputs=[y],
                    adj_inputs=[grad[::grad_step]],
                    adj_outputs=[wp.ones_like(y)],
                    adjoint=True,
                    device=device,
                    block_dim=1,
                )
                expected_grad = np.zeros(grad.size, dtype=np.float32)
                expected_grad[::grad_step] = 3.0
                np.testing.assert_array_equal(grad.numpy(), expected_grad)

    def test_large_rejected_by_graph_coloring(self):
        _backing, big = _fake_large("cpu", dtype=wp.int32)
        edges = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        with self.assertRaisesRegex(ValueError, str(big.size)):
            wp.utils.graph_coloring_assign(edges, big)
        with self.assertRaisesRegex(ValueError, str(big.size)):
            wp.utils.graph_coloring_balance(edges, big, 2, 1.1)


class TestLargeArrayAtomics(unittest.TestCase):
    """Atomic coverage that requires CUDA bitwise intrinsics."""


add_function_test(TestLargeArrayAtomics, test_atomics.__name__, test_atomics, devices=devices)


for test_func in (
    test_large_overriding_subclass_rejected,
    test_large_rejected_by_32bit_paths,
    test_large_rejected_elsewhere,
    test_large_rejected_by_volume,
    test_large_rejected_by_mesh_and_hash_grid,
    test_large_noncontiguous_copy_rejected,
    test_large_zero_stride_gradient,
    test_large_copy_on_tape_rejected,
    test_large_rejected_by_texture,
    test_native_count_bounds,
    test_bounded_large_utilities,
    test_ordinary_descriptor_stride,
    test_launch_generic_large,
    test_launch_mixed_signature,
    test_launch_type_errors,
    test_launch_array_subclass,
    test_array_length_overloads,
    test_read_write,
    test_index_types,
    test_wide_negative_index,
    test_negative_index,
    test_shape_type_errors,
    test_large_literal_index_rejected,
    test_dtypes,
    test_closed_type,
    test_unsupported,
    test_return_type_mismatch,
    test_null_check,
    test_grad_bool_operands,
    test_grad_read_and_replace,
    test_grad_write,
    test_grad_atomic_add,
    test_grad_shape,
    test_grad_composite,
    test_deterministic,
    test_deterministic_struct_grad,
    test_deterministic_atomic_literal,
    test_deterministic_atomic_fallbacks,
    test_jets,
    test_apic_rejected,
    test_verify_autograd_array_access,
    test_record_cmd,
):
    add_function_test(TestLargeArray, test_func.__name__, test_func, devices=devices)

for test_func in (test_graph_capture, test_llvm_cuda):
    add_function_test(TestLargeArray, test_func.__name__, test_func, devices=cuda_devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
