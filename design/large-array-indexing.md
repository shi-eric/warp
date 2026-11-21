# 64-bit Indexing for Large 1-D Arrays

**Status**: Implemented

**Issue**: [GH-1673](https://github.com/NVIDIA/warp/issues/1673)

## Motivation

HPC users want to work with 1-D Warp arrays that hold more than 2³¹ − 1 elements: allocate them, fill and copy them, exchange them with NumPy and DLPack consumers, launch a kernel over every element, and read, write, and differentiate through them inside kernels.

[GH-1673](https://github.com/NVIDIA/warp/issues/1673) reports a 1-D `wp.array` allocation of 2,291,155,456 elements failing in `check_array_shape` on a GPU with free memory, from a FEM solver whose CSR matrices reach 1.6 to 2.3 billion nonzeros. It asks for either 64-bit shapes in `array_t` or a documented large-array API, 1-D contiguous first, with DLPack export of the whole buffer; this design takes the second route.

Before this work, Warp could not do this:

- The native array descriptor `array_t` (`warp/native/array.h`, mirrored by `array_t` in `warp/_src/types.py`) stores `shape` and `strides` as `int32[4]`. `check_array_shape()` rejected any dimension of 2³¹ or more.
- Kernel indexing functions (`index()`, `adj_index()`, `adj_address()`, atomics) take `int` indices.
- `wp.tid()` returns `int`. A kernel that uses it cannot be launched with an extent above 2³¹ (`_TID_MAX_EXTENT` in `warp/_src/codegen.py`).

Two things were already 64-bit and made the feature cheap to add: the per-access byte-offset arithmetic (`byte_offset()` multiplies by a `size_t` stride), and the linear launch index (`launch_bounds_t::size`, the CUDA `_idx`, and the CPU `task_index` are all `size_t`).

The overriding constraint is that users who do not need large arrays must pay nothing. `array_t` is shared by every kernel, by structs that contain arrays, by NumPy structured dtypes, and by the precompiled native library. Widening it would grow every descriptor and change an ABI that existing code depends on. The feature is therefore opt-in, and the opt-in is visible in the type system so that a mismatch is an error and never a silent truncation.

## Requirements

| ID | Requirement | Priority |
| --- | --- | --- |
| R1 | A one-dimensional `wp.array` can have up to 2⁶³ − 1 elements. Users create it with the ordinary array constructors. | Must |
| R2 | A kernel parameter annotated `wp.largearray[dtype]` accepts a one-dimensional `wp.array` of any supported length and the declared dtype. | Must |
| R2a | A `wp.func` parameter annotated `wp.largearray[dtype]` accepts a `largearray` variable of that type. | Must |
| R3 | Kernel reads and writes accept integer indices and widen them to `int64` for address computation. Negative indices wrap by the array length. See [Code generation](#code-generation) for the literal-index limitation. | Must |
| R4 | Atomic built-ins work on `largearray` with 64-bit indices. | Must |
| R5 | `len(x)` on a `largearray` returns `int64`. | Must |
| R6 | `x.shape[0]` on a `largearray` returns `int64`. | Should |
| R7 | `wp.tid_linear()` returns the row-major launch index as `int64`. | Must |
| R8 | A kernel that uses `wp.tid_linear()` without `wp.tid()` can index launches above the 32-bit extent limit on CPU and CUDA. | Must |
| R9 | Reverse-mode autodiff works through `largearray` reads, writes, and atomics, including `wp.Tape`. | Must |
| R10 | Passing a large array to a path that requires a 32-bit descriptor or count raises before narrowing or accessing memory. Where applicable, the error identifies the size and suggests `wp.largearray`. | Must |
| R11 | Preserve the `array_t` ABI and the generated kernel bodies for code that uses ordinary arrays. Keep large-array checks off cached descriptor reads and exact-family launch packing. | Must |
| R12 | Large arrays support contiguous fills and copies, NumPy conversion, the array interfaces, and DLPack export and import. | Must |
| R13 | The Torch and JAX conversion APIs support large arrays. JAX indexing past the 32-bit limit requires its 64-bit mode. | Should |
| R14 | Python slicing can produce a view of a large array that fits a 32-bit descriptor. This remains a follow-up. | Could |

**Non-goals**

- Multi-dimensional arrays with a dimension above 2³¹ − 1. `largearray` is 1-D only in this version.
- Large arrays inside `wp.struct`.
- Slicing, `view()`, `reshape()`, and in-kernel slices of large arrays.
- `wp.utils` (scan, sort, sum, inner), sparse, FEM, hash grid, BVH, and every other native routine that takes an `int` count.
- `wp.indexedarray` and `wp.fabricarray` over large data.
- Changing how an `int64` index behaves on a regular `wp.array`.
- A `wp.tid()` that returns 64-bit coordinates.
- A 64-bit `range()`. Kernel `range()` keeps its `int32` arguments, so `for i in range(len(x))` does not compile for a `largearray` ("Couldn't find function overload for 'range' that matched inputs with types: [int64]"). Looping over more than 2³¹ elements in one thread is not a use case. A short loop with large `int64` bounds (for example CSR offsets) uses an `int32` trip count and adds the `int64` start, or a `while` loop. `i` here is an `int64` (for example from `wp.tid_linear()`), so the `+ 1` must be written `+ wp.int64(1)`; see the literal rules under "Code generation":

  ```python
  start = row_ptr[i]
  for k in range(int(row_ptr[i + wp.int64(1)] - start)):
      j = start + wp.int64(k)
  ```

**Anti-goals**

- Any change to the generated code, descriptor size, or run time of existing kernels, or to the cost of kernel launches.
- Silent truncation of a length or index. Every unsupported path must raise.
- A global or module-wide switch that changes the type of `len()`, `shape`, or `wp.tid()` for code that did not ask for it.

## Design

### Approach

The distinction between 32-bit and 64-bit indexing lives in the kernel parameter annotation and nowhere else.

```python
@wp.kernel
def axpy(x: wp.largearray[float], y: wp.largearray[float], a: float):
    i = wp.tid_linear()  # int64
    y[i] = a * x[i] + y[i]


n = 3_000_000_000
x = wp.zeros(n, dtype=float)  # an ordinary wp.array
y = wp.zeros(n, dtype=float)
wp.launch(axpy, dim=n, inputs=[x, y, 2.0])
```

At Python scope there is one array class. A `wp.array` already keeps its shape as Python integers, so a large one differs from a small one only in the value of `shape[0]`. This matches what Torch and NumPy users expect: a large allocation just works.

At kernel scope, `wp.largearray[dtype]` selects a separate native descriptor, `largearray_t<T>`, with a 64-bit length and its own overloads of the indexing, adjoint, and atomic functions. This follows the precedent of `indexedarray_t` and the Fabric array types, which are also distinct native types with their own overloads. Because existing kernels never mention `largearray_t`, their generated code and the `array_t` ABI are untouched by construction.

When a kernel is launched, argument packing chooses the descriptor from the parameter annotation:

- A `largearray` parameter packs any 1-D `wp.array` into a `largearray_t`.
- An `array` parameter packs into `array_t` as before, and raises if the array is too long for it.

The user guide lists supported operations and limits in its [Large Arrays section](../docs/user_guide/runtime.rst).

### Alternatives Considered

**Separate Python class (`wp.array64(...)` or `wp.zeros(..., large=True)`).** The first version of this design. Rejected because it forces users to decide at allocation time, doubles the Python-side surface that has to be taught about the new class, and needs duplicate or generic kernels to serve both sizes. Keeping one Python class and letting a `largearray` parameter accept any length removes all three problems.

**The name `wp.array64`.** The annotation was first called `wp.array64[dtype]` and was renamed to `wp.largearray[dtype]` before release. Next to `wp.float64` and `wp.int64`, `array64` reads like "an array of 64-bit elements", and Warp's existing numeric suffixes on `array` (`wp.array1d` to `wp.array4d`) count dimensions. `wp.largearray` follows Warp's pattern for other array kinds (`indexedarray`, `fixedarray`, `fabricarray`) and matches the "large arrays" wording of the user guide and the error messages. The native types were renamed with it (`largearray_t`, `largearray_desc_t`), because the code generator derives the native type name from the Python family class name.

**Module or kernel compile option** (for example `module_options={"index64": True}`) that widens the descriptor for every array in the module. Rejected because:

- The types of `len(x)`, `x.shape[0]`, and possibly `wp.tid()` would change because of a flag set far from the code. With Warp's strict integer typing this produces confusing errors. JAX's `jax_enable_x64` has the same shape and is a well-known pain point.
- Every struct that contains an array would need two layouts.
- The precompiled native library only knows the 32-bit layout.
- Every array in the opted-in module pays for the wider descriptor, including the small ones.

**Flag bit on the existing `array_t`**, storing a 64-bit length in the unused `shape[1..3]` slots of a 1-D array. Rejected because the type system cannot tell the two cases apart. Existing 32-bit paths would need a run-time flag check, which penalises everyone, or would silently misread the length.

**Widen `array_t` for everyone**, as Torch does. Rejected by the constraint that existing users must not pay.

**Unsigned 64-bit indices.** Rejected. Signed `int64` keeps negative-index wrapping, matches NumPy's `intp`, and 2⁶³ elements is far beyond any real allocation.

### Key Implementation Details

#### Python-side array

- The host array constructors opt in to 1-D shapes up to 2⁶³ − 1 (`LARGEARRAY_MAX_SIZE`) with `check_array_shape(..., allow_large=True)`. Kernel stack arrays and multidimensional shapes keep the per-dimension 2³¹ − 1 limit (`ARRAY_MAX_EXTENT`). The check returns `True` for a valid large 1-D shape. The allocator separately checks that the computed byte capacity fits in `size_t`.
- An array is "large" when it is 1-D and `shape[0] > 2³¹ − 1`. Arrays that fit the 32-bit descriptor are unchanged.
- `requires_grad=True` allocates a gradient array of the same length, which is itself large.
- `fill_()`, `zero_()`, contiguous `wp.copy()`, `.numpy()`, the array interfaces, DLPack, and the Torch and JAX conversions carry sizes as `size_t` or Python integers.
- Copying a large NumPy array requires a contiguous source. The host constructor rejects a strided copy before allocating the destination, and can alias a compatible strided source on CPU with `copy=False`.
- `a[0]` on any 1-D array, large or not, raises the existing `RuntimeError: Item indexing is not supported on wp.array objects`; `__getitem__` tests the key type before the size.
- **Copies on a tape.** `wp.copy()` records `adj_copy` on an active `wp.Tape` when source and destination both have gradients (`wp.clone()` goes through it too). The adjoint slices the gradients and accumulates them with a `wp.array` kernel, which requires 32-bit descriptors. When a tape is active and both arrays have gradients, `wp.copy()` raises a `ValueError` for a large source or destination before transferring data or gradients. Copy outside the tape or use a kernel with `wp.largearray` parameters.
- The shared descriptor error gives the unsupported length and suggests a kernel parameter annotated `wp.largearray[dtype]`. Launch errors also identify the kernel and argument.

#### Large-array guard on the 32-bit paths

`array.__ctype__()` builds the 32-bit `array_t` and is the choke point for R10. The guard is split by how often each path runs:

- **`__ctype__()`: a size check in the uncached branch.** Inside `if self.ctype is None:`, the branch that runs only when the descriptor is first built (or rebuilt after a `grad`, `requires_grad` or `retain_grad` change resets `ctype`), `__ctype__()` checks `self.ndim == 1 and self.shape[0] > ARRAY_MAX_EXTENT` and raises `large_array_error(self, "The 32-bit array descriptor")`. The check is in the method body and reads the array's current shape, so it holds however the method is called: bound, through the class (`wp.array.__ctype__(big)`), or through `super().__ctype__()` in a subclass that does not override it. It also catches a `shape` reassigned to a large value **before** the descriptor is first built. A large array never caches a descriptor, so it raises on every call. The cached path (`if self.ctype is None` false, return `self.ctype`), which every later kernel launch uses, is unchanged.
- **Limit:** `shape` is a plain attribute. If it is reassigned to a large value **after** the small descriptor was cached, `__ctype__()` keeps returning the stale cached descriptor, with the old length. This is the same staleness any array has when `shape` is reassigned after its descriptor is built; it does not truncate a length that was large when the descriptor was made.
- **`reshape()` and `view()`: marked at creation.** `_init_new` and `_init_from_ptr`, the only places a `wp.array` gets a non-zero shape, call `_mark_large(length)` when `check_array_shape()` reports a large shape. `_mark_large()` sets the instance attribute `_is_large = True` (the class default is `False`) and installs callable stand-ins (`_LargeArrayRejection`) as the instance attributes `reshape` and `view`. Instance attributes shadow the class methods, so every bound call on a large array raises, and arrays that fit run the class methods, which contain no check. Calling these through the class on a large array (`wp.array.reshape(big, ...)`) does not raise, but the result has the correct shape and any later use of it on a 32-bit path is guarded. The stand-ins hold only the length and a label, so they create no reference cycle and do not delay freeing large buffers. `__ctype__` is **not** replaced per instance; it relies on its own check above.
- **Array subclasses that override `__ctype__()`.** Such a subclass may build its own `array_t` from the current shape without calling `super()`, so the check above never runs. `_validate_array_subclass_descriptor()`, which launch packing and struct array fields already call for non-exact `wp.array` instances, rejects a large 1-D array (by current shape, with the test written inline) before inspecting the descriptor. The non-contiguous path of `wp.copy` applies the same current-shape check (`_reject_large_subclass()`) to subclass instances. Exact `wp.array` instances return before this check, so the common launch path is unchanged. Every other entry point listed below that passes a subclass's descriptor or length to native code (`fill_()` on a non-contiguous array, `wp.Mesh`, `wp.HashGrid.build()`, `wp.Bvh`, `wp.indexedarray`) checks the creation-time mark `_is_large`, which a subclass instance created large carries as well.
- **Slicing.** `__getitem__` is looked up on the type and cannot be shadowed per instance, so it checks `self._is_large` (one attribute load) before slicing. The check comes after the integer-key test, so integer indexing keeps its existing error and does not pay for it.
- Code that reaches `__ctype__()` raises: kernel launches into a `wp.array` parameter (the launch wraps the `ValueError` in a `RuntimeError` naming the kernel and argument), struct field assignment, the `wp.Mesh` points and velocities setters, and other utilities that pass arrays to native code as descriptors.
- Paths that build an `array_t` from foreign metadata call `check_descriptor_shape()`: `array_ctype_from_interface()`, `wp.from_torch(return_ctype=True)`, `wp.from_paddle(return_ctype=True)`, and both `array_t` constructions in the JAX FFI.
- Paths that pass a length to native code as a C `int`, or pass a descriptor that a subclass may have built, check explicitly before any native call or memory access. Each check is written inline (no helper call on the non-raising path) and covers only the arrays whose length can reach the count; an array that an earlier check forces to the same length is not tested again:
  - `wp.indexedarray`: the data array and each index array (`_is_large`).
  - `wp.utils`: `array_scan` (input and output), `radix_sort_pairs` (keys and values), `segmented_sort_pairs` (keys, values, segment starts; the ends must match the starts in size), `runlength_encode` (values and both outputs), `array_sum` (values; `out` must have the reduced shape), `array_inner` (`a`; `b` must have the same shape and `out` the reduced shape), `array_cast` (both arrays); `graph_coloring_assign` and `graph_coloring_balance` (node count, by current shape).
  - `wp.Bvh` (`lowers`, after the test that `uppers` has the same length; `groups` is tested for the same length after this check, still before any native call), `wp.Mesh` (points, indices, velocities; the points and velocities setters need no check, since they require the length the mesh was built with), `wp.HashGrid.build()` (points; groups must match in size) and `wp.HashGrid.reserve()` (the requested count).
  - `wp.Volume.allocate_by_tiles()`, `allocate_by_voxels()` and `rebuild()`: the points and the point mask, by current shape (`_reject_large_volume_points()`), before the arrays are copied to another device. These pass `shape[0]` beside `.ptr` as a C `int`, which ctypes truncates without an error, so a 2³² + k point array would have built a volume from k points.
  - Textures: width, height and depth must not exceed 2³¹ − 1 (they reach the native texture constructors as C `int`s); a large 1-D array as 1-D texture data raises "Texture dimensions must not exceed 2**31 - 1".
  - `array.fill_()` on a non-contiguous array (`_is_large`; a contiguous fill uses a `size_t` count and works).
  - `wp.sparse.bsr_set_from_triplets()` checks the triplet count. `wp.sparse.bsr_set_transpose()` checks the 2³⁰ − 1 block limit explicitly because its native code indexes a scratch map of `2 * nnz` C `int`s, even though the allocator can create a buffer that large.
Array-derived sizes can cross into native code as lengths, descriptor fields, or counts derived from either. Audit each such conversion, including scratch buffer products. Code in FEM and other higher-level modules often relies on the array or utility entry point it calls for this validation.

The length check belongs in descriptor construction so calls through the class or through `super()` also validate the current shape. Creation-time marking handles bound calls to `reshape()` and `view()`. Those instance overrides also affect introspection and remain in place if the array is reinitialized.

#### Where the checks run

- Ordinary launches reuse their cached descriptors and exact-family packing. Length validation runs when a descriptor is built or rebuilt.
- Raw descriptors, array-interface inputs, and array subclasses take additional packing checks. Subclasses with custom descriptors require a shape check before the descriptor is used.
- Slices, native calls with 32-bit counts, and copies involving non-contiguous arrays check the size at the operation boundary. While a tape is active, copies check whether a large source or destination would need an adjoint.

#### Annotation

- `wp.largearray[dtype]` is a kernel-annotation type built on the `_ArrayAnnotationBase` machinery (`_LargeArrayAnnotation`). It is 1-D only; there is no `ndim` parameter, and `wp.largearray[a, b]` raises `TypeError`.
- It is not a class users instantiate. `wp.largearray(...)` raises `TypeError: wp.largearray is a kernel parameter annotation and cannot be instantiated. Create the array with wp.array, wp.zeros, or wp.empty.` The factory spelling of an annotation, `wp.largearray(dtype=float)`, adds `To annotate a kernel parameter, write wp.largearray[float] instead of wp.largearray(dtype=float).` Only the internal family descriptor `largearray(dtype=Any)`, used to register built-ins, can be constructed.
- `largearray` is a separate array family (in `array_types`, type code prefix `a64`), so kernels overloaded on `wp.array[float]` and `wp.largearray[float]` hash differently.
- **Launch packing.** Ordinary arrays use the exact-family packing path. A `wp.largearray` parameter expects the large-array family, so a `wp.array` value reaches the separate path that builds the 64-bit descriptor. Adjoint packing makes the same decision using the parameter's gradient family. The raw descriptor path also checks the family so it can reject a 32-bit descriptor for a large-array parameter.
- **Cost for opted-in users.** Large-array descriptors take a separate packing path. Choosing a packer when each kernel parameter is compiled could shorten that path, but would require both immediate and recorded launches to use the preselected packers.
- Passing a non-1-D array, an `indexedarray`, a Fabric array, a raw `array_t` descriptor, a NumPy array, or an array of the wrong dtype to a `largearray` parameter is a `RuntimeError` at launch. A `largearray_t` descriptor and `None` are accepted. An array subclass that overrides `__ctype__()` is rejected, because the 64-bit descriptor is built from the array's attributes and would ignore the custom descriptor.
- The dtype must be concrete. A generic kernel uses a declared concrete `wp.largearray` annotation when inferring the signature for a matching `wp.array` argument. A generic `wp.largearray[Any]` parameter raises a type mismatch at launch. Kernels that must serve several dtypes declare explicit overloads with `wp.overload(k, {"x": wp.largearray[float]})`.

#### Native descriptor

`largearray_t<T>` holds only what a 1-D array needs:

| Field | Type | Notes |
| ----- | ---- | ----- |
| `data` | `T*` | |
| `grad` | `T*` | Null when the array has no gradient. |
| `shape` | `shape64_t` (`int64 dims[1]`) | The length. Named like `array_t::shape` so `x.shape[0]` reuses the existing attribute path. |
| `stride` | `int32` | Byte stride, so strided small 1-D arrays still work. Packing raises if a stride does not fit. |
| `flags` | `uint16` | Same meaning as in `array_t`. |

`largearray_desc_t` also has `explicit operator bool()` (non-null `data`), for `if x:` and `not x` on an optional `wp.largearray` parameter that may be launched with `None`. It is explicit, unlike `array_t`'s implicit `operator T*()`, so a `largearray_t` never converts to a pointer or an integer; codegen emits `bool(x)` where a value must convert by assignment (the operands of `and`/`or`). `sizeof(largearray_t) == 32` (checked with `ctypes.sizeof` and with `sizeof` in a compiled CPU and CUDA kernel), smaller than `array_t` (56). Because `largearray` is not allowed in structs or exposed through NumPy structured dtypes, its layout is internal to generated kernels and can change later (for example to add dimensions) without an ABI break. The Python mirror is `warp._src.types.largearray_t`; `array.__ctype64__()` builds and caches it, and the cache is reset everywhere the 32-bit `ctype` cache is reset.

**`largearray_t` is an alias, not a plain template.** The native type is `template <typename T, int NDim> struct largearray_desc_t` with `static_assert(NDim == 1)`, and `template <typename T> using largearray_t = largearray_desc_t<T, 1>;`. `array.h` has generic `template <template <typename> class A, typename T>` overloads of `address`, `array_store`, every atomic, `len`, and the gradient-free adjoint fallbacks, all taking `int` indices. A one-parameter `template <typename T> struct largearray_t` matched them: an `int32` or `int16` index resolved to the generic `int` overload (forward results correct, but the adjoint picked the gradient-free fallback and dropped gradients silently), and a `uint32` or `uint64` index was ambiguous. A two-parameter template cannot be deduced as `A<T>`, so none of the generic overloads is viable, and each `largearray` call has exactly one candidate whose `int64` parameter takes any integer by value. This was checked with g++, nvcc 12.9 and 13.5, and then through Warp's Clang and NVRTC. The generated type name is still `wp::largearray_t<T>`. A codegen cast was rejected because it would not cover explicit `wp.atomic_*` calls; an overload per integer type was rejected because it would add about eight times as many templates to a header every module parses.

The overload set, in one section at the end of `array.h`, mirrors the 1-D `array_t` functions with `int64 i`: `byte_offset`, `index`, `index_grad`, `address`, `array_store`, the atomic family, `len`, `extract(shape64_t, int)`, `adj_address`, `adj_array_store`, the atomic adjoints, the composite-slot helpers and their adjoints (`array_atomic_*_slot`, `adj_array_store_slot`), and an `element_is_wide_aligned` that returns `false` (wide loads are not specialised for `largearray`). Negative indices wrap and debug builds assert `-n <= i < n`, in `int64`. `FP_VERIFY` uses the index-free variants, because the indexed ones print with `%d`. There is no `adj_len`, since `len` is not differentiable.

#### Built-in registration

The Python built-ins for `largearray` (`address`, `array_store`, the nine atomics, `len`, `extract` on `shape64_t`, and `unot` for `not x`) are `hidden=True` and `export=False`, so they add 14 overloads in total and do not appear in the stubs or the built-in reference. Each is the last entry in its overload list, so every existing call resolves before reaching a `largearray` overload. There is no `view` overload and no multi-index overload.

#### Code generation

- The index of any integer type is passed by value to the native `int64` parameter; codegen adds no cast.
- **Literals in `int64` arithmetic.** Because Warp types a Python integer literal as `int32` and has strict integer typing, arithmetic between an `int64` value (`wp.tid_linear()`, `len(x)`, `x.shape[0]`, an element of an `int64` array) and a literal is a code-generation error (`Input types must be the same, got ['int64', 'int32']`). `i + 1` and `len(x) - 1` must be written `i + wp.int64(1)` and `len(x) - wp.int64(1)`. This is existing Warp behaviour, but `largearray` code meets it constantly; the user guide calls it out.
- **Literal indices.** Warp types a Python integer literal as `int32`, so `x[2147483652]` would emit `const wp::int32 var = 2147483652;` and wrap to a negative index. `check_largearray_index()` raises `WarpCodegenError` for an `int32` index with a constant outside the `int32` range. `Adjoint.eval_indices` calls it for `largearray` targets and the atomic overload validates the index before normal or deterministic lowering. It catches a bare literal, a negated literal, a `wp.constant`, and a variable assigned once from a literal (`i = 2147483652; x[i]`), in subscripts, stores, augmented assignments, composite slots and explicit atomics. It does not catch a constant expression (`x[2147483647 + 5]`), a literal copied through a second variable (`j = i`), arithmetic on it (`x[i + 0]`), or a literal assigned in a branch; these wrap silently, as they do for `wp.array`. The general fix, typing out-of-range literals as `int64`, would change generated code for existing kernels and is out of scope. `wp.int64(2147483652)` emits `2147483652ll` and is always correct.
- **Errors.** These run only after overload resolution has failed, so they cost nothing for code that resolves (`Adjoint._largearray_resolution_error`):
  - slicing or partial indexing: `wp.largearray does not support slicing or views.`
  - any other built-in without a `largearray` overload (for example `wp.lower_bound`, `x[0, 1] = v`): `Built-in '<name>' does not support wp.largearray with these arguments.`
  - a user function across the two families: `Couldn't find function overload for '<f>' (wp.largearray and wp.array do not convert to each other). Expected inputs: (...)`.
  - `x.shape[i]` with `i` other than the constant `0`: `wp.largearray has one dimension; its shape can only be indexed with the constant 0.`
  - a struct field annotated `wp.largearray[...]`: `TypeError: wp.largearray is not supported in structs.` (raised when the struct is declared).
- **Null checks.** `if x:`, `if not x:`, and `x and y` / `x or y` in a condition work on a `wp.largearray` parameter, as for `wp.array`. `emit_BoolOp` writes a `largearray` operand as `bool(var)`, because the explicit conversion does not apply to the plain assignment it emits (`var_out = var_x;`); the type test runs at code generation only, and other operands are emitted as before. `wp.where(x, a, b)` and `a if x else b` (which lowers to `where`) with a `largearray` condition fail with `Built-in 'where' does not support wp.largearray with these arguments.`
- `largearray` is a closed type inside a kernel: a `wp.array` variable cannot be passed to a `largearray` function parameter, and a `largearray` does not bind to `wp.array` or generic array parameters. The conversion from `wp.array` happens only when a launch packs its arguments. A helper that must serve both types is written once per type.
- Composite element updates (`y[i][1] += v`, `y[i].z = v` on a `largearray[vec3]`) take the same array-slot path as `wp.array`, so their gradients are kept.
- Feature interactions:

  | Feature | Behaviour with `largearray` |
  | --- | --- |
  | Reverse autodiff, `wp.Tape`, `enable_backward=False` | Works; matches `wp.array`. |
  | Forward-mode jets (and reverse over them) | Works; matches `wp.array`. |
  | CPU blocks (`enable_cpu_blocks`) | Works. |
  | CUDA graph capture (without APIC) | Works. |
  | `wp.config.llvm_cuda`, `verify_autograd_array_access`, recorded launches (`record_cmd`) | Works. |
  | CPU linear-contiguous specialisation | Kernels that take only `largearray` array parameters and use `wp.tid_linear()` can specialize contiguous strides in both passes. |
  | Deterministic mode | Rejected at code generation (`WarpDeterminismError`) for atomics into a `largearray`, including atomics inside helpers and composite-slot updates. Gradient accumulation into a `largearray` is also rejected. Reads and plain stores with `enable_backward=False` work. Deferred deterministic reductions would need a 64-bit flat index and 64-bit destination counts in the deterministic sort-reduce. |
  | APIC recording (all CPU graph capture, CUDA `apic=True`) | Rejected: `NotImplementedError: APIC capture does not yet support wp.largearray launch params`. |
  | Wide aligned loads/stores | Not used for `largearray`. |

#### Launch index

Large-array kernels use the 64-bit launch index from `wp.tid_linear()` ([GH-2389](https://github.com/NVIDIA/warp/issues/2389)).

- `wp.tid_linear()` takes no arguments and returns `int64`: the linear index of the current thread over the whole launch, in `[0, total launch size)`, row-major with the last dimension varying fastest. Its type does not depend on the launch size.
- Like `wp.tid()`, it is available only in Warp-launched kernels and is not differentiable. Code generation rejects it in a `wp.func` or a kernel with `entry_point_abi="external_constant_params"`, whose entry point has no Warp launch index.
- Calling it does not mark the kernel as using `wp.tid()`, so the 2³¹ extent limit does not apply. A kernel that calls both keeps the limit.
- Code generation casts the existing linear launch index directly to `wp::int64` on CPU and CUDA.
- `launch_bounds_t::shape` stays `uint32`; it is read only by `wp.tid()`, which is rejected for launches that do not fit. The total size travels in the `size_t` `size` field.
- The CUDA grid-stride launcher clamps the block count in `size_t` before narrowing and applying cluster alignment. Narrowing first can wrap an oversized count to a small positive value. The grid-stride loop would still cover every work item with fewer blocks than intended.
- The CPU linear-contiguous specialization checks strides at dispatch and replaces them with `sizeof(T)` in local descriptors. For a 1-D launch with block size 1, kernels whose array parameters are all `largearray` and that use `wp.tid_linear()` without `wp.tid()` can use a signed 64-bit loop. The generic loop handles strided arrays. Kernels with ordinary array parameters use the existing specialization for those parameters.

#### Autodiff

- The adjoint of a `largearray` parameter is a `largearray_t` whose `data` is the gradient buffer, built by packing the gradient array (or the explicit adjoint argument) the same way as the forward argument.
- `wp.Tape` needs no new concepts: `backward()` launches the adjoint kernel with the same dimension, and `zero()` goes through `zero_()`.
- Array descriptor fields are metadata in reverse mode. Reading a shape or pointer must preserve the adjoint descriptor, since the reverse pass uses it to wrap negative indices and select the correct gradient buffer. See [GH-2388](https://github.com/NVIDIA/warp/issues/2388).

## Testing Strategy

Compare kernel results and gradients with the equivalent ordinary-array kernel
or a known result on small arrays. For size validation and descriptor checks,
use logically large shapes backed by small buffers only on paths that inspect
metadata or reject the input before accessing it. Routine tests need only small
allocations.

- **Shape and launch boundaries (R1, R7, R8).** Check lengths on both sides of
  the 32-bit descriptor limit, the largest signed 64-bit length, and rejection of
  the first unrepresentable length. Multidimensional extents keep their 32-bit
  limit. Check row-major indexing through ordinary and folded launches. On CPU
  and CUDA, use a small output buffer to observe a launch index past the signed
  32-bit range. A kernel that also calls `wp.tid()` keeps its coordinate limits.
- **Descriptor selection and rejection (R2, R2a, R10).** Pass matching small and
  large arrays through forward and adjoint launches and through user functions.
  Include optional arguments, mixed signatures, and subclasses. A 32-bit path
  must reject oversized inputs before narrowing, including when the shape comes
  through an array interface or a subclass descriptor. For tape copies with
  gradients, verify that rejection leaves destination values and gradients intact.
- **Indexing and differentiation (R3–R6, R9).** Compare reads, writes, augmented
  assignments, and atomics on scalar and composite elements. Include negative
  indices and strided arrays. Check the full 64-bit length and shape, rejection
  of direct out-of-range literals, and acceptance of explicitly typed 64-bit
  indices. Compare gradients through indexing and composite updates, including
  when a descriptor field is read or a gradient buffer is replaced.
- **Execution modes (R9, R10).** Exercise the contiguous CPU specialization in
  both passes and verify that strided and mixed arguments respect their layout.
  Check CPU blocks, CUDA graph capture, and recorded launches. Unsupported
  deterministic updates and APIC recording fail at their validation boundaries.
- **Host operations and interoperability (R12, R13).** When checking real large
  allocations, sample values on both sides of the 32-bit index limit and include
  byte offsets beyond 4 GiB. Verify contiguous fills and copies, kernel writes,
  gradients, and round trips through the applicable array interfaces and tensor
  conversions. Run those checks separately on machines with sufficient memory.

### Performance checks

Compare the native descriptor layout and generated CPU and CUDA kernel bodies
against a baseline using representative ordinary-array kernels. Measure cached
descriptor packing and host launch latency separately from kernel execution.

To check the cost of opting in, compare equivalent elementwise kernels using
ordinary and large-array parameters at a size both support. Measure contiguous
throughput on CPU and CUDA. Use a small launch to isolate submission and argument
packing. On CPU, check that the contiguous specialization exposes vectorizable
address arithmetic and that strided inputs still produce the same results.
Record measurements and run details with the change under review.

## Open Items

- **Literal indices** that reach a `largearray` index through arithmetic, copies, branches or constant expressions still wrap silently.
- **Generic `wp.largearray[Any]` parameters** do not accept arrays at launch.
- **Pre-existing, found during this work, not changed:** `wp.indexedarray` composite-slot updates (`y[i][1] += v`) silently drop their gradients; `wp.config.verify_autograd_array_access` has no effect on modules loaded before it is set.
- **Possible follow-ups:** R14 (slicing a large array into a view that fits), multi-dimensional `largearray`, `largearray` in structs, deterministic-mode and APIC support, Jacobian checks for `largearray`.
