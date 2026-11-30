"""Thin CUDA VMM wrappers (cuda-python driver API), shared by the keeper and the client.

The keeper only creates, exports and releases physical memory, which needs `cuInit` but no context.
Clients map memory into the device's primary context, the one PyTorch uses (a context
mismatch broke vLLM's own cuda-python attempt).
"""

from cuda.bindings import driver as cu

FD = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR


def check(result):
    """Unwrap a cuda-python `(CUresult, *values)` return, failing loudly on any error."""
    err, *values = result if isinstance(result, tuple) else (result,)
    if err != cu.CUresult.CUDA_SUCCESS:
        name = cu.cuGetErrorName(err)[1]
        raise RuntimeError(f"CUDA driver error {err}: {name.decode() if isinstance(name, bytes) else name}")
    return values[0] if len(values) == 1 else values or None


def init() -> None:
    check(cu.cuInit(0))


def use_primary_context(device: int) -> None:
    """Make the device's primary context current on this thread unless one already is (PyTorch's)."""
    init()
    if int(check(cu.cuCtxGetCurrent())) == 0:
        check(cu.cuCtxSetCurrent(check(cu.cuDevicePrimaryCtxRetain(check(cu.cuDeviceGet(device))))))


def device_uuid(device: int) -> str:
    """`GPU-xxxxxxxx-...`, as nvidia-smi prints it; names the keeper socket."""
    h = bytes(check(cu.cuDeviceGetUuid(check(cu.cuDeviceGet(device)))).bytes).hex()
    return f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _prop(device: int) -> cu.CUmemAllocationProp:
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    prop.requestedHandleTypes = FD
    return prop


def granularity(device: int) -> int:
    flag = cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    return check(cu.cuMemGetAllocationGranularity(_prop(device), flag))


def create(size: int, device: int):
    """Physical memory of `size` bytes (a multiple of the granularity), exportable as a POSIX FD."""
    return check(cu.cuMemCreate(size, _prop(device), 0))


def export_fd(handle) -> int:
    return check(cu.cuMemExportToShareableHandle(handle, FD, 0))


def import_fd(fd: int):
    return check(cu.cuMemImportFromShareableHandle(fd, FD))


def release(handle) -> None:
    check(cu.cuMemRelease(handle))


def reserve(size: int, align: int) -> int:
    return int(check(cu.cuMemAddressReserve(size, align, 0, 0)))


def free_address(va: int, size: int) -> None:
    check(cu.cuMemAddressFree(va, size))


def map(va: int, size: int, handle, device: int, read_only: bool = False) -> None:
    """Map `handle` (from offset 0) at `va` and set this device's access to it."""
    check(cu.cuMemMap(va, size, 0, handle, 0))
    try:
        set_access(va, size, device, read_only)
    except Exception:
        unmap(va, size)
        raise


def set_access(va: int, size: int, device: int, read_only: bool = False) -> None:
    """One access update may cover many adjacent physical mappings."""
    desc = cu.CUmemAccessDesc()
    desc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    desc.location.id = device
    flags = cu.CUmemAccess_flags
    desc.flags = flags.CU_MEM_ACCESS_FLAGS_PROT_READ if read_only else flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    check(cu.cuMemSetAccess(va, size, [desc], 1))


def unmap(va: int, size: int) -> None:
    check(cu.cuMemUnmap(va, size))
