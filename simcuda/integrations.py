"""Read-only integration descriptors for adjacent projects."""
from dataclasses import dataclass
from .types import ExecutionBackend
@dataclass(frozen=True)
class AdapterStatus:
    name:str
    backend:ExecutionBackend
    mode:str
    writes_external_state:bool=False
    note:str=""
def nullmoth_status(backend):
    return AdapterStatus("NULLMOTH-RTX3060-DELIVERY-KIT",backend,"read-only-capability-report",False,
        "Does not modify NvmCal, upstream driver sources, firmware, or kexts.")
def storage_extension_status(backend):
    return AdapterStatus("Storage-Assisted-GPU-Memory-Extension",backend,"explicit-spill-adapter",False,
        "GDS remains independently validated; SimCUDA spill is filesystem staging.")
def display_driver_status(backend):
    return AdapterStatus("display-driver",backend,"telemetry-only",False,
        "QEMU framebuffer is a display test target, not a CUDA device or compute backend.")
