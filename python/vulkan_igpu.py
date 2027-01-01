"""Restrict the native worker's Vulkan backend before GGML loads any device."""
import ctypes as ct
import os


class _InstanceCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", ct.c_uint32), ("pNext", ct.c_void_p), ("flags", ct.c_uint32),
        ("pApplicationInfo", ct.c_void_p), ("enabledLayerCount", ct.c_uint32),
        ("ppEnabledLayerNames", ct.c_void_p), ("enabledExtensionCount", ct.c_uint32),
        ("ppEnabledExtensionNames", ct.c_void_p),
    ]


class _Properties(ct.Structure):
    # VkPhysicalDeviceProperties has a fixed ABI. Only read the prefix, leaving
    # space for pipelineCacheUUID, limits and sparseProperties (no extensions).
    _fields_ = [
        ("apiVersion", ct.c_uint32), ("driverVersion", ct.c_uint32),
        ("vendorID", ct.c_uint32), ("deviceID", ct.c_uint32),
        ("deviceType", ct.c_uint32), ("deviceName", ct.c_char * 256),
        ("unused", ct.c_uint64 * 128),
    ]


def restrict_to_igpu():
    """Read physical adapter metadata only. Never call vkCreateDevice here."""
    vk = ct.WinDLL("vulkan-1.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    instance = ct.c_void_p()
    # VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, no layers or extensions.
    result = vk.vkCreateInstance(ct.byref(_InstanceCreateInfo(sType=1)), None, ct.byref(instance))
    if result:
        raise RuntimeError(f"Cannot enumerate Vulkan adapters (vkCreateInstance: {result})")
    try:
        count = ct.c_uint32()
        if vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), None):
            raise RuntimeError("Cannot count Vulkan adapters")
        adapters = (ct.c_void_p * count.value)()
        if vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), adapters):
            raise RuntimeError("Cannot enumerate Vulkan adapters")
        for index in range(count.value):
            props = _Properties()
            vk.vkGetPhysicalDeviceProperties(ct.c_void_p(adapters[index]), ct.byref(props))
            if props.deviceType != 1 or props.vendorID == 0x10DE:  # VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
                continue
            os.environ["GGML_VK_VISIBLE_DEVICES"] = str(index)
            return dict(name=props.deviceName.decode("utf-8"), vendor=props.vendorID,
                        device=props.deviceID, driver=props.driverVersion)
    finally:
        vk.vkDestroyInstance(instance, None)
    raise RuntimeError("No integrated Vulkan GPU found. Discrete GPUs and CPU fallback are disabled.")
