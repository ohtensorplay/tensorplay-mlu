// Device-level hooks for the MLU slot: device count, current device,
// synchronization, byte copies and memory information.

#include <cstring>
#include <exception>
#include <memory>

#include "MLURuntime.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_MLU_USE_STABLE_ABI 1
#else
#include "PrivateUse1Hooks.h"
#define TP_MLU_USE_STABLE_ABI 0
#endif

namespace tensorplay {
namespace mlu {

namespace {

#if TP_MLU_USE_STABLE_ABI

int32_t stable_is_available(void*) { return mlu::device_count() > 0 ? 1 : 0; }
int64_t stable_device_count(void*) { return mlu::device_count(); }
int64_t stable_current_device(void*) { return mlu::current_device(); }

int stable_index_of(TP_Device dev) {
    return dev.index < 0 ? mlu::current_device() : static_cast<int>(dev.index);
}

TP_Status stable_set_device(void*, int64_t index) {
    try {
        mlu::set_device(static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in mlu::set_device");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_synchronize(void*, int64_t index) {
    try {
        mlu::synchronize(index < 0 ? mlu::current_device() : static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in mlu::synchronize");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_copy_bytes(void*, void* dst, TP_Device dst_device, const void* src,
                            TP_Device src_device, size_t nbytes) {
    try {
        const bool dst_mlu = dst_device.type == TP_DEVICE_PRIVATEUSE1;
        const bool src_mlu = src_device.type == TP_DEVICE_PRIVATEUSE1;
        if (dst_mlu && src_mlu) {
            const int dst_index = stable_index_of(dst_device);
            const int src_index = stable_index_of(src_device);
            if (dst_index == src_index) {
                copy_on_device(dst, src, nbytes, dst_index);
                return TP_OK;
            }
            std::unique_ptr<char[]> bounce(new char[nbytes]);
            copy_to_host(bounce.get(), src, nbytes, src_index);
            copy_to_device(dst, bounce.get(), nbytes, dst_index);
        } else if (dst_mlu) {
            copy_to_device(dst, src, nbytes, stable_index_of(dst_device));
        } else if (src_mlu) {
            copy_to_host(dst, src, nbytes, stable_index_of(src_device));
        } else if (nbytes > 0) {
            std::memcpy(dst, src, nbytes);
        }
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in mlu::copy_bytes");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_memory_info(void*, int64_t index, size_t* out_free, size_t* out_total) {
    try {
        DeviceGuard guard(index < 0 ? mlu::current_device() : static_cast<int>(index));
        size_t free_bytes = 0, total_bytes = 0;
        TP_CNRT_CHECK(cnrtMemGetInfo(&free_bytes, &total_bytes));
        if (out_free) *out_free = free_bytes;
        if (out_total) *out_total = total_bytes;
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in mlu::memory_info");
        return TP_ERR_UNKNOWN;
    }
}

const TP_DeviceHooksVTable g_stable_hooks = {
    sizeof(TP_DeviceHooksVTable),
    nullptr,
    &stable_is_available,
    &stable_device_count,
    &stable_current_device,
    &stable_set_device,
    &stable_synchronize,
    &stable_copy_bytes,
    &stable_memory_info,
    nullptr,
    nullptr,
    nullptr,
};

struct MLUStableHooksRegistrar {
    MLUStableHooksRegistrar() {
        (void)tp_stable_register_privateuse1_hooks(&g_stable_hooks);
    }
};

MLUStableHooksRegistrar g_hooks_registrar;

#else

struct MLUHooks final : PrivateUse1HooksInterface {
    bool is_available() const override { return device_count() > 0; }
    int64_t device_count() const override { return mlu::device_count(); }
    int64_t current_device() const override { return mlu::current_device(); }
    void set_device(int64_t index) const override { mlu::set_device(static_cast<int>(index)); }
    void synchronize(int64_t index) const override {
        mlu::synchronize(index < 0 ? mlu::current_device() : static_cast<int>(index));
    }

    void copy_bytes(void* dst, const Device& dst_device, const void* src,
                    const Device& src_device, size_t nbytes) const override {
        const bool dst_mlu = dst_device.is_privateuse1();
        const bool src_mlu = src_device.is_privateuse1();
        if (dst_mlu && src_mlu) {
            const int dst_index = index_of(dst_device);
            const int src_index = index_of(src_device);
            if (dst_index == src_index) {
                copy_on_device(dst, src, nbytes, dst_index);
                return;
            }
            // Between two cards: through the host.
            std::unique_ptr<char[]> bounce(new char[nbytes]);
            copy_to_host(bounce.get(), src, nbytes, src_index);
            copy_to_device(dst, bounce.get(), nbytes, dst_index);
        } else if (dst_mlu) {
            copy_to_device(dst, src, nbytes, index_of(dst_device));
        } else if (src_mlu) {
            copy_to_host(dst, src, nbytes, index_of(src_device));
        } else {
            std::memcpy(dst, src, nbytes);
        }
    }

    std::pair<size_t, size_t> memory_info(int64_t index) const override {
        DeviceGuard guard(index < 0 ? mlu::current_device() : static_cast<int>(index));
        size_t free_bytes = 0, total_bytes = 0;
        TP_CNRT_CHECK(cnrtMemGetInfo(&free_bytes, &total_bytes));
        return {free_bytes, total_bytes};
    }
};

MLUHooks g_hooks;
REGISTER_PRIVATEUSE1_HOOKS(&g_hooks);

#endif

} // namespace

} // namespace mlu
} // namespace tensorplay
