#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
#if defined(__GNUC__)
#define NEEDLE_FAST_API __attribute__((visibility("default")))
#else
#define NEEDLE_FAST_API
#endif
NEEDLE_FAST_API void* needle_fast_create(const char* cact_path);
NEEDLE_FAST_API void needle_fast_destroy(void* handle);
NEEDLE_FAST_API int needle_fast_reset(void* handle);
NEEDLE_FAST_API int needle_fast_step(void* handle, uint32_t token);
NEEDLE_FAST_API int needle_fast_step_allowed(
    void* handle, uint32_t token, const uint32_t* allowed, size_t allowed_count);
NEEDLE_FAST_API int needle_fast_prefill(
    void* handle, const uint32_t* tokens, size_t token_count,
    const uint32_t* allowed, size_t allowed_count);
NEEDLE_FAST_API const char* needle_fast_error(void* handle);
}
