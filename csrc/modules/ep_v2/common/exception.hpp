#pragma once

#include <cassert>
#include <exception>
#include <string>
#include <sstream>

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#ifndef EP_STATIC_ASSERT
#define EP_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

class EPException : public std::exception {
private:
    std::string message = {};

public:
    explicit EPException(const char* name, const char* file, const int line, const std::string& error) {
        std::stringstream ss;
        ss << name << " exception (" << file << ":" << line << "): " << error;
        message = ss.str();
    }

    const char* what() const noexcept override { return message.c_str(); }
};

#define EPExceptionWithLineInfo(name, message) EPException(name, __FILE__, __LINE__, message)

#ifndef EP_HOST_ASSERT
#define EP_HOST_ASSERT(cond)                                           \
    do {                                                               \
        if (not(cond)) {                                               \
            throw EPException("Assertion", __FILE__, __LINE__, #cond); \
        }                                                              \
    } while (0)
#endif

#ifndef EP_HOST_UNREACHABLE
#define EP_HOST_UNREACHABLE(reason) (throw EPException("Assertion", __FILE__, __LINE__, reason))
#endif

#ifndef EP_DEVICE_ASSERT
#define EP_DEVICE_ASSERT(cond)                                                                                              \
    do {                                                                                                                    \
        if (not(cond)) {                                                                                                    \
            sycl::ext::oneapi::experimental::printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
            assert(false);                                                                                                  \
        }                                                                                                                   \
    } while (0)
#endif

#ifndef EP_UNIFIED_ASSERT
#ifdef __SYCL_DEVICE_ONLY__
#define EP_UNIFIED_ASSERT(cond) EP_DEVICE_ASSERT(cond)
#else
#define EP_UNIFIED_ASSERT(cond) EP_HOST_ASSERT(cond)
#endif
#endif

#ifndef ZE_CHECK
#define ZE_CHECK(cmd)                                                             \
    do {                                                                          \
        const auto e = (cmd);                                                     \
        if (e != ZE_RESULT_SUCCESS) {                                             \
            std::stringstream ss;                                                 \
            ss << #cmd << " returned 0x" << std::hex << static_cast<uint32_t>(e); \
            throw EPException("Level Zero", __FILE__, __LINE__, ss.str());        \
        }                                                                         \
    } while (0)
#endif
