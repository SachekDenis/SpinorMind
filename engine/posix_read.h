#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fcntl.h>
#include <unistd.h>

// Offset-based reads let OpenMP workers share a file descriptor.
inline void pread_exact(int fd, const char* path, uint64_t offset, void* dst, size_t size) {
    auto* out = static_cast<uint8_t*>(dst);
    const char* error = "unexpected end of file";
    constexpr auto max_offset = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    while (size > 0) {
        if (offset > max_offset) {
            error = "offset out of range";
            break;
        }

        const ssize_t bytes = pread(fd, out, std::min<size_t>(size, 1u << 28),
                                    static_cast<off_t>(offset));
        if (bytes < 0) {
            const int read_error = errno;
            if (read_error == EINTR) continue;
            error = std::strerror(read_error);
            break;
        }
        if (bytes == 0) break;
        out += bytes;
        offset += bytes;
        size -= bytes;
    }
    if (size > 0) {
        std::fprintf(stderr, "Failed to read %s at byte %llu: %s\n",
                     path, static_cast<unsigned long long>(offset), error);
        std::exit(EXIT_FAILURE);
    }
}
