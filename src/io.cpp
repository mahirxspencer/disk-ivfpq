#include "ivfpq/io.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ivfpq {

void set_error(char* err, size_t err_cap, const char* fmt, ...) {
  if (err == nullptr || err_cap == 0) {
    return;
  }
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(err, err_cap, fmt, args);
  va_end(args);
  err[err_cap - 1] = '\0';
}

FileReader::~FileReader() { close(); }

void FileReader::close() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  size_ = 0;
}

bool FileReader::open(const char* path, char* err, size_t err_cap) noexcept {
  close();
  if (path == nullptr) {
    set_error(err, err_cap, "open: null path");
    return false;
  }
  int flags = O_RDONLY;
#if defined(O_CLOEXEC)
  flags |= O_CLOEXEC;
#endif
  const int fd = ::open(path, flags);
  if (fd < 0) {
    set_error(err, err_cap, "open('%s'): %s", path, std::strerror(errno));
    return false;
  }
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    set_error(err, err_cap, "fstat('%s'): %s", path, std::strerror(errno));
    ::close(fd);
    return false;
  }
  if (!S_ISREG(info.st_mode) || info.st_size < 0) {
    set_error(err, err_cap, "'%s': not a regular file", path);
    ::close(fd);
    return false;
  }
  fd_ = fd;
  size_ = static_cast<uint64_t>(info.st_size);
  return true;
}

bool FileReader::read_at(uint64_t offset, void* dst, size_t bytes, char* err,
                         size_t err_cap) const noexcept {
  if (bytes == 0) {
    return true;
  }
  if (fd_ < 0) {
    set_error(err, err_cap, "read_at: file is not open");
    return false;
  }
  if (offset > size_ || bytes > size_ - offset) {
    set_error(err, err_cap,
               "read_at: range [%llu, +%llu) exceeds file size %llu",
               static_cast<unsigned long long>(offset),
               static_cast<unsigned long long>(bytes),
               static_cast<unsigned long long>(size_));
    return false;
  }
  auto* out = static_cast<unsigned char*>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t got =
        ::pread(fd_, out + done, bytes - done, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      set_error(err, err_cap, "pread: %s", std::strerror(errno));
      return false;
    }
    if (got == 0) {
      set_error(err, err_cap, "pread: unexpected end of file");
      return false;
    }
    done += static_cast<size_t>(got);
  }
  return true;
}

}  // namespace ivfpq
