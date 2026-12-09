#include "ivfpq/format.h"

namespace ivfpq {

bool host_is_little_endian() noexcept {
  const uint16_t probe = 1;
  return *reinterpret_cast<const unsigned char*>(&probe) == 1;
}

const char* section_kind_name(SectionKind kind) noexcept {
  switch (kind) {
    case SectionKind::kFp32Matrix:
      return "fp32_matrix";
    case SectionKind::kU8Matrix:
      return "u8_matrix";
    case SectionKind::kU32Vector:
      return "u32_vector";
    case SectionKind::kClusterIndex:
      return "cluster_index";
    case SectionKind::kText:
      return "text";
    case SectionKind::kU8MatrixPadded:
      return "u8_matrix_padded";
    case SectionKind::kU32VectorPadded:
      return "u32_vector_padded";
  }
  return "unknown";
}

}  // namespace ivfpq
