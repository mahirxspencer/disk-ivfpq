#include "ivfpq/topk.h"

#include <algorithm>
#include <cstdlib>

namespace ivfpq {
namespace {

// Strictly worse: larger distance, or equal distance with a larger id. This is
// the ordering the heap keeps at its root, so ties are broken deterministically
// exactly as the generator breaks them.
inline bool worse(const Candidate& a, const Candidate& b) noexcept {
  return a.dist2 > b.dist2 || (a.dist2 == b.dist2 && a.id > b.id);
}

}  // namespace

TopK::TopK(uint32_t k) noexcept : k_(k == 0 ? 0 : k) {
  if (k_ == 0) {
    return;
  }
  items_ = static_cast<Candidate*>(std::malloc(sizeof(Candidate) * k_));
  if (items_ == nullptr) {
    k_ = 0;
  }
}

TopK::~TopK() {
  std::free(items_);
  items_ = nullptr;
}

bool TopK::push(uint32_t id, float dist2) noexcept {
  if (items_ == nullptr || k_ == 0) {
    return false;
  }
  const Candidate candidate{dist2, id};
  if (size_ < k_) {
    items_[size_] = candidate;
    ++size_;
    sift_up(size_ - 1);
    return true;
  }
  if (!worse(items_[0], candidate)) {
    return false;
  }
  items_[0] = candidate;
  sift_down(0);
  return true;
}

void TopK::sort() noexcept {
  std::sort(items_, items_ + size_, [](const Candidate& a, const Candidate& b) noexcept {
    return a.dist2 < b.dist2 || (a.dist2 == b.dist2 && a.id < b.id);
  });
}

void TopK::sift_up(uint32_t index) noexcept {
  while (index > 0) {
    const uint32_t parent = (index - 1) / 2;
    if (!worse(items_[index], items_[parent])) {
      break;
    }
    const Candidate tmp = items_[index];
    items_[index] = items_[parent];
    items_[parent] = tmp;
    index = parent;
  }
}

void TopK::sift_down(uint32_t index) noexcept {
  for (;;) {
    const uint32_t left = index * 2 + 1;
    if (left >= size_) {
      return;
    }
    uint32_t worst_child = left;
    const uint32_t right = left + 1;
    if (right < size_ && worse(items_[right], items_[left])) {
      worst_child = right;
    }
    if (!worse(items_[worst_child], items_[index])) {
      return;
    }
    const Candidate tmp = items_[index];
    items_[index] = items_[worst_child];
    items_[worst_child] = tmp;
    index = worst_child;
  }
}

}  // namespace ivfpq
