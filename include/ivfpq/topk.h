// Fixed-capacity top-k set. Allocation happens once at construction; push()
// only touches the pre-allocated array, so the search loop performs no heap
// traffic.
#pragma once

#include <cstdint>

namespace ivfpq {

struct Candidate {
  float dist2;
  uint32_t id;
};

// Keeps the k best candidates ordered by (dist2 ascending, id ascending). The
// internal structure is a max-heap whose root (items_[0]) is the worst retained
// candidate, which is exactly the entry a full set compares against.
class TopK {
 public:
  explicit TopK(uint32_t k) noexcept;
  ~TopK();

  TopK(const TopK&) = delete;
  TopK& operator=(const TopK&) = delete;

  void reset() noexcept { size_ = 0; }

  // Returns true when the candidate entered the retained set.
  bool push(uint32_t id, float dist2) noexcept;

  uint32_t size() const noexcept { return size_; }
  uint32_t k() const noexcept { return k_; }

  // Sorts the retained candidates by (dist2, id). Call before reading `data()`.
  void sort() noexcept;

  const Candidate* data() const noexcept { return items_; }

 private:
  void sift_up(uint32_t index) noexcept;
  void sift_down(uint32_t index) noexcept;

  uint32_t k_ = 0;
  uint32_t size_ = 0;
  Candidate* items_ = nullptr;
};

}  // namespace ivfpq
