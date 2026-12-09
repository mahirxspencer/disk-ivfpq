// Offline IVF-PQ trainer: the C++ counterpart of the oracle's training half
// (`scripts/gen_data.py`), so an arbitrary corpus can become a train bundle
// instead of only the generator's synthetic one.
//
// The arithmetic is the scans': every assignment and every code is the
// nearest centroid by the sequential FP32 sum over `d = 0..dim-1` of
// `(x[d] - c[d])^2`. That is what makes the result checkable rather than
// statistical: the acceptance re-derives the bundle's centroids from its own
// assignments and its codes from its own codebook, bit for bit, with
// `np.cumsum` in numpy.
//
// The schedule is the oracle's: k-means++ initialisation, up to `iterations`
// Lloyd passes with farthest-point reseeding of empty clusters, then one final
// assignment/mean pass whose output is the bundle. That last pass is what a
// bundle promises, because it is what survives FP32 ties: every centroid is
// exactly the float64 mean of the rows its assignment names, so the
// acceptance recomputes the centroids from the bundle's own assignments and
// the codes from its own codebook. (The assignment is the nearest centroid
// of the pass *before* that mean; a row can be one FP32 rounding away from a
// tie, so nearest-ness is a property of each pass, not of the stored pair.)
// The PQ codebook is one k-means per subspace over that subspace's raw
// coordinates (the oracle does not train on IVF residuals), and the codes are
// then the per-subspace nearest entries. SplitMix64 seeded by `--seed` is the
// one RNG (src/train.cpp), so a corpus and a seed always produce the same
// bytes.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/dataset.h"
#include "ivfpq/mem.h"

namespace ivfpq {

// Parsing bounds, shared by the flag parser and the trainer's own checks.
inline constexpr uint32_t kMaxTrainNlist = 65536;
inline constexpr uint32_t kMaxTrainSubspaces = 65536;
inline constexpr uint32_t kMaxTrainIterations = 10000;

struct TrainConfig {
  uint32_t nlist = 256;         // IVF clusters, 1..kMaxTrainNlist and <= ntotal
  uint32_t m = 16;              // PQ subspaces, must divide dim
  uint32_t kpq = 256;           // codebook entries per subspace, 1..256
  uint32_t iterations = 15;     // IVF Lloyd passes
  uint32_t pq_iterations = 10;  // PQ Lloyd passes per subspace
  uint64_t seed = 7;            // SplitMix64 seed
};

// The trainer's working set in bytes on top of an already loaded corpus,
// every buffer 64-byte rounded like `alloc_aligned`: the four output tables,
// the subspace copy and PQ labels held across the PQ loop, the larger of the
// IVF and PQ k-means scratches (the two runs do not overlap), and the
// empty-cluster order. The scratch layout has one description,
// `workspace_bytes` in src/train.cpp, which both the budget and the run
// read. The tool adds this and the loader overhead to the payload to decide
// `--ram-budget-mb` from the header, before the corpus is read.
uint64_t training_bytes(uint64_t ntotal, uint32_t dim, uint32_t nlist, uint32_t m,
                        uint32_t kpq) noexcept;

struct TrainResult {
  AlignedBuf<float> centroids;       // nlist x dim, row-major
  AlignedBuf<uint32_t> assignments;  // ntotal
  AlignedBuf<float> codebook;        // m * kpq x dsub, subspace j at j*kpq*dsub
  AlignedBuf<uint8_t> codes;         // ntotal x m, row-major like the bundle
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint32_t nlist = 0;
  uint32_t m = 0;
  uint32_t kpq = 0;
  uint32_t dsub = 0;
  uint64_t ivf_passes = 0;     // Lloyd passes the IVF run actually made
  uint64_t pq_passes = 0;      // the same, summed over the subspaces
  double ivf_objective = 0.0;  // mean final squared-L2 to the assigned centroid
  double pq_objective = 0.0;   // mean of the per-subspace PQ means
};

// Trains the four tables from a loaded corpus. Every shape is validated here
// (nlist <= ntotal, m divides dim, 1 <= kpq <= 256, iteration bounds), so a
// bad configuration fails before the tables are allocated.
bool train_tables(const VectorSet& vectors, const TrainConfig& config, TrainResult* out,
                  char* err, size_t err_cap) noexcept;

}  // namespace ivfpq
