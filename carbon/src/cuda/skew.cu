// Pages' skews on an NVIDIA GPU (carbon/cuda.h): the degrees and gain of carbon::find_skew (carbon/deskew.h), bit
// for bit, a batch of pages' angles scored together. Compiled with -fmad=false.
//
//   histogram  each page's 256 gray levels (a block's in shared memory, a warp's equal levels added once), back to
//              the host for Otsu's threshold and the ink's count, as find_skew finds them
//   rows       each page's rows' ink pixels (at most its threshold)
//   sample     a block a row: its ink pixels' indices in raster order (the page's rows before it summed, then the
//              row's running count), every step-th of them (index 0, step, 2 step, ...) a point from the centre
//   score      a block up to 8 tasks of one page (the page at an angle, on all its points or every fourth): each
//              point read once, its row on the page turned by each angle counted in shared memory (a warp's run of
//              equal rows added once: consecutive points are a row's run of ink), then each angle's counts' squares
//              summed. They are integers under 2^53 (at most 120,000 points, so a sum under 1.5e10): the double sum
//              find_skew makes, in any order.
// A point's row is find_skew's: y c - x s + mid in double arithmetic, each operation rounded on its own, truncated as
// cpu::skew_rows' cast. It is found first in float: within 2e-3 of the double (|x|, |y| < 6,000 and |r| < 12,000,
// the pages the kernel holds: the angle's sine and cosine rounded to float, then each product, the difference and
// the sum rounded), so where that is more than 1/128 from a whole number the double truncates to its floor; nearer
// one, the double is found as find_skew's. Negative rows clamp to 0 either way.
// The search's rounds are find_skew's, a launch each for the batch, the host choosing between their scores by
// find_skew's comparisons in its order: the level page, half degrees to 5 and whole degrees past them on every
// fourth point; the best whole degree's half degrees either side; then twentieths of a degree about the best. Each
// angle's sine and cosine are the host's, as find_skew's.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "carbon/cuda.h"
#include "carbon/deskew.h"
#include "carbon/error.h"
#include "buffer.h"

namespace carbon::cuda {

namespace {

using mem::check;
using mem::DeviceArray;
using mem::PinnedArray;

constexpr double kPi = 3.14159265358979323846;  // find_skew's
constexpr double kNarrow = 5.0;
constexpr int64_t kMaxPoints = 120000;  // find_skew samples fewer: ink / max(1, ink / 60000)
constexpr int kThreads = 256;
constexpr int kHistBlocks = 16;  // a page's histogram's blocks
constexpr int kMaxRows = 12000;  // a score's counts in 48 KB of shared memory; a page wider is searched on the CPU
constexpr float kNearWhole = 1.0f / 128;  // a float row nearer a whole number than this is found in double
constexpr int kMaxAngles = 8;            // a score block's tasks at most

struct Job {        // a page of the batch
  int64_t img;      // its first byte among the batch's pixels (its rows packed, w apart)
  int64_t row0;     // its first row among the batch's rows
  int64_t pts;      // its first point among the batch's points
  int64_t step, n;  // every step-th ink pixel a point; n points (0: not searched)
  int32_t w, h, t, rows;
  double cx, cy, mid;
};

struct Task {  // a page at an angle
  int32_t job, every;  // every point (1) or every fourth (4, the wide search's)
  double c, s;
};

struct Block {  // a score_kernel block: tasks [first, first + count), of one job and one `every`
  int32_t first, count;
};

__global__ void histogram_kernel(const uint8_t* px, const Job* jobs, unsigned long long* hist) {
  __shared__ unsigned int part[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) part[i] = 0;
  __syncthreads();
  const Job& j = jobs[blockIdx.y];
  const uint8_t* img = px + j.img;
  const int64_t n = static_cast<int64_t>(j.w) * j.h;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t base = static_cast<int64_t>(blockIdx.x) * blockDim.x; base < n; base += step) {
    const int64_t i = base + threadIdx.x;
    const bool in = i < n;
    const int v = in ? img[i] : -1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers = __match_any_sync(0xffffffffu, v);
    if (in && (threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&part[v], static_cast<unsigned>(__popc(peers)));
#else
    if (in) atomicAdd(&part[v], 1u);
#endif
  }
  __syncthreads();
  unsigned long long* h = hist + static_cast<int64_t>(blockIdx.y) * 256;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    if (part[i]) atomicAdd(&h[i], static_cast<unsigned long long>(part[i]));
  }
}

// The block's sum of v (every thread's), in every thread.
template <class T>
__device__ T block_sum(T v, T* shared) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  T total = 0;
  for (int i = 0; i < warps; ++i) total += shared[i];
  return total;
}

__global__ void row_ink_kernel(const uint8_t* px, const Job* jobs, int* row_ink) {
  __shared__ int warps[32];
  const Job& j = jobs[blockIdx.y];
  if (static_cast<int>(blockIdx.x) >= j.h || j.n == 0) return;  // the whole block
  const uint8_t* row = px + j.img + static_cast<int64_t>(blockIdx.x) * j.w;
  int n = 0;
  for (int x = threadIdx.x; x < j.w; x += blockDim.x) n += row[x] <= j.t;
  n = block_sum(n, warps);
  if (threadIdx.x == 0) row_ink[j.row0 + blockIdx.x] = n;
}

// A block a row: its ink pixels' indices among its page's in raster order, and every step-th of them a point.
__global__ void sample_kernel(const uint8_t* px, const Job* jobs, const int* row_ink, float2* pts) {
  __shared__ long long warps64[32];
  __shared__ int warps[32];
  const Job& j = jobs[blockIdx.y];
  const int y = blockIdx.x;
  if (y >= j.h || j.n == 0) return;  // the whole block
  long long before = 0;  // the ink of the page's rows above
  for (int i = threadIdx.x; i < y; i += blockDim.x) before += row_ink[j.row0 + i];
  long long first = block_sum(before, warps64);
  const uint8_t* row = px + j.img + static_cast<int64_t>(y) * j.w;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n_warps = blockDim.x >> 5;
  const float fy = static_cast<float>(static_cast<double>(y) - j.cy);
  for (int base = 0; base < j.w; base += blockDim.x) {
    const int x = base + threadIdx.x;
    const bool ink = x < j.w && row[x] <= j.t;
    const unsigned mask = __ballot_sync(0xffffffffu, ink);
    __syncthreads();  // warps[] free again (the last chunk's reads done)
    if (lane == 0) warps[warp] = __popc(mask);
    __syncthreads();
    long long at = first;  // this lane's ink pixel's index: the chunk's before it, the warp's lanes before it
    for (int i = 0; i < warp; ++i) at += warps[i];
    at += __popc(mask & ((1u << lane) - 1u));
    if (ink && at % j.step == 0) {
      pts[j.pts + at / j.step] = make_float2(static_cast<float>(static_cast<double>(x) - j.cx), fy);
    }
    for (int i = 0; i < n_warps; ++i) first += warps[i];
  }
}

// A block a run of tasks of one page: its points' rows on the page turned by each task's angle, counted, and each
// angle's counts' squares summed. count holds `count` rows of j.rows counts (the launch's shared memory: as many as
// its widest block's).
__global__ void score_kernel(const float2* pts, const Job* jobs, const Task* tasks, const Block* blocks,
                             unsigned long long* scores) {
  extern __shared__ int count[];
  __shared__ unsigned long long warps[32];
  const Block bl = blocks[blockIdx.x];
  const Task t0 = tasks[bl.first];
  const Job& j = jobs[t0.job];
  const int rows = j.rows, last = rows - 1, every = t0.every, lane = threadIdx.x & 31;
  const double mid = j.mid;
  const float midf = static_cast<float>(mid);
  double c[kMaxAngles], s[kMaxAngles];
  float cf[kMaxAngles], sf[kMaxAngles];
#pragma unroll
  for (int k = 0; k < kMaxAngles; ++k) {
    const Task t = tasks[bl.first + (k < bl.count ? k : 0)];
    c[k] = t.c;
    s[k] = t.s;
    cf[k] = static_cast<float>(t.c);
    sf[k] = static_cast<float>(t.s);
  }
  for (int i = threadIdx.x; i < bl.count * rows; i += blockDim.x) count[i] = 0;
  __syncthreads();
  const int m = static_cast<int>((j.n + every - 1) / every);  // the points read: 0, every, 2 every, ...
  const float2* p = pts + j.pts;
  for (int base = 0; base < m; base += blockDim.x) {
    const int q = base + threadIdx.x;
    const bool in = q < m;
    const float2 xy = in ? p[static_cast<int64_t>(q) * every] : make_float2(0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < kMaxAngles; ++k) {
      if (k >= bl.count) break;  // the block's own: every lane alike
      int v = -1;
      if (in) {
        const float rf = __fadd_rn(__fsub_rn(__fmul_rn(xy.y, cf[k]), __fmul_rn(xy.x, sf[k])), midf);
        const float fl = floorf(rf);
        const float fr = rf - fl;
        if (fr > kNearWhole && fr < 1.0f - kNearWhole) {
          v = static_cast<int>(fl);
        } else {  // cpu::skew_rows' row: y c - x s + mid, each operation rounded, truncated as a cast
          const double r = __dadd_rn(__dsub_rn(__dmul_rn(static_cast<double>(xy.y), c[k]),
                                               __dmul_rn(static_cast<double>(xy.x), s[k])),
                                     mid);
          v = __double2int_rz(r);
        }
        v = v < 0 ? 0 : v > last ? last : v;
      }
      // the warp's runs of equal rows: each run's first lane adds its length
      const int prev = __shfl_up_sync(0xffffffffu, v, 1);
      const bool head = lane == 0 || v != prev;
      const unsigned heads = __ballot_sync(0xffffffffu, head);
      if (head && v >= 0) {
        const unsigned later = lane == 31 ? 0u : heads >> (lane + 1);
        atomicAdd(&count[k * rows + v], later ? __ffs(later) : 32 - lane);
      }
    }
  }
  __syncthreads();
  for (int k = 0; k < bl.count; ++k) {
    unsigned long long sum = 0;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
      const unsigned long long n = static_cast<unsigned>(count[k * rows + i]);
      sum += n * n;
    }
    sum = block_sum(sum, warps);
    if (threadIdx.x == 0) scores[bl.first + k] = sum;
  }
}

// find_skew's threshold (deskew.cpp's otsu): the gray level that splits the histogram best into ink and paper.
int otsu(const std::array<int64_t, 256>& hist, int64_t total) {
  double sum = 0;
  for (int i = 0; i < 256; ++i) sum += static_cast<double>(i) * hist[i];
  double sum_b = 0, best = -1;
  int64_t w_b = 0;
  int t = 128;
  for (int i = 0; i < 256; ++i) {
    w_b += hist[i];
    if (w_b == 0) continue;
    const int64_t w_f = total - w_b;
    if (w_f == 0) break;
    sum_b += static_cast<double>(i) * hist[i];
    const double m_b = sum_b / w_b, m_f = (sum - sum_b) / w_f;
    const double between = static_cast<double>(w_b) * w_f * (m_b - m_f) * (m_b - m_f);
    if (between > best) {
      best = between;
      t = i;
    }
  }
  return t;
}

Task task(int32_t job, double degrees, int32_t every) {
  const double r = degrees * kPi / 180.0;  // Points::score's
  return {job, every, std::cos(r), std::sin(r)};
}

// One page's search on the host: find_skew's best so far and the angles of the round under way.
struct Search {
  double level = 0, best = 0, best_score = 0;
  size_t first = 0;  // its first task in the round
  std::vector<double> deg;
};

}  // namespace

// A kept buffer at least `bytes`, grown by half again past its size where it grows, so a run of larger batches
// reallocates a few times, not once a batch: each reallocation (cudaFree, cudaFreeHost and their allocations) holds
// the driver's lock against the other stages' calls, and cudaFree waits for the device.
template <class Buffer>
static void grow(Buffer& b, size_t bytes) {
  if (bytes > b.size()) b.reserve(std::max(bytes, b.size() + b.size() / 2));
}

struct SkewSearch::Impl {
  DeviceArray px, jobs, tasks, blocks, hist, row_ink, pts, scores;
  // the pages up; the jobs up; a round's tasks up; the histograms and scores back. Each is written again only after
  // a wait for the stream past the copy that last read it (the jobs go up twice a call, a wait between them).
  PinnedArray px_up, jobs_up, tasks_up, blocks_up, back;
  int sms = 0;  // the device's multiprocessors

  // A table up through its pinned buffer.
  template <class T>
  static void up(DeviceArray& to, PinnedArray& via, const std::vector<T>& from, cudaStream_t s) {
    const size_t bytes = from.size() * sizeof(T);
    if (bytes == 0) return;
    grow(via, bytes);
    grow(to, bytes);
    std::memcpy(via.as<uint8_t>(), from.data(), bytes);
    check(cudaMemcpyAsync(to.as<void>(), via.as<void>(), bytes, cudaMemcpyHostToDevice, s), "copy to device");
  }
  // The tasks' scores, the host waiting for them. The tasks of a job and an `every` run together are scored in
  // blocks of up to `per` of them: as many as the shared memory holds of the widest page's rows (8 at most), fewer
  // where that would leave the multiprocessors without two blocks each.
  std::vector<double> score(const std::vector<Task>& t, int max_rows, cudaStream_t s) {
    std::vector<double> out(t.size());
    if (t.empty()) return out;
    if (sms == 0) {
      int device = 0;
      check(cudaGetDevice(&device), "cudaGetDevice");
      check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    }
    const int fit = std::clamp(kMaxRows / max_rows, 1, kMaxAngles);
    const int spread = static_cast<int>((t.size() + 2 * sms - 1) / (2 * static_cast<size_t>(sms)));
    const int per = std::clamp(spread, 1, fit);
    std::vector<Block> b;
    for (size_t i = 0; i < t.size();) {
      size_t e = i + 1;
      while (e < t.size() && e - i < static_cast<size_t>(per) && t[e].job == t[i].job && t[e].every == t[i].every) ++e;
      b.push_back({static_cast<int32_t>(i), static_cast<int32_t>(e - i)});
      i = e;
    }
    up(tasks, tasks_up, t, s);
    up(blocks, blocks_up, b, s);
    grow(scores, t.size() * sizeof(unsigned long long));
    grow(back, t.size() * sizeof(unsigned long long));
    score_kernel<<<static_cast<unsigned>(b.size()), kThreads, static_cast<size_t>(per) * max_rows * sizeof(int), s>>>(
        pts.as<float2>(), jobs.as<Job>(), tasks.as<Task>(), blocks.as<Block>(), scores.as<unsigned long long>());
    check(cudaGetLastError(), "cuda::SkewSearch score");
    check(cudaMemcpyAsync(back.as<void>(), scores.as<void>(), t.size() * sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost, s),
          "copy to host");
    check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    for (size_t i = 0; i < t.size(); ++i) out[i] = static_cast<double>(back.as<unsigned long long>()[i]);
    return out;
  }
};

SkewSearch::SkewSearch() : impl_(std::make_unique<Impl>()) {}
SkewSearch::~SkewSearch() = default;

bool find_skew_fits(int width, int height) {
  return static_cast<int>(std::ceil(std::hypot(width, height))) + 2 <= kMaxRows;
}

std::vector<Skew> SkewSearch::find(std::span<const GrayView> pages, double max_degrees, void* stream) {
  Impl& d = *impl_;
  const auto s = static_cast<cudaStream_t>(stream);
  std::vector<Skew> out(pages.size());
  // the pages searched here: big enough for find_skew to search, small enough for the kernel (else the CPU's)
  std::vector<size_t> on;
  for (size_t i = 0; i < pages.size(); ++i) {
    const GrayView& p = pages[i];
    if (p.width < 16 || p.height < 16) continue;
    if (!find_skew_fits(p.width, p.height)) {
      out[i] = carbon::find_skew(p, max_degrees);
      continue;
    }
    on.push_back(i);
  }
  if (on.empty()) return out;
  const int n_jobs = static_cast<int>(on.size());
  std::vector<Job> jobs(on.size());
  int64_t bytes = 0, rows = 0;
  int max_h = 0;
  for (size_t k = 0; k < on.size(); ++k) {
    const GrayView& p = pages[on[k]];
    Job& j = jobs[k];
    j.img = bytes;
    j.row0 = rows;
    j.w = p.width;
    j.h = p.height;
    j.rows = static_cast<int>(std::ceil(std::hypot(p.width, p.height))) + 2;  // find_skew's
    j.cx = p.width / 2.0;
    j.cy = p.height / 2.0;
    j.mid = j.rows / 2.0;
    bytes += (static_cast<int64_t>(p.width) * p.height + 15) / 16 * 16;
    rows += p.height;
    max_h = std::max(max_h, p.height);
  }
  // the pages up, their rows packed, in one copy
  grow(d.px_up, static_cast<size_t>(bytes));
  grow(d.px, static_cast<size_t>(bytes));
  for (size_t k = 0; k < on.size(); ++k) {
    const GrayView& p = pages[on[k]];
    uint8_t* to = d.px_up.as<uint8_t>() + jobs[k].img;
    for (int y = 0; y < p.height; ++y) {
      std::memcpy(to + static_cast<int64_t>(y) * p.width, p.data + static_cast<int64_t>(y) * p.stride, p.width);
    }
  }
  check(cudaMemcpyAsync(d.px.as<void>(), d.px_up.as<void>(), static_cast<size_t>(bytes), cudaMemcpyHostToDevice, s),
        "copy to device");
  d.up(d.jobs, d.jobs_up, jobs, s);
  // the histograms, and from them find_skew's threshold and ink
  const size_t hist_bytes = on.size() * 256 * sizeof(unsigned long long);
  grow(d.hist, hist_bytes);
  grow(d.back, hist_bytes);
  check(cudaMemsetAsync(d.hist.as<void>(), 0, hist_bytes, s), "cudaMemsetAsync");
  histogram_kernel<<<dim3(kHistBlocks, n_jobs), kThreads, 0, s>>>(d.px.as<uint8_t>(), d.jobs.as<Job>(),
                                                                    d.hist.as<unsigned long long>());
  check(cudaGetLastError(), "cuda::SkewSearch histogram");
  check(cudaMemcpyAsync(d.back.as<void>(), d.hist.as<void>(), hist_bytes, cudaMemcpyDeviceToHost, s), "copy to host");
  check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
  int64_t points = 0;
  int max_rows = 0;
  std::vector<size_t> active;  // the jobs searched past the threshold
  for (size_t k = 0; k < on.size(); ++k) {
    Job& j = jobs[k];
    std::array<int64_t, 256> hist{};
    const unsigned long long* h = d.back.as<unsigned long long>() + k * 256;
    for (int i = 0; i < 256; ++i) hist[i] = static_cast<int64_t>(h[i]);
    const int64_t total = static_cast<int64_t>(j.w) * j.h;
    j.t = otsu(hist, total);
    int64_t ink = 0;
    for (int i = 0; i <= j.t; ++i) ink += hist[i];
    j.n = 0;
    j.step = 1;
    j.pts = points;
    if (ink < 64 || ink > total / 2) continue;  // blank, or not text: find_skew's level page
    j.step = std::max<int64_t>(1, ink / 60000);
    j.n = (ink - 1) / j.step + 1;
    if (j.n > kMaxPoints) throw Error("cuda::SkewSearch: more points than find_skew samples");
    points += j.n;
    max_rows = std::max(max_rows, j.rows);
    active.push_back(k);
  }
  if (active.empty()) return out;
  // the points
  d.up(d.jobs, d.jobs_up, jobs, s);
  grow(d.row_ink, static_cast<size_t>(rows) * sizeof(int));
  grow(d.pts, static_cast<size_t>(points) * sizeof(float2));
  row_ink_kernel<<<dim3(max_h, n_jobs), kThreads, 0, s>>>(d.px.as<uint8_t>(), d.jobs.as<Job>(), d.row_ink.as<int>());
  check(cudaGetLastError(), "cuda::SkewSearch rows");
  sample_kernel<<<dim3(max_h, n_jobs), kThreads, 0, s>>>(d.px.as<uint8_t>(), d.jobs.as<Job>(), d.row_ink.as<int>(),
                                                         d.pts.as<float2>());
  check(cudaGetLastError(), "cuda::SkewSearch sample");
  // find_skew's first round, every page's together: the level page, the narrow search, the wide one
  std::vector<double> first_deg{0};
  std::vector<int32_t> first_every{1};
  const double near = std::min(max_degrees, kNarrow);
  for (double v = -near; v <= near + 1e-9; v += 0.5) first_deg.push_back(v), first_every.push_back(1);
  const size_t narrow_end = first_deg.size();
  const double edge = std::floor(max_degrees);
  if (max_degrees > kNarrow) {
    for (double v = -edge; v <= edge + 1e-9; v += 1.0) {
      if (std::abs(v) <= kNarrow + 1e-9) continue;
      first_deg.push_back(v), first_every.push_back(4);
    }
  }
  std::vector<Task> first;
  for (size_t i = 0; i < first_deg.size(); ++i) first.push_back(task(0, first_deg[i], first_every[i]));
  std::vector<Task> tasks;
  for (const size_t k : active) {
    for (Task t : first) {
      t.job = static_cast<int32_t>(k);
      tasks.push_back(t);
    }
  }
  const std::vector<double> v = d.score(tasks, max_rows, s);
  std::vector<Search> search(active.size());
  for (size_t a = 0; a < active.size(); ++a) {
    Search& r = search[a];
    const double* sc = v.data() + a * first_deg.size();
    r.level = sc[0];
    r.best = 0;
    r.best_score = r.level;
    for (size_t i = 1; i < narrow_end; ++i) {
      if (sc[i] > r.best_score) {
        r.best_score = sc[i];
        r.best = first_deg[i];
      }
    }
    if (max_degrees > kNarrow) {
      double wide = 0, wide_score = -1;
      for (size_t i = narrow_end; i < first_deg.size(); ++i) {
        if (sc[i] > wide_score) {
          wide_score = sc[i];
          wide = first_deg[i];
        }
      }
      // a best at the search's edge is no peak of its own: no wide angle then
      if (std::abs(wide) < edge - 1e-9) {
        for (double g = wide - 0.5; g <= wide + 0.5 + 1e-9; g += 0.5) {
          if (std::abs(g) > max_degrees + 1e-9) continue;
          r.deg.push_back(g);
        }
      }
    }
  }
  // a round of each page's own angles (r.deg) on every point, each better score its best, in find_skew's order
  const auto round = [&] {
    tasks.clear();
    for (size_t a = 0; a < active.size(); ++a) {
      search[a].first = tasks.size();
      for (const double g : search[a].deg) tasks.push_back(task(static_cast<int32_t>(active[a]), g, 1));
    }
    const std::vector<double> u = d.score(tasks, max_rows, s);
    for (Search& r : search) {
      for (size_t i = 0; i < r.deg.size(); ++i) {
        if (u[r.first + i] > r.best_score) {
          r.best_score = u[r.first + i];
          r.best = r.deg[i];
        }
      }
    }
  };
  round();  // the wide best's half degrees either side, for the pages that have one
  for (Search& r : search) {  // then twentieths of a degree about each page's best
    const double coarse = r.best;
    r.deg.clear();
    for (double g = coarse - 0.5; g <= coarse + 0.5 + 1e-9; g += 0.05) {
      if (std::abs(g) > max_degrees + 1e-9) continue;
      r.deg.push_back(g);
    }
  }
  round();
  for (size_t a = 0; a < active.size(); ++a) {
    Skew& o = out[on[active[a]]];
    o.degrees = std::round(search[a].best * 100) / 100;
    o.gain = search[a].level > 0 ? search[a].best_score / search[a].level : 1;
  }
  return out;
}

Skew find_skew(const GrayView& page, double max_degrees, void* stream) {
  SkewSearch search;
  return search.find(std::span<const GrayView>(&page, 1), max_degrees, stream)[0];
}

}  // namespace carbon::cuda
