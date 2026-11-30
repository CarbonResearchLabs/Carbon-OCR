// Pages' skews on the GPU (carbon::cuda::SkewSearch and find_skew, carbon/src/cuda/skew.cu) against
// carbon::find_skew's: the same degrees and gain, bit for bit, on text pages turned by angles inside and past the
// narrow search, at several search widths, with many ink pixels (every step-th sampled) and few, blank, dark and
// tiny pages, a view whose rows are not packed, the widest page the kernel holds and one past it, batches of them
// mixed (a search's buffers grown and used again), and from several threads at once. Skipped without a GPU.
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "carbon/cuda.h"
#include "carbon/deskew.h"
#include "carbon/image.h"

namespace carbon {
namespace {

// rows of "words", dark bars `bar` px high and of varied widths, on paper, `gap` px between rows
GrayImage text_page(int w, int h, int bar, int gap, uint8_t ink, uint8_t paper, uint32_t seed) {
  GrayImage p;
  p.width = w;
  p.height = h;
  p.pixels.assign(static_cast<size_t>(w) * h, paper);
  auto next = [&] { return (seed = seed * 1103515245u + 12345u) >> 16; };
  for (int y0 = h / 12; y0 + bar < h - h / 12; y0 += bar + gap) {
    for (int x = w / 10; x < w - w / 10;) {
      const int bw = 20 + static_cast<int>(next() % 70);
      for (int y = y0; y < y0 + bar; ++y) {
        for (int xx = x; xx < std::min(w - w / 10, x + bw); ++xx) p.pixels[static_cast<size_t>(y) * w + xx] = ink;
      }
      x += bw + 12;
    }
  }
  return p;
}

GrayImage filled(int w, int h, uint8_t v) {
  GrayImage p;
  p.width = w;
  p.height = h;
  p.pixels.assign(static_cast<size_t>(w) * h, v);
  return p;
}

struct Stream {
  cudaStream_t s = nullptr;
  Stream() { EXPECT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess); }
  ~Stream() { cudaStreamDestroy(s); }
};

void expect_same(const GrayView& page, double max_degrees, cudaStream_t s, const std::string& what) {
  const Skew want = find_skew(page, max_degrees);
  const Skew got = cuda::find_skew(page, max_degrees, s);
  EXPECT_EQ(got.degrees, want.degrees) << what << " max " << max_degrees;
  EXPECT_EQ(got.gain, want.gain) << what << " max " << max_degrees;
}

TEST(CudaSkew, FindsTheSkewTheCpuFinds) {
  if (!cuda::available()) GTEST_SKIP() << "no CUDA device";
  Stream st;
  const GrayImage level = text_page(900, 700, 12, 24, 20, 250, 7);
  // a page at the detector's scale with ink enough that every step-th pixel is sampled (thick bars, thin gaps)
  const GrayImage dense = text_page(1024, 792, 22, 10, 40, 235, 11);
  int checked = 0;
  for (const GrayImage* base : {&level, &dense}) {
    for (const double angle : {0.0, 3.0, -1.5, 0.7, -4.2, 4.95, -7.0, 12.5, -30.0, 44.0, -44.6}) {
      const GrayImage turned = angle == 0 ? *base : rotate_page(base->view(), angle);
      for (const double max_degrees : {45.0, 5.0, 2.3, 0.0}) {
        expect_same(turned.view(), max_degrees, st.s, std::to_string(base->width) + " turned " + std::to_string(angle));
        ++checked;
      }
    }
  }
  // the page search find_skew passes over: blank, more ink than paper, too small, noise
  expect_same(filled(300, 200, 255).view(), 45, st.s, "blank");
  expect_same(filled(300, 200, 10).view(), 45, st.s, "dark");
  expect_same(filled(15, 400, 30).view(), 45, st.s, "narrow");
  GrayImage noise = filled(640, 480, 0);
  std::mt19937 rng(3);
  for (uint8_t& v : noise.pixels) v = static_cast<uint8_t>(rng());
  expect_same(noise.view(), 45, st.s, "noise");
  // a view whose rows are not packed: the middle of a wider page
  const GrayImage wide = text_page(1200, 700, 12, 24, 20, 250, 5);
  const GrayImage wide_turned = rotate_page(wide.view(), 2.2);
  GrayView part = wide_turned.view();
  part.data += 150;
  part.width = 900;
  expect_same(part, 45, st.s, "strided view");
  EXPECT_GT(checked, 80);
}

// The widest page the kernel's shared memory holds is searched on the GPU, one past it on the CPU: both find_skew's.
TEST(CudaSkew, SearchesPagesPastTheKernelsRowsOnTheCpu) {
  if (!cuda::available()) GTEST_SKIP() << "no CUDA device";
  Stream st;
  EXPECT_TRUE(cuda::find_skew_fits(11990, 40));
  EXPECT_FALSE(cuda::find_skew_fits(12000, 40));
  for (const int w : {11990, 12000}) {
    const GrayImage strip = rotate_page(text_page(w, 160, 12, 24, 20, 250, 9).view(), -1.2);
    expect_same(strip.view(), 45, st.s, "strip " + std::to_string(w));
  }
}

// Batches of every kind of page above, of several sizes, through one search one after another: each page's skew is
// find_skew's, whatever the batch around it (a page the kernel cannot hold searched on the CPU among them).
TEST(CudaSkew, SearchesBatchesAsPageByPage) {
  if (!cuda::available()) GTEST_SKIP() << "no CUDA device";
  Stream st;
  std::vector<GrayImage> kept;
  const GrayImage level = text_page(900, 700, 12, 24, 20, 250, 7);
  for (const double a : {0.0, 2.5, -3.75, 9.0, -21.0}) kept.push_back(a == 0 ? level : rotate_page(level.view(), a));
  kept.push_back(rotate_page(text_page(1024, 792, 22, 10, 40, 235, 11).view(), 1.3));  // every step-th sampled
  kept.push_back(rotate_page(text_page(600, 1024, 10, 20, 0, 255, 3).view(), -0.6));    // tall
  kept.push_back(filled(300, 200, 255));                                                // blank
  kept.push_back(filled(300, 200, 10));                                                 // dark
  kept.push_back(filled(15, 400, 30));                                                  // too narrow to search
  kept.push_back(rotate_page(text_page(12000, 160, 12, 24, 20, 250, 9).view(), -1.2));  // past the kernel: the CPU's
  const GrayImage wide = rotate_page(text_page(1200, 700, 12, 24, 20, 250, 5).view(), 2.2);
  std::vector<GrayView> all;
  for (const GrayImage& g : kept) all.push_back(g.view());
  GrayView part = wide.view();  // rows not packed
  part.data += 150;
  part.width = 900;
  all.push_back(part);
  std::vector<Skew> want;
  for (const GrayView& v : all) want.push_back(find_skew(v, 45));
  cuda::SkewSearch search;
  std::mt19937 rng(17);
  for (int round = 0; round < 6; ++round) {
    // a batch of 1 to all of them, from a shuffled order
    std::vector<size_t> order(all.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    order.resize(1 + rng() % all.size());
    std::vector<GrayView> batch;
    for (const size_t i : order) batch.push_back(all[i]);
    const std::vector<Skew> got = search.find(batch, 45, st.s);
    ASSERT_EQ(got.size(), batch.size());
    for (size_t k = 0; k < batch.size(); ++k) {
      EXPECT_EQ(got[k].degrees, want[order[k]].degrees) << "round " << round << " page " << order[k];
      EXPECT_EQ(got[k].gain, want[order[k]].gain) << "round " << round << " page " << order[k];
    }
  }
}

// Many threads' searches at once, each with its own search and stream (as the pipeline's lanes): each page's skew is
// its own.
TEST(CudaSkew, ThreadsSearchAtOnce) {
  if (!cuda::available()) GTEST_SKIP() << "no CUDA device";
  const GrayImage level = text_page(1000, 760, 14, 22, 30, 245, 13);
  std::vector<GrayImage> pages;
  std::vector<Skew> want;
  for (int i = 0; i < 12; ++i) {
    pages.push_back(rotate_page(level.view(), -6.0 + i * 1.1));
    want.push_back(find_skew(pages.back().view(), 45));
  }
  std::vector<std::thread> threads;
  std::vector<std::vector<Skew>> got(4);
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      Stream st;
      cuda::SkewSearch search;
      std::vector<GrayView> views;
      for (const GrayImage& p : pages) views.push_back(p.view());
      for (int round = 0; round < 3; ++round) {
        if (round == 1) {  // a page at a time
          for (const GrayView& v : views) got[t].push_back(search.find(std::span<const GrayView>(&v, 1), 45, st.s)[0]);
        } else {
          for (const Skew& s : search.find(views, 45, st.s)) got[t].push_back(s);
        }
      }
    });
  }
  for (std::thread& th : threads) th.join();
  for (int t = 0; t < 4; ++t) {
    ASSERT_EQ(got[t].size(), 3 * pages.size());
    for (size_t i = 0; i < got[t].size(); ++i) {
      EXPECT_EQ(got[t][i].degrees, want[i % pages.size()].degrees) << "thread " << t << " page " << i;
      EXPECT_EQ(got[t][i].gain, want[i % pages.size()].gain) << "thread " << t << " page " << i;
    }
  }
}

}  // namespace
}  // namespace carbon
