// carbon::Pipeline on a GPU (Device::kCuda: TensorRT, the cuda:: kernels) against
// the CPU device, on tests/data/fake-set, at every precision the GPU runs:
//   auto   orient.fp16.onnx and det.fp16.onnx, and rec-latin.onnx in float32 (the
//          fake set has no trunk and head files)
//   fp32   the .onnx files
//   int8   the .int8-sym.onnx files, built by TensorRT as INT8 networks
//   fp16   with fused_head off: the FP16 files, the recognizer whole in float32
// and fp16 with the fused head on refused, the fake set having no trunk and head.
// A page of tiny text among them takes the second detection pass on both devices, and a
// page's line wider than every recognizer bucket is read as the CPU device reads it.
// Skipped without a GPU.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "carbon/deskew.h"
#include "carbon/document.h"
#include "carbon/engine.h"
#include "carbon/error.h"
#include "carbon/image.h"
#include "carbon/lines.h"
#include "carbon/lm.h"
#include "carbon/pipeline.h"
#include "random_tlm.h"

namespace carbon {
namespace {

const std::filesystem::path kSet = std::filesystem::path(CARBON_TEST_DATA) / "fake-set";

PipelineOptions gpu_options(Precision precision, bool fused_head) {
  PipelineOptions gpu;
  gpu.device = Device::kCuda;
  gpu.page_batch = 4;
  gpu.engine.precision = precision;
  gpu.fused_head = fused_head;
  gpu.engine_cache = std::filesystem::temp_directory_path() / "carbon-test-engines";
  return gpu;
}

// A page of tiny text at the detector's scale: bars 5 px high, every other one starting on an odd row, which
// the fake detector finds only at twice the scale (batch_pipeline_test.cpp's tiny_page).
GrayImage tiny_page() {
  GrayImage p{800, 1024, std::vector<uint8_t>(800 * 1024, 255)};
  const int dashes[] = {3, 4, 2, 3, 4, 2};
  for (int i = 0; i < 6; ++i) {
    const int y = 200 + 41 * i;
    for (int d = 0; d < dashes[i]; ++d) {
      for (int r = y; r < y + 5; ++r) std::fill_n(p.pixels.begin() + r * 800 + 100 + 32 * d, 24, uint8_t{20});
    }
  }
  return p;
}

// A page with one line far wider than it is high (a bar 760 px long and 6 px high): its crop is wider than the
// GPU recognizer's widest bucket, 2048 px, so the GPU gives it to the CPU device's recognizer.
GrayImage wide_line_page() {
  GrayImage p{800, 1024, std::vector<uint8_t>(800 * 1024, 255)};
  for (int r = 500; r < 506; ++r) std::fill_n(p.pixels.begin() + r * 800 + 20, 760, uint8_t{20});
  return p;
}

TEST(CudaPipeline, ReadsPagesAsTheCpuDeviceDoesAtEveryPrecision) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage skewed = rotate_page(page.view(), 2.5);
  const GrayImage blank{400, 300, std::vector<uint8_t>(400 * 300, 255)};
  const GrayImage tiny = tiny_page();
  const GrayImage wide = wide_line_page();
  const GrayView kinds[] = {page.view(), blank.view(), skewed.view(), tiny.view(), wide.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 15; ++i) pages.push_back(kinds[i % 5]);
  PipelineOptions cpu;
  cpu.device = Device::kCpu;
  const std::vector<OcrPage> want = Pipeline(kSet, cpu).ocr(pages);
  ASSERT_TRUE(want[3].second_pass);
  ASSERT_EQ(want[3].lines.size(), 6u);
  ASSERT_EQ(want[4].lines.size(), 1u);
  {
    const Pipeline crop_of(kSet, cpu);
    ASSERT_GT(width_bucket(crop_region(want[4].lines[0].box, crop_of.crop()).width), 2048);
  }
  struct Case {
    Precision precision;
    bool fused_head;
  };
  for (const Case c : {Case{Precision::kAuto, true}, Case{Precision::kFp32, true}, Case{Precision::kInt8, true},
                       Case{Precision::kFp16, false}}) {
    SCOPED_TRACE(std::string(precision_name(c.precision)) + (c.fused_head ? "" : ", fused head off"));
    Pipeline pipe(kSet, gpu_options(c.precision, c.fused_head));
    EXPECT_EQ(pipe.device(), Device::kCuda);
    const std::vector<OcrPage> got = pipe.ocr(pages);
    ASSERT_EQ(got.size(), want.size());
    for (size_t p = 0; p < got.size(); ++p) {
      EXPECT_EQ(got[p].rotation, want[p].rotation) << "page " << p;
      EXPECT_EQ(got[p].second_pass, want[p].second_pass) << "page " << p;
      ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
      for (size_t i = 0; i < got[p].lines.size(); ++i) {
        EXPECT_EQ(got[p].lines[i].text, want[p].lines[i].text) << "page " << p << " line " << i;
        // detection on a page padded to a fixed size, in float16 or int8: the boxes within a pixel or two
        EXPECT_NEAR(got[p].lines[i].box.y0, want[p].lines[i].box.y0, 2.0);
        EXPECT_NEAR(got[p].lines[i].box.y1, want[p].lines[i].box.y1, 2.0);
      }
    }
    EXPECT_GE(pipe.stats().pages_per_detect_run(), 1.0);
  }
}

// The GPU path's pages placed by the CPU threads (PipelineOptions::place_on_workers, the default) as the detect
// stage placed them itself: one page at a time, the same runs both ways, so the same lines, boxes, texts and
// confidences, the second pass's too; and many pages in flight, every page out with its second pass and its lines.
TEST(CudaPipeline, PlacesPagesOnTheCpuThreadsAsTheDetectStageDoes) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage tiny = tiny_page();
  const GrayImage blank{400, 300, std::vector<uint8_t>(400 * 300, 255)};
  const GrayView kinds[] = {page.view(), tiny.view(), blank.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 30; ++i) pages.push_back(kinds[i % 3]);
  PipelineOptions here = gpu_options(Precision::kAuto, true);
  here.place_on_workers = false;
  here.in_flight = 1;
  PipelineOptions workers = here;
  workers.place_on_workers = true;
  const std::vector<OcrPage> want = Pipeline(kSet, here).ocr(pages);
  ASSERT_TRUE(want[1].second_pass);
  ASSERT_EQ(want[1].lines.size(), 6u);
  const auto same = [&](const std::vector<OcrPage>& got, bool exact) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t p = 0; p < got.size(); ++p) {
      EXPECT_EQ(got[p].second_pass, want[p].second_pass) << "page " << p;
      EXPECT_EQ(got[p].pictures.size(), want[p].pictures.size()) << "page " << p;
      ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
      for (size_t i = 0; i < got[p].lines.size(); ++i) {
        const OcrLine &g = got[p].lines[i], &w = want[p].lines[i];
        EXPECT_EQ(g.text, w.text) << "page " << p << " line " << i;
        // many pages in flight: other detection runs, whose batch sizes' engines may place a box a pixel apart
        const double tol = exact ? 0.0 : 2.0;
        EXPECT_NEAR(g.box.x0, w.box.x0, tol);
        EXPECT_NEAR(g.box.y0, w.box.y0, tol);
        EXPECT_NEAR(g.box.x1, w.box.x1, tol);
        EXPECT_NEAR(g.box.y1, w.box.y1, tol);
        if (exact) EXPECT_EQ(g.confidence, w.confidence) << "page " << p << " line " << i;
      }
    }
  };
  {
    SCOPED_TRACE("one page at a time");
    same(Pipeline(kSet, workers).ocr(pages), true);
  }
  {
    SCOPED_TRACE("32 pages in flight");
    workers.in_flight = 32;
    same(Pipeline(kSet, workers).ocr(pages), false);
  }
}

// The recognizer's runs padded to a few sizes and replayed as CUDA graphs (PipelineOptions::rec_graphs, the
// default) read every line as unpadded enqueues do: the same texts and confidences, page for page, at every
// precision the fake set runs (its recognizer whole: the padded rows' logits left, each line's its own), one page
// at a time so the runs are the same both ways; and pages enough for runs of many sizes, so graphs of several are
// replayed among each other.
TEST(CudaPipeline, RecognizerGraphsReadLinesAsEnqueuesDo) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage skewed = rotate_page(page.view(), 2.5);
  const GrayImage tiny = tiny_page();
  const GrayView kinds[] = {page.view(), tiny.view(), skewed.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 12; ++i) pages.push_back(kinds[i % 3]);
  for (const Precision pr : {Precision::kAuto, Precision::kFp32, Precision::kInt8}) {
    SCOPED_TRACE(precision_name(pr));
    PipelineOptions off = gpu_options(pr, true);
    off.in_flight = 1;
    off.rec_graphs = false;
    PipelineOptions on = off;
    on.rec_graphs = true;
    const std::vector<OcrPage> want = Pipeline(kSet, off).ocr(pages);
    const std::vector<OcrPage> got = Pipeline(kSet, on).ocr(pages);
    ASSERT_EQ(got.size(), want.size());
    for (size_t p = 0; p < got.size(); ++p) {
      ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
      for (size_t i = 0; i < got[p].lines.size(); ++i) {
        EXPECT_EQ(got[p].lines[i].text, want[p].lines[i].text) << "page " << p << " line " << i;
        EXPECT_EQ(got[p].lines[i].confidence, want[p].lines[i].confidence) << "page " << p << " line " << i;
      }
    }
  }
}

// A page's skew found while orientation reads it on the GPU (PipelineOptions::skew_beside_orient, the default), by
// the GPU's batched skew stage (skew_on_gpu, the default), is the skew the CPU finds after it: the same skews and
// the same lines, page for page, skewed pages among them (levelled before detection), one page at a time and with
// 32 in flight; and so is the GPU's search after it (make_upright's), and the CPU's beside it.
TEST(CudaPipeline, FindsTheSkewBesideOrientationAsAfterIt) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage skewed = rotate_page(page.view(), 2.5);
  const GrayImage other = rotate_page(page.view(), -4.0);
  const GrayImage tiny = tiny_page();
  const GrayView kinds[] = {page.view(), skewed.view(), other.view(), tiny.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 16; ++i) pages.push_back(kinds[i % 4]);
  for (const int in_flight : {1, 32}) {
    SCOPED_TRACE(std::to_string(in_flight) + " in flight");
    PipelineOptions after_cpu = gpu_options(Precision::kAuto, true);
    after_cpu.in_flight = in_flight;
    after_cpu.skew_beside_orient = false;
    after_cpu.skew_on_gpu = false;
    const std::vector<OcrPage> want = Pipeline(kSet, after_cpu).ocr(pages);
    ASSERT_NE(want[1].skew, 0.0);  // levelled
    for (const auto& [beside, on_gpu] : {std::pair{true, true}, std::pair{false, true}, std::pair{true, false}}) {
      SCOPED_TRACE(std::string(beside ? "beside" : "after") + (on_gpu ? " on the GPU" : " on the CPU"));
      PipelineOptions o = after_cpu;
      o.skew_beside_orient = beside;
      o.skew_on_gpu = on_gpu;
      const std::vector<OcrPage> got = Pipeline(kSet, o).ocr(pages);
      ASSERT_EQ(got.size(), want.size());
      for (size_t p = 0; p < got.size(); ++p) {
        EXPECT_EQ(got[p].skew, want[p].skew) << "page " << p;
        EXPECT_EQ(got[p].rotation, want[p].rotation) << "page " << p;
        ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
        for (size_t i = 0; i < got[p].lines.size(); ++i) {
          EXPECT_EQ(got[p].lines[i].text, want[p].lines[i].text) << "page " << p << " line " << i;
          const double tol = in_flight == 1 ? 0.0 : 2.0;  // many in flight: other detection runs' batch sizes
          EXPECT_NEAR(got[p].lines[i].box.y0, want[p].lines[i].box.y0, tol);
          EXPECT_NEAR(got[p].lines[i].box.x1, want[p].lines[i].box.x1, tol);
        }
      }
    }
  }
}

// The fake set with its recognizer as the GPU's FP16 path reads one, a trunk and a fused head
// (tests/data/fake-set-fused), in a copy of fake-set/ under the temporary folder.
std::filesystem::path fused_set() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "carbon-test-fused-set";
  fs::create_directories(dir);
  for (const fs::path& from : {kSet, kSet.parent_path() / "fake-set-fused"}) {
    for (const auto& f : fs::directory_iterator(from)) {
      fs::copy_file(f.path(), dir / f.path().filename(), fs::copy_options::overwrite_existing);
    }
  }
  return dir;
}

// Counts its calls from any thread; every class alike (ln 0.2).
class Counting : public LanguageModel {
 public:
  uint64_t start() const override { return 1; }
  float score(uint64_t state, int32_t c, uint64_t& next) const override {
    calls.fetch_add(1);
    next = state * 1315423911u + static_cast<uint64_t>(c);
    return -1.609438f;
  }
  mutable std::atomic<int64_t> calls{0};
};

// The recognizer's runs of a group queued on the GPU (PipelineOptions::rec_slots, the default on its FP16 trunk and
// fused head), each read as it is done, read every line as runs waited for one by one do: the same texts and
// confidences, plainly and under the beam (every line's candidates from its run's slot), one page at a time so the
// runs are the same both ways; and many pages in flight, every line read. The fused set reads as the CPU device does.
TEST(CudaPipeline, QueuedRecognizeRunsReadLinesAsRunsOneByOne) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const std::filesystem::path set = fused_set();
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage skewed = rotate_page(page.view(), 2.5);
  const GrayImage tiny = tiny_page();
  const GrayImage wide = wide_line_page();
  const GrayView kinds[] = {page.view(), skewed.view(), tiny.view(), wide.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 16; ++i) pages.push_back(kinds[i % 4]);
  PipelineOptions cpu;
  cpu.device = Device::kCpu;
  const std::vector<OcrPage> cpu_read = Pipeline(kSet, cpu).ocr(pages);
  auto beamed = [](PipelineOptions o) {
    o.engine.beam.width = 8;
    o.engine.beam.gate = 2.0f;  // every line
    o.engine.beam.alpha = 0.2f;
    o.engine.language_model = std::make_shared<Counting>();
    return o;
  };
  for (const bool beam : {false, true}) {
    SCOPED_TRACE(beam ? "the beam on every line" : "greedy");
    PipelineOptions one = gpu_options(Precision::kFp16, true);
    one.in_flight = 1;
    one.rec_slots = 0;
    PipelineOptions queued = one;
    queued.rec_slots = 3;
    if (beam) {
      one = beamed(one);
      queued = beamed(queued);
    }
    const std::vector<OcrPage> want = Pipeline(set, one).ocr(pages);
    const std::vector<OcrPage> got = Pipeline(set, queued).ocr(pages);
    ASSERT_EQ(got.size(), want.size());
    for (size_t p = 0; p < got.size(); ++p) {
      ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
      ASSERT_EQ(got[p].lines.size(), cpu_read[p].lines.size()) << "page " << p;
      for (size_t i = 0; i < got[p].lines.size(); ++i) {
        EXPECT_EQ(got[p].lines[i].text, want[p].lines[i].text) << "page " << p << " line " << i;
        EXPECT_EQ(got[p].lines[i].confidence, want[p].lines[i].confidence) << "page " << p << " line " << i;
        EXPECT_EQ(got[p].lines[i].text, cpu_read[p].lines[i].text) << "page " << p << " line " << i;
      }
    }
    queued.in_flight = 32;
    const std::vector<OcrPage> many = Pipeline(set, queued).ocr(pages);
    ASSERT_EQ(many.size(), cpu_read.size());
    for (size_t p = 0; p < many.size(); ++p) {
      ASSERT_EQ(many[p].lines.size(), cpu_read[p].lines.size()) << "page " << p;
      for (size_t i = 0; i < many[p].lines.size(); ++i) {
        EXPECT_EQ(many[p].lines[i].text, cpu_read[p].lines[i].text) << "page " << p << " line " << i;
      }
    }
  }
}

// The beam (EngineOptions::beam) on every line, its candidates from the GPU (cuda::ctc_topk; the wide line's from
// the CPU device it is read on): the lines the CPU device's beam reads, a language model asked on both.
TEST(CudaPipeline, ReadsUnsureLinesByTheBeamAsTheCpuDeviceDoes) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage tiny = tiny_page();
  const GrayImage wide = wide_line_page();
  const GrayView kinds[] = {page.view(), tiny.view(), wide.view()};
  std::vector<GrayView> pages;
  for (int i = 0; i < 9; ++i) pages.push_back(kinds[i % 3]);
  auto beamed = [](PipelineOptions o, std::shared_ptr<const LanguageModel> lm) {
    o.engine.beam.width = 8;
    o.engine.beam.gate = 2.0f;  // every line
    o.engine.beam.alpha = 0.2f;
    o.engine.language_model = std::move(lm);
    return o;
  };
  PipelineOptions cpu;
  cpu.device = Device::kCpu;
  auto lm_cpu = std::make_shared<Counting>();
  const std::vector<OcrPage> want = Pipeline(kSet, beamed(cpu, lm_cpu)).ocr(pages);
  auto lm_gpu = std::make_shared<Counting>();
  Pipeline pipe(kSet, beamed(gpu_options(Precision::kFp32, true), lm_gpu));
  const std::vector<OcrPage> got = pipe.ocr(pages);
  ASSERT_EQ(got.size(), want.size());
  for (size_t p = 0; p < got.size(); ++p) {
    ASSERT_EQ(got[p].lines.size(), want[p].lines.size()) << "page " << p;
    for (size_t i = 0; i < got[p].lines.size(); ++i) {
      EXPECT_EQ(got[p].lines[i].text, want[p].lines[i].text) << "page " << p << " line " << i;
      EXPECT_NEAR(got[p].lines[i].confidence, want[p].lines[i].confidence, 1e-3);
    }
  }
  EXPECT_GT(lm_cpu->calls.load(), 0);
  EXPECT_GT(lm_gpu->calls.load(), 0);
}

// The transformer's rescoring (EngineOptions::tlm) on the pipeline's GPU, as it is by default where the pipeline
// runs on one (cuda_transformer_lm), and on the CPU (tlm_gpu -1): the same lines, every one of them gated.
TEST(CudaPipeline, RescoresWithTheTransformerOnItsGpuAsOnTheCpu) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const std::vector<std::string> vocab = load_vocab(kSet / "rec-latin.vocab.json");
  const auto tlm = random_model("pipeline", 64, 2, 2, 128, 64, static_cast<int>(vocab.size()), 9u, vocab_hash(vocab));
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage tiny = tiny_page();
  const std::vector<GrayView> pages = {page.view(), tiny.view(), page.view(), tiny.view()};
  auto rescored = [&](PipelineOptions o, std::optional<int> gpu) {
    o.engine.beam.width = 8;
    o.engine.beam.gate = 2.0f;  // every line
    o.engine.tlm = tlm;
    o.engine.tlm_alpha = 1.0f;
    o.engine.tlm_gpu = gpu;
    return o;
  };
  const std::vector<OcrPage> on_cpu = Pipeline(kSet, rescored(gpu_options(Precision::kFp32, true), -1)).ocr(pages);
  const std::vector<OcrPage> on_gpu =
      Pipeline(kSet, rescored(gpu_options(Precision::kFp32, true), std::nullopt)).ocr(pages);
  ASSERT_EQ(on_gpu.size(), on_cpu.size());
  for (size_t p = 0; p < on_gpu.size(); ++p) {
    ASSERT_EQ(on_gpu[p].lines.size(), on_cpu[p].lines.size()) << "page " << p;
    for (size_t i = 0; i < on_gpu[p].lines.size(); ++i) {
      EXPECT_EQ(on_gpu[p].lines[i].text, on_cpu[p].lines[i].text) << "page " << p << " line " << i;
    }
  }
}

TEST(CudaPipeline, Fp16NeedsTheTrunkAndFusedHead) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  EXPECT_THROW(Pipeline(kSet, gpu_options(Precision::kFp16, true)), Error);
}

// On the GPU: a page's lines found alone, read from them, read as given and ordered alone, as the CPU device
// does them (in FP32, the same lines); and a text layer's page through the document stream with its steps on the
// GPU's pipeline, its picture's bar read there.
TEST(CudaPipeline, ReadsAPagesTasksAsTheCpuDeviceDoes) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const GrayImage page = load_image(kSet / "page.png");
  const GrayImage skewed = rotate_page(page.view(), 2.5);
  PipelineOptions cpu = gpu_options(Precision::kFp32, true);
  cpu.device = Device::kCpu;
  std::vector<OcrPage> want, got;
  for (PipelineOptions po : {cpu, gpu_options(Precision::kFp32, true)}) {
    Pipeline pipe(kSet, po);
    pipe.submit_detect(GrayImage(page));
    PageTask as_given;
    as_given.as_given = true;
    pipe.submit(GrayImage(skewed), as_given);
    pipe.close();
    std::vector<OcrPage>& out = po.device == Device::kCpu ? want : got;
    while (auto p = pipe.next()) out.push_back(std::move(*p));
  }
  ASSERT_EQ(want.size(), 2u);
  ASSERT_EQ(got.size(), 2u);
  ASSERT_EQ(got[0].lines.size(), want[0].lines.size());
  for (size_t i = 0; i < got[0].lines.size(); ++i) {
    EXPECT_TRUE(got[0].lines[i].text.empty());
    EXPECT_NEAR(got[0].lines[i].box.y0, want[0].lines[i].box.y0, 1.0);
  }
  ASSERT_EQ(got[1].lines.size(), want[1].lines.size());
  EXPECT_EQ(got[1].skew, 0.0);
  for (size_t i = 0; i < got[1].lines.size(); ++i) EXPECT_EQ(got[1].lines[i].text, want[1].lines[i].text);
  {  // from the lines found, on the GPU
    Pipeline pipe(kSet, gpu_options(Precision::kFp32, true));
    PageTask from;
    from.found = std::make_shared<const OcrPage>(want[0]);
    pipe.submit(GrayImage(page), from);
    OcrPage text_page = want[0];
    text_page.lines[0].text = "first";
    pipe.submit_order(text_page);
    pipe.close();
    const OcrPage read = *pipe.next();
    EXPECT_EQ(read.text(), "aaa\naaaaa\naa\n");
    EXPECT_EQ(pipe.next()->lines.size(), text_page.lines.size());
  }
}

#if defined(CARBON_PDF_HELPER)
TEST(CudaPipeline, ReadsATextLayersPageOnTheGpu) {
  if (!cuda_pipeline_available()) GTEST_SKIP() << "no GPU, or no TensorRT in this build";
  const std::filesystem::path data = CARBON_TEST_DATA;
  for (const bool on_gpu : {true, false}) {
    DocumentOptions d;
    d.cuda = true;
    d.pipeline = gpu_options(Precision::kFp32, true);
    d.text_on_gpu = on_gpu;
    DocumentStream stream(kSet, d);
    PdfPool pool(1, CARBON_PDF_HELPER);
    stream.pdf_page(pool.page(data / "figure.pdf", 0, 200 / 72.0, stream.pdf_want()), 0);
    stream.pdf_page(pool.page(data / "text.pdf", 0, 200 / 72.0, stream.pdf_want()), 1);
    stream.close();
    std::vector<OcrPage> out(2);
    while (auto done = stream.next()) {
      ASSERT_FALSE(done->error) << on_gpu;
      EXPECT_TRUE(done->from_text_layer);
      out[done->tag] = std::move(done->page);
    }
    EXPECT_EQ(out[0].source, "hybrid") << on_gpu;
    EXPECT_NE(out[0].text().find("aaa"), std::string::npos) << out[0].text();
    EXPECT_EQ(stream.workers() > 0, !on_gpu) << "a CPU engine only for the text pages off the GPU";
    EXPECT_EQ(out[1].source, "text layer");
  }
  {  // On the GPU: a layer that runs up the page found and read upright, its rotation the turn
    DocumentOptions d;
    d.cuda = true;
    d.pipeline = gpu_options(Precision::kFp32, true);
    DocumentStream stream(kSet, d);
    PdfPool pool(1, CARBON_PDF_HELPER);
    stream.pdf_page(pool.page(data / "turned.pdf", 0, 200 / 72.0, stream.pdf_want()), 0);
    stream.close();
    const auto done = stream.next();
    ASSERT_TRUE(done.has_value());
    ASSERT_FALSE(done->error);
    EXPECT_EQ(done->page.rotation, 270);
    EXPECT_EQ(done->page.source, "text layer");
  }
}
#endif

}  // namespace
}  // namespace carbon
