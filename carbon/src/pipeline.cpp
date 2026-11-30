// The batched OCR pipeline (carbon/pipeline.h): its stages, queues and the CPU
// device's models.  The GPU's are in cuda/pipeline_cuda.cpp.

#include "carbon/pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <tuple>
#include <utility>

#include "carbon/deskew.h"
#include "carbon/error.h"
#include "carbon/parallel.h"
#include "carbon/session.h"
#include "engine_steps.h"

namespace carbon {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int round_up(int v, int step) { return (v + step - 1) / step * step; }

// A queue between stages: unbounded (submit's in_flight bounds the pages in the
// pipeline), closed when the pipeline ends.
template <class T>
class Channel {
 public:
  void push(T v) {
    {
      std::lock_guard lk(m_);
      if (closed_) return;
      q_.push_back(std::move(v));
    }
    cv_.notify_one();
  }
  // Waits for an item; nullopt once closed.
  std::optional<T> pop() {
    std::unique_lock lk(m_);
    cv_.wait(lk, [&] { return closed_ || !q_.empty(); });
    if (closed_) return std::nullopt;
    T v = std::move(q_.front());
    q_.pop_front();
    return v;
  }
  std::optional<T> try_pop() {
    std::lock_guard lk(m_);
    if (closed_ || q_.empty()) return std::nullopt;
    T v = std::move(q_.front());
    q_.pop_front();
    return v;
  }
  void close() {
    {
      std::lock_guard lk(m_);
      closed_ = true;
      q_.clear();
    }
    cv_.notify_all();
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<T> q_;
  bool closed_ = false;
};

// ---------------------------------------------------------------- the CPU device

class CpuModels final : public PipelineModels {
 public:
  CpuModels(const std::filesystem::path& set, const EngineOptions& o, int threads) {
    SessionOptions so;
    so.threads = threads;
    orient_ = open_set_model(set, "orient", o.backend, so, o.precision);
    det_ = open_set_model(set, "det", o.backend, so, o.precision);
    rec_ = open_set_model(set, o.rec, o.backend, so, o.precision);
  }

  Device device() const override { return Device::kCpu; }

  std::vector<float> orient(const float* thumbs, int n, int side) override {
    Tensor x = Tensor::empty(DType::kFloat32, {n, 1, side, side});
    std::copy(thumbs, thumbs + static_cast<size_t>(n) * side * side, x.data<float>().begin());
    const Tensor y = std::move(orient_->run(std::span<const Tensor>(&x, 1))[0]);
    const auto z = y.data<float>();
    return {z.begin(), z.end()};
  }

  // The CPU engine's: the page's own size, padded to a multiple of 32.
  std::pair<int, int> detect_size(int width, int height) const override {
    return {round_up(height, 32), round_up(width, 32)};
  }

  std::vector<Detection> detect(std::span<const GrayView> pages, int ph, int pw, const DetRule& rule) override {
    const int n = static_cast<int>(pages.size());
    Tensor x = Tensor::empty(DType::kFloat32, {n, 1, ph, pw});
    float* px = x.data<float>().data();
    for (int i = 0; i < n; ++i) {
      ink_input(pages[i], pages[i].width, pages[i].height, pw, ph, px + static_cast<size_t>(i) * ph * pw);
    }
    const Tensor maps = std::move(det_->run(std::span<const Tensor>(&x, 1))[0]);
    const Shape& s = maps.shape();  // [n, 4, mh, mw]
    const int mh = static_cast<int>(s[2]), mw = static_cast<int>(s[3]);
    std::vector<Detection> out;
    const float* m = maps.data<float>().data();
    for (int i = 0; i < n; ++i) {
      out.push_back(decode_det(m + static_cast<size_t>(i) * 4 * mh * mw, mh, mw, 1.0, rule));
    }
    return out;
  }

  bool second_pass() const override { return true; }

  Tensor detect_one(const Tensor& input) override {
    return std::move(det_->run(std::span<const Tensor>(&input, 1))[0]);
  }

  void set_pages(std::span<const GrayView> pages, std::span<const RowRuns>) override {
    pages_.assign(pages.begin(), pages.end());
  }

  void recognize(std::span<const int32_t> page_of, std::span<const LineBox> boxes, int bw, const CropRule& crop,
                 std::vector<CtcLine>& lines, std::vector<int32_t>& lengths) override {
    const std::vector<GrayView>& pages = pages_;
    const int m = static_cast<int>(boxes.size()), h = crop.height;
    std::vector<uint8_t> crops(static_cast<size_t>(m) * h * bw);
    std::vector<int32_t> widths(m);
    for (int i = 0; i < m;) {  // each page's run of lines in one call
      int e = i + 1;
      while (e < m && page_of[e] == page_of[i]) ++e;
      crop_lines(pages[page_of[i]], boxes.subspan(i, e - i), bw, crops.data() + static_cast<size_t>(i) * h * bw,
                 std::span<int32_t>(widths.data() + i, e - i), crop);
      i = e;
    }
    Tensor x = Tensor::empty(DType::kFloat32, {m, 1, h, bw});
    float* px = x.data<float>().data();
    for (size_t i = 0; i < crops.size(); ++i) px[i] = 1.0f - crops[i] / 255.0f;
    logits_ = std::move(rec_->run(std::span<const Tensor>(&x, 1))[0]);
    const Shape& s = logits_.shape();
    lengths.resize(m);
    for (int i = 0; i < m; ++i) {
      lengths[i] = std::min<int32_t>(static_cast<int32_t>(s[2]), widths[i] / crop.frame_px);
    }
    lengths_ = lengths;
    lines = ctc_greedy(logits_.data<float>().data(), m, static_cast<int>(s[1]), static_cast<int>(s[2]), lengths);
  }

  // From the last run's logits, kept until the next.
  bool candidates(std::span<const int32_t> rows, int topk, std::vector<FrameCandidates>& out) override {
    const Shape& s = logits_.shape();
    if (s.size() != 3) return false;
    const int m = static_cast<int>(s[0]), classes = static_cast<int>(s[1]), frames = static_cast<int>(s[2]);
    const float* l = logits_.data<float>().data();
    out.clear();
    for (const int32_t r : rows) {
      if (r < 0 || r >= m) throw Error("candidates: line " + std::to_string(r) + " of a run of " + std::to_string(m));
      out.push_back(frame_candidates(l + static_cast<size_t>(r) * classes * frames, classes, frames,
                                     lengths_[static_cast<size_t>(r)], std::clamp(topk, 0, classes - 1)));
    }
    return true;
  }

  const Session& rec() const { return *rec_; }

 private:
  std::unique_ptr<Session> orient_, det_, rec_;
  std::vector<GrayView> pages_;
  Tensor logits_;                // the last recognize run's, for candidates
  std::vector<int32_t> lengths_;
};

}  // namespace

Tensor PipelineModels::detect_one(const Tensor&) {
  throw Error("this device's pipeline does not run the second detection pass");
}

bool PipelineModels::begin_run(int, std::span<const int32_t>, std::span<const LineBox>, int, const CropRule&) {
  return false;  // no slots: recognize reads every run
}

void PipelineModels::end_run(int, std::vector<CtcLine>&, std::vector<int32_t>&) {
  throw Error("this device's pipeline queues no recognize runs (run_slots)");
}

std::unique_ptr<PipelineModels> cpu_pipeline_models(const std::filesystem::path& set, const EngineOptions& o,
                                                    int threads) {
  return std::make_unique<CpuModels>(set, o, threads);
}

// ---------------------------------------------------------------- the pipeline

struct Pipeline::Impl {
  // What is done with a page: read (by its task), its lines found alone (submit_detect), or ordered alone.
  enum class Kind : uint8_t { kRead, kDetect, kOrder };
  struct Page {
    size_t index = 0;
    Kind kind = Kind::kRead;
    PageTask task;
    GrayImage image;         // as given
    GrayImage small;         // at the detector's scale, until made upright
    std::vector<float> thumb;
    detail::Upright up;
    OcrPage out;
    int ph = 0, pw = 0;      // the detector's padded size
    Clock::time_point start, lines_start;
    // The lines under the beam's gate (EngineOptions::beam), read by finish on a CPU thread: the line, its
    // frames, its candidates, the beam's rule for it (detail::beam_rule: by its kind).
    struct Unsure {
      size_t line;
      int32_t length;
      FrameCandidates frames;
      BeamRule rule;
    };
    std::vector<Unsure> unsure;
    // The skew found while orientation reads the page (PipelineOptions::skew_beside_orient), under skew_m: upright
    // waits for it, and small is read by the search until it is found (fail_page leaves it then).
    std::optional<Skew> skew;
    bool skew_pending = false;
  };
  using PagePtr = std::shared_ptr<Page>;  // shared: a CPU task's copy of it

  PipelineOptions o;
  EngineOptions& e;
  EngineOptions as_given;  // e, for a page read as it stands: no turn, no deskew
  bool may_turn = true;    // whether orientation can turn a page at all (turn_probability at most 1)
  bool skew_early = false;  // the CUDA device's with PipelineOptions::skew_beside_orient: start finds the skew
  bool skew_gpu = false;    // the CUDA device's with PipelineOptions::skew_on_gpu: skew_of asks the device
  bool skew_stage_on = false;  // skew_early, skew_gpu and deskew: skew_stage finds them, a batch at a time
  detail::SkewSearch search_on_gpu;  // skew_of, for make_upright's turned pages, where skew_gpu; else none
  // the pages' skews found beside orientation: Page::skew and skew_pending, and whether no more will be
  std::mutex skew_m;
  std::condition_variable skew_cv;
  bool skew_closed = false;
  Channel<PagePtr> to_skew;
  std::vector<std::string> vocab;
  std::unique_ptr<PipelineModels> models;
  detail::OrderModel order_model;

  // CPU threads: a task queue, each thread with its own order session
  Channel<std::function<void(int)>> tasks;
  std::vector<std::thread> cpu, stage;
  std::vector<std::unique_ptr<Session>> order;

  Channel<PagePtr> to_orient, to_detect, to_recognize;

  std::mutex m;
  std::condition_variable cv;
  size_t submitted = 0, delivered = 0, taken = 0;
  bool closed = false, stopping = false;
  bool by_finished = false;  // next_finished took a page: next may not
  std::exception_ptr error;
  std::map<size_t, OcrPage> ready;
  std::map<size_t, std::exception_ptr> failed;  // the pages that met an error, each with its own

  std::atomic<int64_t> pages{0}, lines{0}, orient_runs{0}, detect_runs{0}, recognize_runs{0};

  Impl(const std::filesystem::path& set, PipelineOptions options, std::unique_ptr<PipelineModels> given = nullptr)
      : o(std::move(options)), e(o.engine) {
    if (o.page_batch < 1 || o.line_batch < 1 || o.in_flight < 1) {
      throw Error("Pipeline: page_batch, line_batch and in_flight are at least 1");
    }
    vocab = load_vocab(set / (e.rec + ".vocab.json"));
    const Device device =
        given ? given->device() : o.device.value_or(cuda_pipeline_available() ? Device::kCuda : Device::kCpu);
    // the rescorer on the pipeline's GPU where it runs on one (EngineOptions::tlm_gpu)
    detail::attach_language_model(e, set, vocab, e.tlm_gpu.value_or(device == Device::kCuda ? o.gpu : -1));
    e.crop = detail::model_crop(set, e.rec, e.crop);
    if (!e.turn_probability) e.turn_probability = detail::model_turn_probability(set);
    may_turn = *e.turn_probability <= 1.0f;
    as_given = e;
    as_given.turn_probability = 2.0f;
    as_given.deskew = false;
    const int cores = cpu_topology().default_workers();
    if (given) {  // the caller's own (Pipeline's third constructor)
      models = std::move(given);
    } else {
      models = device == Device::kCuda ? cuda_pipeline_models(set, e, o)
                                       : cpu_pipeline_models(set, e, o.model_threads > 0 ? o.model_threads : cores);
      if (device == Device::kCpu) check_recognizer(static_cast<const CpuModels&>(*models).rec());
    }
    skew_early = o.skew_beside_orient && models->device() == Device::kCuda;
    skew_gpu = o.skew_on_gpu && models->device() == Device::kCuda;
    if (skew_gpu) search_on_gpu = [this](const GrayView& v, double m) { return skew_of(v, m); };
    skew_stage_on = skew_early && skew_gpu && e.deskew;
    order_model = detail::choose_order(set, e);
    const int n = o.threads > 0 ? o.threads : cores;
    order.resize(n);
    if (!order_model.file.empty()) {
      SessionOptions single;
      for (auto& s : order) s = open_session(order_model.backend, order_model.file, single);
    }
    for (int k = 0; k < n; ++k) {
      cpu.emplace_back([this, k] {
        while (auto t = tasks.pop()) run(*t, k);
      });
    }
    stage.emplace_back([this] { guarded([&] { orient_stage(); }); });
    stage.emplace_back([this] { guarded([&] { detect_stage(); }); });
    stage.emplace_back([this] { guarded([&] { recognize_stage(); }); });
    if (skew_stage_on) stage.emplace_back([this] { guarded([&] { skew_stage(); }); });
  }

  ~Impl() {
    {
      std::lock_guard lk(m);
      stopping = true;
    }
    cv.notify_all();
    close_skews();
    to_orient.close();
    to_detect.close();
    to_recognize.close();
    tasks.close();
    for (auto& t : stage) t.join();
    for (auto& t : cpu) t.join();
  }

  void check_recognizer(const Session& rec) const {
    const Shape& lines_in = rec.inputs().at(0).shape;  // [N, 1, height, W]
    if (lines_in.size() == 4 && lines_in[2] > 0 && lines_in[2] != e.crop.height) {
      throw Error(e.rec + " reads lines " + std::to_string(lines_in[2]) + " px high, but its crop rule makes them " +
                  std::to_string(e.crop.height));
    }
    const Shape& logits = rec.outputs().at(0).shape;
    if (logits.size() != 3 || (logits[1] > 0 && logits[1] != static_cast<int64_t>(vocab.size()))) {
      throw Error(e.rec + " gives " + shape_string(logits) + " but its vocabulary has " + std::to_string(vocab.size()) +
                  " classes");
    }
  }

  // ---- failures. A page's own (a run of it, or a step of it, met an error): that page comes out with it, next
  // throws it, and the stream goes on, as the CPU engine's (Engine::next). Anything else, outside a page's work,
  // ends the pipeline: the first such error, then every call's.
  void fail_page(Page& p, std::exception_ptr ep) {
    p.image = GrayImage{};
    {
      std::lock_guard lk(skew_m);
      if (!p.skew_pending) p.small = GrayImage{};  // else a skew search reads it: freed with the page
    }
    p.up = detail::Upright{};
    {
      std::lock_guard lk(m);
      if (ready.count(p.index) || failed.count(p.index)) return;
      failed.emplace(p.index, std::move(ep));
      ++delivered;
    }
    cv.notify_all();
  }
  void fail_pages(std::span<PagePtr> run, const std::exception_ptr& ep) {
    for (PagePtr& p : run) fail_page(*p, ep);
  }
  template <class F>
  void for_page(Page& p, F&& f) {
    try {
      f();
    } catch (...) {
      fail_page(p, std::current_exception());
    }
  }
  void fail(std::exception_ptr ep) {
    {
      std::lock_guard lk(m);
      if (!error) error = ep;
      stopping = true;
    }
    cv.notify_all();
    close_skews();
    to_orient.close();
    to_detect.close();
    to_recognize.close();
  }
  // No more skews found beside orientation: the pages waiting for one go on without (upright searches them).
  void close_skews() {
    {
      std::lock_guard lk(skew_m);
      skew_closed = true;
    }
    skew_cv.notify_all();
    to_skew.close();
  }
  // A page's skew found beside orientation (nullopt: not found, upright searches it), and small free again.
  void set_skew(Page& p, std::optional<Skew> s) {
    {
      std::lock_guard lk(skew_m);
      p.skew = s;
      p.skew_pending = false;
    }
    skew_cv.notify_all();
  }
  template <class F>
  void guarded(F&& f) {
    try {
      f();
    } catch (...) {
      fail(std::current_exception());
    }
  }
  void run(std::function<void(int)>& t, int k) {
    guarded([&] { t(k); });
  }
  void cpu_task(std::function<void(int)> t) { tasks.push(std::move(t)); }

  // ---- the stages
  // A page's first steps, on a CPU thread, by its kind and task: its order alone; reading the lines found on it;
  // or its copy at the detector's scale, then orientation's thumbnail, or straight to being made upright where
  // orientation could not turn it (read as given, its lines found alone, or no turn probability reached).
  void start(const PagePtr& page, int k) {
    Page& p = *page;
    p.start = Clock::now();
    if (p.kind == Kind::kOrder) {
      detail::order_page(p.out, order[k].get(), e);
      put_ready(p);
      return;
    }
    p.out.width = p.image.width;
    p.out.height = p.image.height;
    if (p.task.found) {  // its lines found already, on the page as given: straight to reading them
      const OcrPage& f = *p.task.found;
      if (f.width != p.image.width || f.height != p.image.height) {
        throw Error("Pipeline: the lines found are of a " + std::to_string(f.width) + " x " +
                    std::to_string(f.height) + " page, not this " + std::to_string(p.image.width) + " x " +
                    std::to_string(p.image.height) + " one");
      }
      p.up.view = p.image.view();
      for (const OcrLine& l : f.lines) {
        OcrLine line;
        line.box = l.box;
        line.det_score = l.det_score;
        p.out.lines.push_back(std::move(line));
      }
      p.out.pictures = f.pictures;
      p.out.picture_mask = f.picture_mask;
      p.out.second_pass = f.second_pass;
      p.out.ms.orient = ms_since(p.start);
      p.lines_start = Clock::now();
      if (p.out.lines.empty()) {
        finish(p, k);
      } else {
        to_recognize.push(page);
      }
      return;
    }
    p.small = detail::det_scale(p.image.view(), e.det_long_side);
    const bool given = p.kind == Kind::kDetect || p.task.as_given;
    if (given || !may_turn) {
      upright(page, given ? as_given : e);
      return;
    }
    const int side = e.orient_side;
    p.thumb.resize(static_cast<size_t>(side) * side);
    detail::thumbnail_input(p.small.view(), p.image.width, p.image.height, side, p.thumb.data());
    if (!skew_early || !e.deskew) {
      to_orient.push(page);
      return;
    }
    // The GPU path: the skew found while orientation reads the thumbnail, the same as upright would find on the
    // unturned page: by the GPU's skew stage, a batch of pages at a time (skew_stage), else here. Upright waits for
    // it (and takes p.small only once it is found).
    {
      std::lock_guard lk(skew_m);
      p.skew_pending = true;
    }
    to_orient.push(page);
    if (skew_stage_on) {
      to_skew.push(page);
      return;
    }
    std::optional<Skew> s;
    try {
      s = find_skew(p.small.view(), e.max_skew);
    } catch (...) {  // upright finds it itself, and meets the error there
    }
    set_skew(p, s);
  }

  // A page's skew: searched on the GPU where the device does (PipelineOptions::skew_on_gpu: the same skew), else on
  // this CPU thread.
  Skew skew_of(const GrayView& v, double max_degrees) {
    std::vector<Skew> s;
    if (skew_gpu && models->find_skews(std::span<const GrayView>(&v, 1), max_degrees, s)) return s.at(0);
    return find_skew(v, max_degrees);
  }

  // The page turned by its rotation and levelled by po's deskew, at the detector's scale too, then to detection.
  void upright(const PagePtr& page, const EngineOptions& po) {
    std::optional<Skew> skew;  // found beside orientation (skew_early); make_upright takes it for an unturned page
    {
      std::unique_lock lk(skew_m);
      skew_cv.wait(lk, [&] { return !page->skew_pending || skew_closed; });
      if (page->skew_pending) return;  // the pipeline is ending: its search may still read small
      skew = page->skew;
    }
    detail::make_upright(page->image.view(), page->out.rotation, std::move(page->small), po, page->up, skew, {},
                         search_on_gpu);
    page->out.skew = page->up.skew;
    const GrayView sv = page->up.small.view();
    if (e.grid && e.grid->check) {  // its ruled lines, as the CPU engine finds them
      page->out.rules = detail::find_rules(sv, page->up.view.width, page->up.view.height, detail::kRuleDarkScaled);
    }
    std::tie(page->ph, page->pw) = models->detect_size(sv.width, sv.height);
    page->out.ms.orient = ms_since(page->start);
    to_detect.push(page);
  }

  // A page's result out, for next and next_finished.
  void put_ready(Page& p) {
    p.image = GrayImage{};
    p.up = detail::Upright{};
    {
      std::lock_guard lk(m);
      ready.emplace(p.index, std::move(p.out));
      ++delivered;
    }
    cv.notify_all();
  }

  // The GPU's skew stage (PipelineOptions::skew_on_gpu with skew_beside_orient): the pages' skews found beside
  // orientation, a batch at a time (the device's batched search: a launch a round of find_skew's for the batch).
  // A batch the device does not search goes on without (upright searches its pages).
  void skew_stage() {
    const size_t most = static_cast<size_t>(std::max(8, o.page_batch));
    std::vector<PagePtr> batch;
    std::vector<GrayView> views;
    std::vector<Skew> found;
    while (auto first = to_skew.pop()) {
      batch.clear();
      batch.push_back(std::move(*first));
      while (batch.size() < most) {
        auto more = to_skew.try_pop();
        if (!more) break;
        batch.push_back(std::move(*more));
      }
      views.clear();
      for (const PagePtr& p : batch) views.push_back(p->small.view());
      bool ok = false;
      try {
        ok = models->find_skews(views, e.max_skew, found) && found.size() == batch.size();
      } catch (...) {  // upright searches them itself, and meets the error there
      }
      {
        std::lock_guard lk(skew_m);
        for (size_t i = 0; i < batch.size(); ++i) {
          if (ok) batch[i]->skew = found[i];
          batch[i]->skew_pending = false;
        }
      }
      skew_cv.notify_all();
    }
  }

  void orient_stage() {
    const int side = e.orient_side;
    std::vector<float> thumbs;
    while (auto first = to_orient.pop()) {
      std::vector<PagePtr> batch;
      batch.push_back(std::move(*first));
      while (static_cast<int>(batch.size()) < o.page_batch) {
        auto more = to_orient.try_pop();
        if (!more) break;
        batch.push_back(std::move(*more));
      }
      const size_t per = static_cast<size_t>(side) * side;
      thumbs.resize(batch.size() * per);
      for (size_t i = 0; i < batch.size(); ++i) {
        std::copy(batch[i]->thumb.begin(), batch[i]->thumb.end(), thumbs.begin() + i * per);
      }
      std::vector<float> z;
      try {
        z = models->orient(thumbs.data(), static_cast<int>(batch.size()), side);
      } catch (...) {  // the run's pages fail with it; the next run goes on, unless the device is broken
        fail_pages(batch, std::current_exception());
        if (models->broken()) fail(std::current_exception());
        continue;
      }
      const size_t classes = z.size() / batch.size();
      ++orient_runs;
      for (size_t i = 0; i < batch.size(); ++i) {
        PagePtr p = std::move(batch[i]);
        for_page(*p, [&] {
          p->out.rotation = detail::rotation_of(std::span<const float>(z.data() + i * classes, classes),
                                                *e.turn_probability, e.turn_by_quarters);
          p->thumb = {};
          cpu_task([this, page = p](int) { for_page(*page, [&] { upright(page, e); }); });
        });
      }
    }
  }

  void detect_stage() {
    // The second detection pass's runs, here, the one thread that runs the detector;
    // none where the device does not run it.
    detail::DetectRun second;
    if (models->second_pass()) second = [this](const Tensor& x) { return models->detect_one(x); };
    // The CUDA device's pages are placed on the CPU threads (PipelineOptions::place_on_workers; its detect_one runs
    // from any thread); the CPU device's here, as before.
    const bool on_workers = o.place_on_workers && models->device() == Device::kCuda;
    std::deque<PagePtr> held;  // pages of another size than the batch's, for the next one
    for (;;) {
      PagePtr first;
      if (!held.empty()) {
        first = std::move(held.front());
        held.pop_front();
      } else if (auto p = to_detect.pop()) {
        first = std::move(*p);
      } else {
        return;
      }
      std::vector<PagePtr> batch;
      const int ph = first->ph, pw = first->pw;
      batch.push_back(std::move(first));
      for (auto it = held.begin(); it != held.end() && static_cast<int>(batch.size()) < o.page_batch;) {
        if ((*it)->ph == ph && (*it)->pw == pw) {
          batch.push_back(std::move(*it));
          it = held.erase(it);
        } else {
          ++it;
        }
      }
      while (static_cast<int>(batch.size()) < o.page_batch) {
        auto more = to_detect.try_pop();
        if (!more) break;
        if ((*more)->ph == ph && (*more)->pw == pw) {
          batch.push_back(std::move(*more));
        } else {
          held.push_back(std::move(*more));
        }
      }
      const auto t = Clock::now();
      std::vector<GrayView> smalls;
      for (const PagePtr& p : batch) smalls.push_back(p->up.small.view());
      std::vector<Detection> found;
      try {
        found = models->detect(smalls, ph, pw, e.det);
      } catch (...) {  // the run's pages fail with it; the next run goes on, unless the device is broken
        fail_pages(batch, std::current_exception());
        if (models->broken()) fail(std::current_exception());
        continue;
      }
      ++detect_runs;
      const double ms = ms_since(t) / batch.size();
      if (on_workers) {  // the GPU path: each page placed by a CPU thread; this one runs the next detection
        for (size_t i = 0; i < batch.size(); ++i) {
          PagePtr p = std::move(batch[i]);
          p->out.ms.detect = ms;
          const int dw = smalls[i].width, dh = smalls[i].height;
          cpu_task([this, p, d = std::move(found[i]), dw, dh, second](int k) {
            for_page(*p, [&] { place(p, d, dw, dh, second, k); });
          });
        }
        continue;
      }
      for (size_t i = 0; i < batch.size(); ++i) {
        PagePtr p = std::move(batch[i]);
        for_page(*p, [&] {  // its second pass among it: a page's own
          p->out.ms.detect = ms;
          const auto t2 = Clock::now();
          detail::place_detection(found[i], p->up.view, smalls[i].width, smalls[i].height, e, second, p->out);
          p->up.small = GrayImage{};
          p->out.ms.decode = ms_since(t2) - p->out.ms.second_pass;
          p->lines_start = Clock::now();
          if (p->kind == Kind::kDetect) {  // its lines found alone (submit_detect): out as they are
            p->out.ms.total = ms_since(p->start);
            put_ready(*p);
          } else if (p->out.lines.empty()) {
            cpu_task([this, p](int k) { for_page(*p, [&] { finish(*p, k); }); });
          } else {
            to_recognize.push(p);
          }
        });
      }
    }
  }

  // A page's detection placed, on CPU thread k (the GPU path, detect_stage's on_workers): its lines and pictures
  // from the first pass's, and its second pass where it takes one, as the detect stage places them itself; then
  // out (its lines found alone), finished (no lines) or on to recognition.
  void place(const PagePtr& page, const Detection& first, int dw, int dh, const detail::DetectRun& second, int k) {
    Page& p = *page;
    const auto t = Clock::now();
    detail::place_detection(first, p.up.view, dw, dh, e, second, p.out);
    p.up.small = GrayImage{};
    p.out.ms.decode = ms_since(t) - p.out.ms.second_pass;
    p.lines_start = Clock::now();
    if (p.kind == Kind::kDetect) {
      p.out.ms.total = ms_since(p.start);
      put_ready(p);
    } else if (p.out.lines.empty()) {
      finish(p, k);
    } else {
      to_recognize.push(page);
    }
  }

  // The rows a page's crops read: each line's crop region (crop_region) widened by the
  // resampler's support, twice over, and two rows more; runs closer than 16 rows joined. Rows past the page's are
  // the crop rule's paper, read from nowhere.
  static RowRuns rows_read(const std::vector<OcrLine>& lines, const CropRule& crop, int height) {
    RowRuns r;
    r.reserve(lines.size());
    for (const OcrLine& l : lines) {
      const CropRegion c = crop_region(l.box, crop);
      const double scale = std::max(1.0, (c.y1 - c.y0) / crop.height);
      const int m = static_cast<int>(std::ceil(2 * scale)) + 2;
      const int y0 = std::max(0, static_cast<int>(std::floor(c.y0)) - m);
      const int y1 = std::min(height, static_cast<int>(std::ceil(c.y1)) + m);
      if (y1 > y0) r.push_back({y0, y1});
    }
    std::sort(r.begin(), r.end());
    RowRuns merged;
    for (const auto& run : r) {
      if (!merged.empty() && run.first <= merged.back().second + 16) {
        merged.back().second = std::max(merged.back().second, run.second);
      } else {
        merged.push_back(run);
      }
    }
    return merged;
  }

  void recognize_stage() {
    const size_t cap = static_cast<size_t>(o.line_batch) * 4;  // lines gathered before the runs start
    // The next group, taken from the pages already waiting while this one is read and given to the models then
    // (prefetch_pages: a GPU uploads them while it reads this group's lines); it is not topped up after.
    std::vector<PagePtr> ahead;
    for (;;) {
      std::vector<PagePtr> group;
      size_t n = 0;
      if (!ahead.empty()) {
        group = std::move(ahead);
        ahead.clear();
        for (const PagePtr& p : group) n += p->out.lines.size();
      } else {
        auto first = to_recognize.pop();
        if (!first) break;
        n = (*first)->out.lines.size();
        group.push_back(std::move(*first));
        while (n < cap) {
          auto more = to_recognize.try_pop();
          if (!more) break;
          n += (*more)->out.lines.size();
          group.push_back(std::move(*more));
        }
      }
      // every line of the group by its width bucket, then its page
      struct Item {
        int bucket;
        int32_t page;
        int32_t line;
      };
      std::vector<Item> items;
      items.reserve(n);
      std::vector<GrayView> views;
      for (size_t g = 0; g < group.size(); ++g) {
        views.push_back(group[g]->up.view);
        const auto& ls = group[g]->out.lines;
        for (size_t i = 0; i < ls.size(); ++i) {
          items.push_back({width_bucket(crop_region(ls[i].box, e.crop).width), static_cast<int32_t>(g),
                           static_cast<int32_t>(i)});
        }
      }
      std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.bucket < b.bucket; });
      // A run's error is every page's with a line in it; those pages fail once the group's runs are done (the
      // runs read the group's pages), and the rest of the group goes on.
      std::vector<std::exception_ptr> errors(group.size());
      std::vector<RowRuns> rows;
      for (const PagePtr& p : group) rows.push_back(rows_read(p->out.lines, e.crop, p->up.view.height));
      try {
        models->set_pages(views, rows);
      } catch (...) {
        fail_pages(group, std::current_exception());
        continue;
      }
      if (o.prefetch) {  // the next group from the pages waiting now, its upload started beside this group's runs
        size_t ahead_lines = 0;
        while (ahead_lines < cap) {
          auto more = to_recognize.try_pop();
          if (!more) break;
          ahead_lines += (*more)->out.lines.size();
          ahead.push_back(std::move(*more));
        }
        if (!ahead.empty()) {
          std::vector<GrayView> next;
          std::vector<RowRuns> next_rows;
          for (const PagePtr& p : ahead) {
            next.push_back(p->up.view);
            next_rows.push_back(rows_read(p->out.lines, e.crop, p->up.view.height));
          }
          try {
            models->prefetch_pages(next, next_rows);
          } catch (...) {  // its set_pages uploads them again, and meets the error then, if it is still there
          }
        }
      }
      std::vector<int32_t> page_of, lengths, gated;
      std::vector<LineBox> boxes;
      std::vector<CtcLine> decoded;
      std::vector<FrameCandidates> cands;
      std::vector<BeamRule> rules;  // the gated lines' (detail::beam_rule)
      std::vector<int8_t> unsure;
      // the group's runs, [a, b) of items: one bucket's lines, at most line_batch
      std::vector<std::pair<size_t, size_t>> runs;
      for (size_t a = 0; a < items.size();) {
        size_t b = a;
        while (b < items.size() && items[b].bucket == items[a].bucket && b - a < static_cast<size_t>(o.line_batch)) {
          ++b;
        }
        runs.emplace_back(a, b);
        a = b;
      }
      const auto lines_of = [&](size_t a, size_t b) {
        page_of.clear();
        boxes.clear();
        for (size_t i = a; i < b; ++i) {
          page_of.push_back(items[i].page);
          boxes.push_back(group[items[i].page]->out.lines[items[i].line].box);
        }
      };
      const auto run_failed = [&](size_t a, size_t b, const std::exception_ptr& ep) {
        for (size_t i = a; i < b; ++i) {
          if (!errors[items[i].page]) errors[items[i].page] = ep;
        }
        if (models->broken()) fail(ep);
      };
      // A run's decodings read into its lines: the lines under the beam's gate their candidates now (candidates_of:
      // the run's slot's, or the last run's), while the run's outputs are there, their beam on a CPU thread with the
      // rest of the page's finish; a device that gives none leaves them greedy.
      const auto read_run = [&](size_t a, size_t b, const std::function<bool(std::span<const int32_t>, int,
                                                                         std::vector<FrameCandidates>&)>& candidates_of) {
        unsure.assign(b - a, -1);
        if (e.beam.on()) {
          gated.clear();
          rules.clear();
          for (size_t i = a; i < b; ++i) {
            if (errors[items[i].page]) continue;
            const BeamRule rule = detail::beam_rule(e, decoded[i - a], vocab);
            if (detail::decoded_confidence(decoded[i - a], vocab, e.char_confidence) < rule.gate) {
              gated.push_back(static_cast<int32_t>(i - a));
              rules.push_back(rule);
            }
          }
          try {
            if (!gated.empty() && candidates_of(gated, e.beam.topk, cands)) {
              for (size_t j = 0; j < gated.size(); ++j) {
                const size_t i = a + static_cast<size_t>(gated[j]);
                group[items[i].page]->unsure.push_back({static_cast<size_t>(items[i].line),
                                                         lengths[static_cast<size_t>(gated[j])], std::move(cands[j]),
                                                         rules[j]});
                unsure[static_cast<size_t>(gated[j])] = 1;
              }
            }
          } catch (...) {
            const std::exception_ptr ep = std::current_exception();
            for (const int32_t r : gated) {
              std::exception_ptr& err = errors[items[a + static_cast<size_t>(r)].page];
              if (!err) err = ep;
            }
          }
        }
        for (size_t i = a; i < b; ++i) {
          std::exception_ptr& err = errors[items[i].page];
          if (err || unsure[i - a] > 0) continue;
          try {
            detail::read_line(group[items[i].page]->out.lines[items[i].line], decoded[i - a], lengths[i - a],
                              e.crop, vocab, nullptr, 0, nullptr, e.char_confidence);
          } catch (...) {
            err = std::current_exception();
          }
        }
      };
      const auto last_run = [&](std::span<const int32_t> rows, int topk, std::vector<FrameCandidates>& out) {
        return models->candidates(rows, topk, out);
      };
      const int slots = models->run_slots();
      if (slots <= 0) {  // one run at a time (the CPU device's, and a GPU's without slots)
        for (const auto& [a, b] : runs) {
          lines_of(a, b);
          try {
            models->recognize(page_of, boxes, items[a].bucket, e.crop, decoded, lengths);
            ++recognize_runs;
            lines += static_cast<int64_t>(b - a);
          } catch (...) {
            run_failed(a, b, std::current_exception());
            continue;
          }
          read_run(a, b, last_run);
        }
      } else {  // up to `slots` runs queued ahead, each read as it is done, while the device goes on with the next
        std::vector<int8_t> begun(runs.size(), 0);  // 1: queued in slot r % slots; 0: declined (recognize); -1: failed
        size_t next = 0;
        for (size_t r = 0; r < runs.size(); ++r) {
          for (; next < runs.size() && next < r + static_cast<size_t>(slots); ++next) {
            const auto [a, b] = runs[next];
            lines_of(a, b);
            try {
              begun[next] = models->begin_run(static_cast<int>(next % slots), page_of, boxes, items[a].bucket, e.crop)
                                ? 1 : 0;
            } catch (...) {
              begun[next] = -1;
              run_failed(a, b, std::current_exception());
            }
          }
          const auto [a, b] = runs[r];
          if (begun[r] < 0) continue;
          const int slot = static_cast<int>(r % slots);
          try {
            if (begun[r] == 1) {
              models->end_run(slot, decoded, lengths);
            } else {
              lines_of(a, b);
              models->recognize(page_of, boxes, items[a].bucket, e.crop, decoded, lengths);
            }
            ++recognize_runs;
            lines += static_cast<int64_t>(b - a);
          } catch (...) {
            run_failed(a, b, std::current_exception());
            continue;
          }
          if (begun[r] == 1) {
            read_run(a, b, [&](std::span<const int32_t> rows, int topk, std::vector<FrameCandidates>& out) {
              return models->candidates_of(slot, rows, topk, out);
            });
          } else {
            read_run(a, b, last_run);
          }
        }
      }
      for (size_t g = 0; g < group.size(); ++g) {
        PagePtr& p = group[g];
        if (errors[g]) {
          fail_page(*p, errors[g]);
        } else {
          cpu_task([this, p](int k) { for_page(*p, [&] { finish(*p, k); }); });
        }
      }
    }
  }

  void finish(Page& p, int k) {
    OcrPage& out = p.out;
    if (detail::rescoring(e)) {  // the beam's n best, rescored with the line above, as the CPU engine reads them
      std::vector<detail::UnsureLine> waiting;
      for (Page::Unsure& u : p.unsure) {
        detail::UnsureLine w;
        w.line = u.line;
        w.length = u.length;
        w.nbest = ctc_beam_nbest(u.frames, u.rule, e.language_model.get(), u.rule.width);
        waiting.push_back(std::move(w));
      }
      detail::rescore_page(out, waiting, e, vocab);
    } else {
      for (Page::Unsure& u : p.unsure) {  // the beam's lines (EngineOptions::beam), as the CPU engine reads them
        const CtcLine d = detail::beam_read(u.frames, u.rule, e);
        detail::read_line(out.lines[u.line], d, u.length, e.crop, vocab, nullptr, 0, nullptr, e.char_confidence);
      }
    }
    p.unsure.clear();
    out.ms.recognize = ms_since(p.lines_start);
    detail::finish_page(out, order[k].get(), e);  // the gate, the split and the order, as the CPU engine's
    out.ms.total = ms_since(p.start);
    ++pages;
    put_ready(p);
  }

  // ---- the caller's side
  // A page into the pipeline: numbered once there is room, its first steps a CPU task.
  size_t give(const PagePtr& page) {
    std::unique_lock lk(m);
    cv.wait(lk, [&] { return stopping || submitted - delivered < static_cast<size_t>(o.in_flight); });
    if (error) std::rethrow_exception(error);
    if (closed || stopping) throw Error("Pipeline::submit: the pipeline is closed");
    page->index = submitted++;
    lk.unlock();
    const size_t index = page->index;
    cpu_task([this, page](int k) { for_page(*page, [&] { start(page, k); }); });
    return index;
  }
  size_t submit(GrayImage image, PageTask task = {}, Kind kind = Kind::kRead) {
    if (image.pixels.empty() || image.width <= 0 || image.height <= 0) throw Error("Pipeline::submit: an empty page");
    auto page = std::make_shared<Page>();
    page->kind = kind;
    page->task = std::move(task);
    page->image = std::move(image);
    return give(page);
  }
  size_t submit_order(OcrPage p) {
    auto page = std::make_shared<Page>();
    page->kind = Kind::kOrder;
    page->out = std::move(p);
    return give(page);
  }

  void close() {
    {
      std::lock_guard lk(m);
      closed = true;
    }
    cv.notify_all();
  }

  std::optional<OcrPage> next() {
    std::unique_lock lk(m);
    if (by_finished) throw Error("Pipeline::next: this stream's pages are taken by next_finished");
    cv.wait(lk, [&] {
      return error || ready.count(taken) || failed.count(taken) || (closed && taken == submitted) || stopping;
    });
    if (error) std::rethrow_exception(error);
    if (const auto f = failed.find(taken); f != failed.end()) {  // this page's error; the next page goes on
      const std::exception_ptr ep = f->second;
      failed.erase(f);
      ++taken;
      std::rethrow_exception(ep);
    }
    auto it = ready.find(taken);
    if (it == ready.end()) return std::nullopt;
    OcrPage out = std::move(it->second);
    ready.erase(it);
    ++taken;
    return out;
  }

  // The first given among the pages done, as each finishes.
  std::optional<Pipeline::Finished> next_finished() {
    std::unique_lock lk(m);
    by_finished = true;
    cv.wait(lk, [&] {
      return error || !ready.empty() || !failed.empty() || (closed && taken == submitted) || stopping;
    });
    if (error) std::rethrow_exception(error);
    const size_t r = ready.empty() ? SIZE_MAX : ready.begin()->first;
    const size_t f = failed.empty() ? SIZE_MAX : failed.begin()->first;
    if (r == SIZE_MAX && f == SIZE_MAX) return std::nullopt;
    Pipeline::Finished out;
    if (f < r) {
      out.number = f;
      out.error = failed.begin()->second;
      failed.erase(failed.begin());
    } else {
      out.number = r;
      out.page = std::move(ready.begin()->second);
      ready.erase(ready.begin());
    }
    ++taken;
    return out;
  }
};

Pipeline::Pipeline(const std::filesystem::path& set, PipelineOptions options)
    : impl_(std::make_unique<Impl>(set, std::move(options))) {}

Pipeline::Pipeline(const std::filesystem::path& set, PipelineOptions options, std::unique_ptr<PipelineModels> models)
    : impl_(std::make_unique<Impl>(set, std::move(options), std::move(models))) {
  if (!impl_->models) throw Error("Pipeline: no models");
}

Pipeline::~Pipeline() = default;

size_t Pipeline::submit(GrayImage page) { return impl_->submit(std::move(page)); }

size_t Pipeline::submit(GrayImage page, PageTask task) { return impl_->submit(std::move(page), std::move(task)); }

size_t Pipeline::submit_detect(GrayImage page) {
  return impl_->submit(std::move(page), PageTask{}, Impl::Kind::kDetect);
}

size_t Pipeline::submit_order(OcrPage page) { return impl_->submit_order(std::move(page)); }

void Pipeline::close() { impl_->close(); }

std::optional<OcrPage> Pipeline::next() { return impl_->next(); }

std::optional<Pipeline::Finished> Pipeline::next_finished() { return impl_->next_finished(); }

std::vector<OcrPage> Pipeline::ocr(std::span<const GrayView> pages) {
  std::vector<OcrPage> out;
  out.reserve(pages.size());
  const size_t base = [&] {
    std::lock_guard lk(impl_->m);
    return impl_->submitted;
  }();
  if (base != impl_->taken) throw Error("Pipeline::ocr: pages given by submit are still in it");
  std::exception_ptr first_error;
  auto take = [&] {
    try {
      out.push_back(*impl_->next());
    } catch (...) {
      if (!first_error) first_error = std::current_exception();
      out.emplace_back();
    }
  };
  for (const GrayView& p : pages) {
    if (!p.data || p.width <= 0 || p.height <= 0) throw Error("Pipeline::ocr: an empty page");
    GrayImage copy{p.width, p.height, std::vector<uint8_t>(static_cast<size_t>(p.width) * p.height)};
    for (int y = 0; y < p.height; ++y) {
      std::copy(p.data + y * p.stride, p.data + y * p.stride + p.width,
                copy.pixels.data() + static_cast<size_t>(y) * p.width);
    }
    impl_->submit(std::move(copy));
    // take what is out as it comes, so the pages in flight stay few
    std::unique_lock lk(impl_->m);
    while (impl_->ready.count(impl_->taken) || impl_->failed.count(impl_->taken)) {
      lk.unlock();
      take();
      lk.lock();
    }
  }
  while (out.size() < pages.size()) take();
  if (first_error) std::rethrow_exception(first_error);  // every page through first: the pipeline goes on
  return out;
}

Device Pipeline::device() const { return impl_->models->device(); }

bool Pipeline::stopped() const {
  std::lock_guard lk(impl_->m);
  return impl_->stopping && impl_->error != nullptr;
}

PipelineStats Pipeline::stats() const {
  PipelineStats s;
  s.pages = impl_->pages;
  s.lines = impl_->lines;
  s.orient_runs = impl_->orient_runs;
  s.detect_runs = impl_->detect_runs;
  s.recognize_runs = impl_->recognize_runs;
  return s;
}

const CropRule& Pipeline::crop() const { return impl_->e.crop; }

std::filesystem::path gpu_set_model(const std::filesystem::path& set, const std::string& name, Precision precision) {
  auto file = [&](const char* kind) { return set / (name + kind + ".onnx"); };
  std::filesystem::path f;
  switch (precision) {
    case Precision::kFp32: f = file(""); break;
    case Precision::kFp16: f = file(".fp16"); break;
    case Precision::kInt8: f = file(".int8-sym"); break;
    case Precision::kAuto:
      f = file(".fp16");
      if (!std::filesystem::is_regular_file(f)) f = file("");
      break;
  }
  if (!std::filesystem::is_regular_file(f)) {
    throw Error(f.string() + ": the set has no " +
                (precision == Precision::kAuto ? std::string("fp16 or fp32") : std::string(precision_name(precision))) +
                " file for " + name + " on the GPU");
  }
  return f;
}

#if !(defined(CARBON_WITH_CUDA) && defined(CARBON_WITH_TENSORRT))
bool cuda_pipeline_available() { return false; }

std::unique_ptr<PipelineModels> cuda_pipeline_models(const std::filesystem::path&, const EngineOptions&,
                                                     const PipelineOptions&) {
  throw Error("the GPU pipeline needs CUDA and TensorRT, not built in");
}
#endif

}  // namespace carbon
