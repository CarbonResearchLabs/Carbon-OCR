// The OCR pipeline for many pages at once: pages go in and their
// results come out in the order given, while the stages work on the pages in
// flight, each model batched across them.
//
//   prepare     CPU threads: each page at the detector's scale, and orientation's
//               thumbnail of it
//   orient      the thumbnails of up to page_batch pages in one run; the turn each
//               asks for (only a quarter turn, only when sure)
//   upright     CPU threads: the page turned and levelled (deskew), its detector input
//   detect      up to page_batch pages of one padded size in one run, the maps
//               thresholded (on the GPU: cuda::threshold_det, only the masks come
//               back) and decoded into lines on the upright page; a page of tiny
//               text detected again at a larger scale, in strips, and the passes
//               merged, as the CPU engine does it (on a GPU the strips run on
//               TensorRT too, at a profile of their own)
//   recognize   the lines of every page waiting, from any of them, by width bucket,
//               up to line_batch a run: cropped (on the GPU: cuda::crop_lines, every
//               line of every page in one set of launches), read, CTC-decoded (on the
//               GPU fused with the head's last convolution: cuda::ctc_head_argmax,
//               only ids and probabilities come back)
//   assemble    CPU threads: lines split at wide gaps, reading order by the order
//               model or the XY-cut, blocks and tables
//
// Each model stage is a thread of its own (on the GPU a CUDA stream each), joined
// by bounded queues, so orientation, detection and recognition of different
// pages run at once; at most in_flight pages are in the pipeline, and submit
// waits for room.  On the CPU (Device::kCpu) the models run on the set's files as
// the CPU engine chooses them, multi-threaded, the detector whole (the engine runs
// its head itself, det_head.h), and a page's result is the CPU engine's
// (carbon/engine.h; the same steps, engine_steps.h) but for that head's rounding.
// On a GPU (Device::kCuda: CARBON_WITH_CUDA and TensorRT) they run on TensorRT from the
// set's files at engine.precision (gpu_set_model: FP16 by default, or FP32, or symmetric
// INT8), detection padded to a few fixed sizes (1024 x 800, 800 x 1024,
// 1024 x 1024 at a long side of 1024) and batched in powers of two up to
// page_batch, each an exact profile (a CUDA graph).  The second detection pass's
// larger page fits none of those sizes: its strips run on a session of det's file
// of their own, at one profile that holds every size they come in (to
// second_pass_long_side square), and a page takes the pass where the CPU's would.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "carbon/deskew.h"
#include "carbon/engine.h"
#include "carbon/image.h"

namespace carbon {

enum class Device : uint8_t { kCpu, kCuda };

struct PipelineOptions {
  EngineOptions engine;          // the recognizer, the crop rule, orientation, deskew, order, splitting, tables;
                                 // engine.backend and engine.precision the CPU device's models (none and auto:
                                 // the fastest the set has); the GPU runs the set's FP16 files
  std::optional<Device> device;  // none: CUDA where it is built in with TensorRT and a GPU is there, else the CPU
  int page_batch = 8;            // pages an orientation or detection run holds at most
  int line_batch = 256;          // lines a recognition run holds at most
  int in_flight = 32;            // pages in the pipeline at once: submit waits past it
  int threads = 0;               // CPU threads preparing and assembling pages; 0: the physical cores
  int model_threads = 0;         // the CPU device: threads a model run uses; 0: the physical cores
  // CUDA
  int gpu = 0;
  std::filesystem::path engine_cache;  // TensorRT's built engines; empty: built at every open (minutes)
  bool fused_head = true;  // the recognizer's trunk and cuda::ctc_head_argmax where the set has
                           // <rec>.features.fp16.onnx and <rec>.head.bin; else <rec>.onnx and cuda::ctc_greedy
  bool prefetch = true;    // the next group's pages given to the models while the current one is read (prefetch_pages)
  // A detection run's pages placed (their lines and pictures from the maps, and any second pass) by the CPU threads,
  // not by the one thread that runs the detector, which goes on to the next run. The CUDA device's models only: the
  // CPU device's pipeline places them on that thread, as before. A page's lines are the same either way.
  bool place_on_workers = true;
  // The recognizer's runs as CUDA graphs: a run's lines padded to the next of 8, 16, 32 ... line_batch rows (the rows
  // past its lines read and their results left), so each width's runs take a few shapes, each replayed as one graph
  // instead of TensorRT's enqueue of every layer. A line's result is its own: the same with it on or off.
  bool rec_graphs = true;
  // The recognizer's runs of a group queued this many at once on the GPU (each in a slot of its outputs), each read
  // as it is done while the device goes on with the next, rather than waited for one by one; 0: one at a time. The
  // FP16 trunk and fused head only (FP32 and INT8 on the GPU run one at a time). The same lines either way.
  int rec_slots = 3;
  // A page's skew (carbon/deskew.h find_skew) found while orientation reads its thumbnail on the GPU, rather than
  // after: the skew deskew takes where orientation leaves the page unturned (a turned page's is found again on it,
  // as before). The CUDA device's pipeline only. The same skew either way.
  bool skew_beside_orient = true;
  // Deskew's search (find_skew) with its angles' scores counted on the GPU (carbon::cuda::SkewSearch): the same skew,
  // bit for bit, with about 4.5 ms less of a CPU thread a page. With skew_beside_orient, a stage of its own searches
  // a batch of pages at a time, a launch a round for the batch; a turned page's on its CPU thread, through the
  // device. The CUDA device's pipeline only.
  bool skew_on_gpu = true;
  // The fused head's products summed in FP16 by the tensor cores, 64 at a time (cuda::ctc_head_argmax's
  // fp16_accumulate): twice the FP32-accumulating rate on GeForce cards (sm_86, sm_89). The logits move by about
  // 1e-3, so it is off until graded.
  bool head_fp16_accumulate = false;
};

// What the pipeline has done: its runs and what they held.
struct PipelineStats {
  int64_t pages = 0, lines = 0;
  int64_t orient_runs = 0, detect_runs = 0, recognize_runs = 0;
  double pages_per_detect_run() const { return detect_runs ? 1.0 * pages / detect_runs : 0.0; }
  double lines_per_recognize_run() const { return recognize_runs ? 1.0 * lines / recognize_runs : 0.0; }
};

// The rows of a page a group's crops read, [first, last) runs in order, apart (pipeline.cpp's rows_read); empty:
// every row.
using RowRuns = std::vector<std::pair<int, int>>;

// The pages' models, on one device.  The pipeline's stages call each from one
// thread of their own; implementations hold the sessions and buffers.
class PipelineModels {
 public:
  virtual ~PipelineModels() = default;
  virtual Device device() const = 0;
  // Orientation logits, [n][13], for n thumbnails ([n][side][side] ink maps).
  virtual std::vector<float> orient(const float* thumbs, int n, int side) = 0;
  // The size, (height, width), a page at the detector's scale is padded to for a
  // detection run (pages batch together only at the same size): multiples of 32.
  virtual std::pair<int, int> detect_size(int width, int height) const = 0;
  // The detections of pages at the detector's scale, all of detect_size (ph x pw),
  // at that scale.
  virtual std::vector<Detection> detect(std::span<const GrayView> pages, int ph, int pw, const DetRule& rule) = 0;
  // Whether the device runs the second detection pass (carbon/detect.h), and its
  // runs: one page's input, [1, 1, h, w] float32 (an ink map, h and w multiples of
  // 32, any size), its maps as float32; the detect stage calls it.  Both devices'
  // do (a GPU's unless the pass is off, DetRule::second_pass_below 0); a device's
  // that does not, its pages take no second pass.
  virtual bool second_pass() const { return false; }
  virtual Tensor detect_one(const Tensor& input);
  // Whether the device can run nothing more: an error a failed run left that every later run would meet too (a
  // GPU's sticky error: an illegal address, a launch failure, a lost device). Asked after a failed run; where so,
  // the pipeline stops, its error that run's, rather than fail every page from then on.
  virtual bool broken() { return false; }
  // The pages the recognize runs that follow crop from (a group of upright pages,
  // alive until the next call): on a GPU, uploaded once for all of them. rows[i], where
  // given, are the rows page i's crops read (RowRuns): a device may move those alone.
  virtual void set_pages(std::span<const GrayView> pages, std::span<const RowRuns> rows) = 0;
  // The group of pages after the current one, given while the current one is read (alive until its own
  // set_pages, which follows with these same pages): a device may start their upload now, so it overlaps the
  // current group's runs. Nothing by default.
  virtual void prefetch_pages(std::span<const GrayView> pages, std::span<const RowRuns> rows) {
    (void)pages;
    (void)rows;
  }
  // The lines boxes[i] of page page_of[i] (set_pages'), cropped by `crop` at bucket
  // width bw: their CTC decodings and the frames read (each crop's own width /
  // frame_px, at most the model's frames).
  virtual void recognize(std::span<const int32_t> page_of, std::span<const LineBox> boxes, int bw,
                         const CropRule& crop, std::vector<CtcLine>& lines, std::vector<int32_t>& lengths) = 0;
  // The beam's candidates (carbon/beam.h) of the lines rows[j] of the last recognize run (asked before the next):
  // each its frames' topk likeliest classes but the blank, and the blank, over its own frames (the run's
  // lengths). False: this device gives none, and those lines keep their greedy decoding (the default).
  virtual bool candidates(std::span<const int32_t> rows, int topk, std::vector<FrameCandidates>& out) {
    (void)rows;
    (void)topk;
    (void)out;
    return false;
  }
  // Runs queued ahead (a GPU's): how many recognize runs the device holds at once, each in a slot of its own; 0, none
  // (recognize, one run at a time: the default). begin_run queues a run's lines (as recognize's) in a slot and returns
  // at once; end_run waits for that run and gives its decodings and frames, in the order the runs were begun; the
  // beam's candidates of that run are candidates_of(slot, ...), between its end_run and the slot's next begin_run.
  // begin_run declines a run (false) the device reads elsewhere (a width past its buckets): recognize reads it.
  virtual int run_slots() const { return 0; }
  virtual bool begin_run(int slot, std::span<const int32_t> page_of, std::span<const LineBox> boxes, int bw,
                         const CropRule& crop);
  virtual void end_run(int slot, std::vector<CtcLine>& lines, std::vector<int32_t>& lengths);
  virtual bool candidates_of(int slot, std::span<const int32_t> rows, int topk, std::vector<FrameCandidates>& out) {
    (void)slot;
    return candidates(rows, topk, out);
  }
  // Pages' skews as carbon::find_skew finds them (the same degrees and gain), searched on the device together, from
  // any thread; false where the device does not search them (the caller searches them on the CPU).
  virtual bool find_skews(std::span<const GrayView> pages, double max_degrees, std::vector<Skew>& out) {
    (void)pages;
    (void)max_degrees;
    (void)out;
    return false;
  }
};

class Pipeline {
 public:
  explicit Pipeline(const std::filesystem::path& set, PipelineOptions options = {});
  // With models of the caller's own in place of a device's (a device of its own, or a
  // wrapper of cpu_pipeline_models' or cuda_pipeline_models'): options.device is not
  // used; the set gives the vocabulary, the crop rule and the order model as above.
  Pipeline(const std::filesystem::path& set, PipelineOptions options, std::unique_ptr<PipelineModels> models);
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  // Gives the pipeline a page, its number from 0 in the order given; waits while
  // in_flight pages are in it.  Throws Error after close, or once a stage failed.
  size_t submit(GrayImage page);
  // A page read by its task (PageTask, carbon/engine.h): as given (no turn, so no orientation run, and no deskew),
  // or from the lines found on it already (no detection), as the CPU engine reads such a page.
  size_t submit(GrayImage page, PageTask task);
  // A page's lines found and not read (a text layer's page, its words put into them: carbon/textlayer.h): the
  // page as given at the detector's scale, detected in the detect stage's batches, its second pass where it takes
  // one, as LineFinder::detect finds them on the CPU; its result their boxes and scores, its pictures and picture
  // mask, no text.
  size_t submit_detect(GrayImage page);
  // A page read otherwise (from its text layer) put in reading order on the pipeline's CPU threads, as
  // Engine::order puts it: its result that page in order.
  size_t submit_order(OcrPage page);
  // No more pages: next() returns nullopt once every page given is out.
  void close();
  // The next page's result, in the order given; waits for it.  A page that met an
  // error (in any step of its own, or in a model run that held it: every page of a
  // failed run fails with it) throws that error, and the stream goes on, as
  // Engine::next does; an error outside every page's work ends the pipeline, and
  // every call throws it.
  std::optional<OcrPage> next();
  // A page as it finishes: its number, and its result or its error.
  struct Finished {
    size_t number = 0;
    OcrPage page;
    std::exception_ptr error;
  };
  // The next page to finish, the first given among those done, waiting for one; nullopt once close() was called
  // and every page given is out. For a caller with pages from many sources at once (a server): a slow page holds
  // back no other. A stream takes its results by next or by next_finished, not both (next throws once
  // next_finished has taken one). An error outside every page's work throws, as next's.
  std::optional<Finished> next_finished();
  // Every page through, and their results in their order (copies the pages).  Throws
  // the first page's error, once every page is through, so the pipeline goes on.
  std::vector<OcrPage> ocr(std::span<const GrayView> pages);

  Device device() const;
  PipelineStats stats() const;
  // Whether an error outside every page's work ended the pipeline (its device broken, PipelineModels::broken):
  // from then on submit and next throw it.
  bool stopped() const;
  const CropRule& crop() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The CPU device's models (Device::kCpu): the set's files as the CPU engine chooses
// them (the detector whole), each run on `threads` threads.
std::unique_ptr<PipelineModels> cpu_pipeline_models(const std::filesystem::path& set, const EngineOptions& o,
                                                    int threads);
// The GPU's (Device::kCuda): TensorRT, CUDA streams and the cuda:: kernels; throws
// Error where CUDA or TensorRT is not built in.
std::unique_ptr<PipelineModels> cuda_pipeline_models(const std::filesystem::path& set, const EngineOptions& o,
                                                     const PipelineOptions& p);
// The file a set's model runs on the GPU. TensorRT builds strongly typed networks, so the file is the
// precision: fp16 <name>.fp16.onnx, fp32 <name>.onnx, int8 <name>.int8-sym.onnx (symmetric Q/DQ,
// the export's TensorRT file); auto the FP16 file where the set has it, else the FP32 one. Throws Error
// where the set has no such file. The recognizer at fp16 and auto runs its trunk and fused head instead
// (<rec>.features.fp16.onnx, <rec>.head.bin) where the set has them and fused_head is on, else whole in FP32.
std::filesystem::path gpu_set_model(const std::filesystem::path& set, const std::string& name, Precision precision);
// Whether this build can run the pipeline on a GPU (CUDA and TensorRT in, a device there).
bool cuda_pipeline_available();

}  // namespace carbon
