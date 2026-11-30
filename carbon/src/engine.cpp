// The OCR pipeline v0 on the CPU (carbon/engine.h).

#include "carbon/engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <latch>
#include <exception>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <unordered_map>

#include "carbon/deskew.h"
#include "carbon/error.h"
#include "carbon/image.h"
#include "carbon/lm.h"
#include "carbon/session.h"
#include "carbon/strips.h"
#include "det_head.h"
#include "engine_steps.h"
#include "escape_scan.h"
#include "net/net.h"
#include "net/onnx.h"

namespace carbon {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// ---------------------------------------------------------------- the vocabulary

void put_utf8(std::string& out, uint32_t c) {
  if (c < 0x80) {
    out += static_cast<char>(c);
  } else if (c < 0x800) {
    out += static_cast<char>(0xC0 | (c >> 6));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    out += static_cast<char>(0xE0 | (c >> 12));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (c >> 18));
    out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  }
}

// A JSON string at s[i] (at its opening quote); i ends past its closing quote.
std::string json_string(const std::string& s, size_t& i) {
  auto bad = [] { throw Error("load_vocab: a malformed string"); };
  if (i >= s.size() || s[i] != '"') bad();
  std::string out;
  auto hex4 = [&](size_t at) {
    if (at + 4 > s.size()) bad();
    return static_cast<uint32_t>(std::stoul(s.substr(at, 4), nullptr, 16));
  };
  for (++i; i < s.size() && s[i] != '"'; ++i) {
    if (s[i] != '\\') {
      out += s[i];
      continue;
    }
    if (++i >= s.size()) bad();
    switch (s[i]) {
      case '"': out += '"'; break;
      case '\\': out += '\\'; break;
      case '/': out += '/'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'n': out += '\n'; break;
      case 'r': out += '\r'; break;
      case 't': out += '\t'; break;
      case 'u': {
        uint32_t c = hex4(i + 1);
        i += 4;
        if (c >= 0xD800 && c < 0xDC00 && i + 6 < s.size() && s[i + 1] == '\\' && s[i + 2] == 'u') {
          const uint32_t lo = hex4(i + 3);
          c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
          i += 6;
        }
        put_utf8(out, c);
        break;
      }
      default: bad();
    }
  }
  if (i >= s.size()) bad();
  ++i;
  return out;
}

// ---------------------------------------------------------------- reading order

double lo(const LineBox& b, int axis) { return axis ? b.y0 : b.x0; }
double hi(const LineBox& b, int axis) { return axis ? b.y1 : b.x1; }

// The widest gap along an axis (0: x, 1: y) that no box crosses, and where it is, over boxes sorted by their low
// edge on that axis.
std::pair<double, double> widest_gap(std::span<const size_t> sorted, std::span<const LineBox> b, int axis) {
  double end = hi(b[sorted[0]], axis), best = 0, at = 0;
  for (size_t k = 1; k < sorted.size(); ++k) {
    const double start = lo(b[sorted[k]], axis);
    if (start > end && start - end > best) {
      best = start - end;
      at = (start + end) / 2;
    }
    end = std::max(end, hi(b[sorted[k]], axis));
  }
  return {best, at};
}

// The XY-cut: the boxes sorted once by each axis's low edge, then, level by level, the widest gap of each axis
// found by a linear scan and both sorted arrays partitioned stably at the gap chosen, so each part stays sorted. A
// part with no gap is read top to bottom, then left to right. `choose(gx, gy)` picks the axis (0: x, 1: y) of two
// gaps of which one at least is open. Iterative, the first part before the second, so a page of thousands of lines
// recurses nowhere; ties broken by the boxes' order, so equal boxes keep it.
template <class Choose>
void xy_cut_order(std::span<const size_t> idx, std::span<const LineBox> b, Choose choose, std::vector<size_t>& out) {
  if (idx.size() <= 1) {
    out.insert(out.end(), idx.begin(), idx.end());
    return;
  }
  auto by = [&](int axis) {
    std::vector<size_t> v(idx.begin(), idx.end());
    std::sort(v.begin(), v.end(), [&](size_t p, size_t q) {
      return lo(b[p], axis) != lo(b[q], axis) ? lo(b[p], axis) < lo(b[q], axis) : p < q;
    });
    return v;
  };
  std::vector<size_t> xs = by(0), ys = by(1);
  std::vector<std::pair<size_t, size_t>> todo{{0, xs.size()}};  // parts [a, z) of both arrays, the next on top
  while (!todo.empty()) {
    const auto [a, z] = todo.back();
    todo.pop_back();
    const std::span<size_t> x(xs.data() + a, z - a), y(ys.data() + a, z - a);
    if (z - a <= 1) {
      out.insert(out.end(), x.begin(), x.end());
      continue;
    }
    const auto [gx, atx] = widest_gap(x, b, 0);
    const auto [gy, aty] = widest_gap(y, b, 1);
    if (gx > 0 || gy > 0) {
      const int axis = choose(gx, gy);
      const double at = axis ? aty : atx;
      auto before = [&](size_t i) { return hi(b[i], axis) <= at; };
      const size_t m = static_cast<size_t>(std::stable_partition(x.begin(), x.end(), before) - x.begin());
      if (m > 0 && m < x.size()) {
        std::stable_partition(y.begin(), y.end(), before);
        todo.push_back({a + m, z});  // after the first part
        todo.push_back({a, a + m});
        continue;
      }
      // the gap parts nothing (a box past it ends before it: an inverted box, x1 < x0): the part is a leaf, not
      // cut again and again (x, partitioned stably to one side, keeps its order)
    }
    std::vector<size_t> leaf(y.begin(), y.end());
    std::sort(leaf.begin(), leaf.end(), [&](size_t p, size_t q) {
      if (b[p].y0 != b[q].y0) return b[p].y0 < b[q].y0;
      return b[p].x0 != b[q].x0 ? b[p].x0 < b[q].x0 : p < q;
    });
    out.insert(out.end(), leaf.begin(), leaf.end());
  }
}

void xy_cut(std::vector<size_t> idx, std::span<const LineBox> b, std::vector<size_t>& out) {
  // a column gutter before the space between lines
  xy_cut_order(idx, b, [](double gx, double gy) { return gx > gy ? 0 : 1; }, out);
}

// The XY-cut over blocks, its gaps in the page's own units: a gap across the page (a gutter) in median character
// widths `cw`, a gap down it in median line heights `lh`. The gutter wins where it is at least as wide in its units,
// so a page's columns are cut before the space between its paragraphs, which in raw pixels is often the wider.
void unit_xy_cut(std::vector<size_t> idx, std::span<const LineBox> b, double cw, double lh, std::vector<size_t>& out) {
  xy_cut_order(idx, b, [&](double gx, double gy) { return gx > 0 && gx / cw >= gy / lh ? 0 : 1; }, out);
}

// ---------------------------------------------------------------- output

void json_escape(std::string& out, const std::string& s) {
  out += '"';
  for (size_t i = 0; i < s.size();) {
    const size_t j = detail::special_from(s, i);
    out.append(s, i, j - i);  // the run that is written as itself
    if (j == s.size()) break;
    i = j + 1;
    const unsigned char c = static_cast<unsigned char>(s[j]);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out += kHex[c >> 4];
          out += kHex[c & 15];
        } else {
          out += static_cast<char>(c);  // ' & < >: JSON writes them as themselves
        }
    }
  }
  out += '"';
}

// A number in fixed notation with `digits` decimals, as printf's "%.Nf" writes it where the C library rounds the
// exact binary value: std::to_chars, with no format to parse and no locale.
void put_fixed(std::string& out, double v, int digits) {
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  char buf[48];
  const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::fixed, digits);
  out.append(buf, r.ptr);
#else
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", digits, v);
  out += buf;
#endif
}

void put_box(std::string& out, const LineBox& b) {
  out += '[';
  put_fixed(out, b.x0, 1);
  out += ", ";
  put_fixed(out, b.y0, 1);
  out += ", ";
  put_fixed(out, b.x1, 1);
  out += ", ";
  put_fixed(out, b.y1, 1);
  out += ']';
}

std::string box_json(const LineBox& b) {
  std::string s;
  put_box(s, b);
  return s;
}

std::vector<Tensor> one(Tensor t) {
  std::vector<Tensor> v;
  v.push_back(std::move(t));
  return v;
}

int round_up(int v, int step) { return (v + step - 1) / step * step; }

// ---------------------------------------------------------------- the gate's reading of a text

// A text's characters, spaces aside, by kind: letters and digits; rules and marks (_ - — – . | = ~ · • / \); the
// rest (punctuation, symbols).
struct TextKinds {
  int alnum = 0, marks = 0, other = 0;
  int chars() const { return alnum + marks + other; }
};

TextKinds kinds_of(const std::string& t) {
  TextKinds k;
  for (size_t i = 0; i < t.size();) {
    const unsigned char c = static_cast<unsigned char>(t[i]);
    size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
    if (i + n > t.size()) n = 1;
    uint32_t cp = n == 1 ? c : c & (0x7Fu >> n);
    for (size_t j = 1; j < n; ++j) cp = cp << 6 | (static_cast<unsigned char>(t[i + j]) & 0x3Fu);
    i += n;
    if (cp == ' ' || cp == '\t') continue;
    switch (cp) {
      case '_': case '-': case '.': case '|': case '=': case '~': case '/': case '\\':
      case 0x2014: case 0x2013: case 0xB7: case 0x2022:
        ++k.marks;
        continue;
      default: break;
    }
    const bool ascii_alnum = cp < 0x80 && std::isalnum(static_cast<int>(cp));
    const bool letter = cp >= 0xC0 && cp != 0xD7 && cp != 0xF7 && !(cp >= 0x2B0 && cp <= 0x36F) &&
                        !(cp >= 0x2000 && cp <= 0x2BFF) && !(cp >= 0x3000 && cp <= 0x303F) &&
                        !(cp >= 0xFF00 && cp <= 0xFF20);
    ++(ascii_alnum || letter ? k.alnum : k.other);
  }
  return k;
}

// The characters of a text, by code points.
int code_points(const std::string& s) {
  int n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

// A text's one character, spaces aside, where it has one alone; 0 otherwise.
uint32_t lone_char(const std::string& t) {
  uint32_t got = 0;
  int n = 0;
  for (size_t i = 0; i < t.size();) {
    const unsigned char c = static_cast<unsigned char>(t[i]);
    size_t k = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
    if (i + k > t.size()) k = 1;
    uint32_t cp = k == 1 ? c : c & (0x7Fu >> k);
    for (size_t j = 1; j < k; ++j) cp = cp << 6 | (static_cast<unsigned char>(t[i + j]) & 0x3Fu);
    i += k;
    if (cp == ' ' || cp == '\t') continue;
    got = cp;
    if (++n > 1) return 0;
  }
  return got;
}

bool is_dash(uint32_t c) { return c == '-' || (c >= 0x2010 && c <= 0x2015) || c == 0x2212; }

// A list's markers (the order model's features' bullets, carbon/order.cpp), dashes aside.
bool is_bullet(uint32_t c) {
  static constexpr std::u32string_view kBullets = U"•◦▪▫‣●○■□*·►▸➢✓";
  return c != 0 && kBullets.find(static_cast<char32_t>(c)) != std::u32string_view::npos;
}

}  // namespace

namespace detail {

// The crop rule a recognizer was trained with: its ONNX file's carbon.crop.* metadata
// (written at export) over `rule`. A file without them reads lines by `rule`.
CropRule model_crop(const std::filesystem::path& set, const std::string& rec, CropRule rule) {
  for (const char* kind : {"", ".fp16", ".int8", ".int8-sym"}) {
    const std::filesystem::path file = set / (rec + kind + ".onnx");
    if (!std::filesystem::is_regular_file(file)) continue;
    const std::map<std::string, std::string> meta = onnx::metadata(file);
    auto number = [&](const char* key, double lo, double hi, double& v) {
      const auto it = meta.find(key);
      if (it == meta.end()) return;
      const char* const end = it->second.data() + it->second.size();
      double x = 0;
      const auto [at, ec] = std::from_chars(it->second.data(), end, x);
      if (ec != std::errc() || at != end || !(x >= lo && x <= hi)) {
        throw Error(file.string() + ": " + key + " is \"" + it->second + "\"");
      }
      v = x;
    };
    double height = rule.height;
    number("carbon.crop.height", 8, 512, height);
    number("carbon.crop.pad_v", 0, 2, rule.pad_v);
    number("carbon.crop.pad_h", 0, 2, rule.pad_h);
    if (height != std::floor(height)) throw Error(file.string() + ": carbon.crop.height is not whole");
    rule.height = static_cast<int>(height);
    return rule;
  }
  return rule;
}

// A number of a model file's metadata, in [lo, hi], into v; v untouched where the file has none.
void metadata_number(const std::filesystem::path& file, const std::map<std::string, std::string>& meta,
                     const char* key, double lo, double hi, double& v) {
  const auto it = meta.find(key);
  if (it == meta.end()) return;
  const char* const end = it->second.data() + it->second.size();
  double x = 0;
  const auto [at, ec] = std::from_chars(it->second.data(), end, x);
  if (ec != std::errc() || at != end || !(x >= lo && x <= hi)) {
    throw Error(file.string() + ": " + key + " is \"" + it->second + "\"");
  }
  v = x;
}

// How sure an orientation model's file must be to turn a page: its carbon.orient.turn_probability (calibrated on
// held-out pages at export), else 0.95. The file the engine runs, so an FP16 or int8 file carries its own.
float model_turn_probability_of(const std::filesystem::path& file) {
  double x = 0.95;
  metadata_number(file, onnx::metadata(file), "carbon.orient.turn_probability", 0.5, 1.0, x);
  return static_cast<float>(x);
}

// The set's: its first orientation file's.
float model_turn_probability(const std::filesystem::path& set) {
  for (const char* kind : {"", ".fp16", ".int8", ".int8-sym"}) {
    const std::filesystem::path file = set / (std::string("orient") + kind + ".onnx");
    if (std::filesystem::is_regular_file(file)) return model_turn_probability_of(file);
  }
  return 0.95f;
}

// The detector's decoding thresholds from the file it runs (carbon.det.core_threshold, picture_threshold,
// min_core_pixels, edge_quantile, merge_iou, which an export stamps where it calibrated them on held-out pages),
// over `rule`; a file without them decodes by `rule`.
DetRule model_det_rule(const std::filesystem::path& file, DetRule rule) {
  const std::map<std::string, std::string> meta = onnx::metadata(file);
  double core = rule.core_threshold, picture = rule.picture_threshold, pixels = rule.min_core_pixels;
  metadata_number(file, meta, "carbon.det.core_threshold", 0.01, 0.99, core);
  metadata_number(file, meta, "carbon.det.picture_threshold", 0.01, 0.99, picture);
  metadata_number(file, meta, "carbon.det.min_core_pixels", 1, 64, pixels);
  metadata_number(file, meta, "carbon.det.edge_quantile", 0, 0.5, rule.edge_quantile);
  metadata_number(file, meta, "carbon.det.merge_iou", 0.05, 0.95, rule.merge_iou);
  if (pixels != std::floor(pixels)) throw Error(file.string() + ": carbon.det.min_core_pixels is not whole");
  rule.core_threshold = static_cast<float>(core);
  rule.picture_threshold = static_cast<float>(picture);
  rule.min_core_pixels = static_cast<int>(pixels);
  return rule;
}

bool wide_detector_allowed(Precision precision, const std::filesystem::path& set, const std::filesystem::path& det_file) {
  return (precision == Precision::kAuto || precision == Precision::kFp32) && det_file == set / "det.onnx";
}

}  // namespace detail

std::vector<std::string> load_vocab(const std::filesystem::path& file) {
  std::ifstream f(file, std::ios::binary);
  if (!f) throw Error("cannot open " + file.string());
  const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t i = s.find("\"chars\"");
  if (i == std::string::npos) throw Error(file.string() + ": no \"chars\"");
  i = s.find('[', i);
  if (i == std::string::npos) throw Error(file.string() + ": \"chars\" is not a list");
  std::vector<std::string> chars;
  for (++i; i < s.size();) {
    const char c = s[i];
    if (c == ']') return chars;
    if (c == '"') {
      chars.push_back(json_string(s, i));
    } else if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
      ++i;
    } else {
      throw Error(file.string() + ": \"chars\" holds something other than strings");
    }
  }
  throw Error(file.string() + ": \"chars\" is not closed");
}

std::vector<size_t> reading_order(std::span<const LineBox> boxes) {
  std::vector<size_t> idx(boxes.size()), out;
  std::iota(idx.begin(), idx.end(), size_t{0});
  out.reserve(boxes.size());
  xy_cut(std::move(idx), boxes, out);
  return out;
}

std::vector<TextScript> scripts_of_words(std::span<const OcrWord> words) {
  std::vector<TextScript> out;
  uint32_t at = 0;  // where the word starts in the line's text
  for (const OcrWord& w : words) {
    for (const TextScript& s : w.scripts) out.push_back({at + s.begin, at + s.end, s.sub});
    at += static_cast<uint32_t>(w.text.size()) + 1;  // and the space after it
  }
  return out;
}

std::vector<OcrLine> split_lines(std::vector<OcrLine> lines, const SplitRule& rule) {
  std::vector<OcrLine> out;
  out.reserve(lines.size());
  auto chars = [](const std::string& s) {
    int64_t n = 0;
    for (unsigned char c : s) n += (c & 0xC0) != 0x80;
    return n;
  };
  for (OcrLine& l : lines) {
    const double h = std::max(1.0, l.box.y1 - l.box.y0);
    if (l.words.size() < 2) {
      out.push_back(std::move(l));
      continue;
    }
    std::vector<double> gaps, small;
    for (size_t i = 1; i < l.words.size(); ++i) {
      gaps.push_back((l.words[i].box.x0 - l.words[i - 1].box.x1) / h);
      if (gaps.back() < rule.min_gap) small.push_back(gaps.back());
    }
    double space = rule.space;
    if (!small.empty()) {
      std::nth_element(small.begin(), small.begin() + static_cast<int64_t>(small.size() / 2), small.end());
      space = small[small.size() / 2];
    } else if (rule.justified) {  // every gap wide: the line's own smallest is its space
      space = *std::min_element(gaps.begin(), gaps.end());
    }
    const double cut = rule.justified && small.empty() && gaps.size() == 1 ? rule.always
                                                                          : std::max(rule.min_gap, rule.ratio * space);
    size_t from = 0;
    auto piece = [&](size_t a, size_t b) {  // words [a, b)
      if (a == 0 && b == l.words.size()) {
        out.push_back(std::move(l));
        return;
      }
      OcrLine p;
      p.box = {l.words[a].box.x0, l.box.y0, l.words[a].box.x1, l.box.y1};  // the words' extent, whatever their order
      for (size_t i = a + 1; i < b; ++i) {
        p.box.x0 = std::min(p.box.x0, l.words[i].box.x0);
        p.box.x1 = std::max(p.box.x1, l.words[i].box.x1);
      }
      p.det_score = l.det_score;
      p.least = l.least;  // the whole line's: its words keep no least of their own
      double conf = 0;
      int64_t n = 0;
      for (size_t i = a; i < b; ++i) {
        if (i > a) p.text += ' ';
        p.text += l.words[i].text;
        const int64_t c = chars(l.words[i].text);
        conf += static_cast<double>(l.words[i].confidence) * static_cast<double>(c);
        n += c;
        p.words.push_back(l.words[i]);
      }
      p.confidence = n ? static_cast<float>(conf / static_cast<double>(n)) : 0.0f;
      if (!l.scripts.empty()) p.scripts = scripts_of_words(p.words);
      out.push_back(std::move(p));
    };
    // a list's bullet first: its item's indent is no gutter
    const bool held = rule.marker > 0 && is_bullet(lone_char(l.words[0].text)) && gaps[0] < rule.marker;
    for (size_t i = 1; i < l.words.size(); ++i) {
      if (i == 1 && held) continue;
      if (gaps[i - 1] >= rule.always || gaps[i - 1] >= cut) {
        piece(from, i);
        from = i;
      }
    }
    piece(from, l.words.size());
  }
  return out;
}

int find_tables(OcrPage& page, const TableRule& rule) {
  const size_t n = page.lines.size();
  if (!page.blocks.empty() || n < static_cast<size_t>(rule.min_rows * rule.min_cols)) return 0;
  auto height = [&](size_t i) { return std::max(1.0, page.lines[i].box.y1 - page.lines[i].box.y0); };
  std::vector<double> hs;
  for (size_t i = 0; i < n; ++i) hs.push_back(height(i));
  std::nth_element(hs.begin(), hs.begin() + static_cast<int64_t>(n / 2), hs.end());
  const double h = hs[n / 2];
  // rows: the lines by their centres down the page, each joining the row of the one above where they overlap
  std::vector<size_t> by_y(n);
  std::iota(by_y.begin(), by_y.end(), size_t{0});
  auto cy = [&](size_t i) { return (page.lines[i].box.y0 + page.lines[i].box.y1) / 2; };
  std::sort(by_y.begin(), by_y.end(), [&](size_t a, size_t b) { return cy(a) < cy(b); });
  std::vector<std::vector<size_t>> rows;
  for (size_t i : by_y) {
    if (!rows.empty()) {
      const LineBox& f = page.lines[rows.back().front()].box;
      const LineBox& l = page.lines[i].box;
      const double ov = std::min(f.y1, l.y1) - std::max(f.y0, l.y0);
      if (ov >= rule.row_overlap * std::min(height(i), height(rows.back().front()))) {
        rows.back().push_back(i);
        continue;
      }
    }
    rows.push_back({i});
  }
  for (auto& r : rows) {
    std::sort(r.begin(), r.end(), [&](size_t a, size_t b) { return page.lines[a].box.x0 < page.lines[b].box.x0; });
  }
  auto cells_apart = [&](const std::vector<size_t>& r) {  // two cells or more, none over another
    if (r.size() < 2) return false;
    for (size_t k = 1; k < r.size(); ++k) {
      if (page.lines[r[k]].box.x0 < page.lines[r[k - 1]].box.x1) return false;
    }
    return true;
  };
  auto chars = [](const std::string& s) {
    int n = 0;
    for (unsigned char c : s) n += (c & 0xC0) != 0x80;
    return n;
  };
  struct Table {
    std::vector<std::vector<size_t>> rows;
    std::vector<std::pair<double, double>> cols;
  };
  std::vector<Table> tables;
  auto try_run = [&](size_t a, size_t b) {  // rows [a, b)
    if (b - a < static_cast<size_t>(rule.min_rows)) return;
    std::vector<std::pair<double, double>> spans, cols;
    std::vector<int> lens;
    for (size_t r = a; r < b; ++r) {
      for (size_t i : rows[r]) {
        spans.push_back({page.lines[i].box.x0, page.lines[i].box.x1});
        lens.push_back(chars(page.lines[i].text));
      }
    }
    std::nth_element(lens.begin(), lens.begin() + static_cast<int64_t>(lens.size() / 2), lens.end());
    if (lens[lens.size() / 2] > rule.max_cell_chars) return;  // columns of text
    std::sort(spans.begin(), spans.end());
    for (const auto& s : spans) {
      if (!cols.empty() && s.first < cols.back().second) {
        cols.back().second = std::max(cols.back().second, s.second);
      } else {
        cols.push_back(s);
      }
    }
    if (cols.size() < static_cast<size_t>(rule.min_cols)) return;
    auto col_of = [&](size_t i) {
      for (size_t c = 0; c < cols.size(); ++c) {
        if (page.lines[i].box.x0 >= cols[c].first && page.lines[i].box.x0 < cols[c].second) return c;
      }
      return cols.size();
    };
    for (size_t r = a; r < b; ++r) {  // each row's cells in columns of their own
      for (size_t k = 1; k < rows[r].size(); ++k) {
        if (col_of(rows[r][k]) == col_of(rows[r][k - 1])) return;
      }
    }
    tables.push_back({std::vector<std::vector<size_t>>(rows.begin() + static_cast<int64_t>(a),
                                                       rows.begin() + static_cast<int64_t>(b)),
                      cols});
  };
  size_t run = 0;
  for (size_t r = 0; r <= rows.size(); ++r) {
    const bool ok = r < rows.size() && cells_apart(rows[r]);
    const bool joins = ok && r > run && [&] {
      double top = 1e300, bottom = -1e300;
      for (size_t i : rows[r]) top = std::min(top, page.lines[i].box.y0);
      for (size_t i : rows[r - 1]) bottom = std::max(bottom, page.lines[i].box.y1);
      return top - bottom <= rule.max_row_gap * h;
    }();
    if (!joins) {
      try_run(run, r);
      run = ok ? r : r + 1;
    }
  }
  if (tables.empty()) return 0;

  // the page's new order: a table where its first line was, row by row; the rest as it was
  std::vector<int> table_of(n, -1);
  for (size_t t = 0; t < tables.size(); ++t) {
    for (const auto& r : tables[t].rows) {
      for (size_t i : r) table_of[i] = static_cast<int>(t);
    }
  }
  std::vector<OcrLine> lines;
  std::vector<OcrBlock> blocks;
  std::vector<bool> placed(tables.size(), false);
  for (size_t i = 0; i < n; ++i) {
    const int t = table_of[i];
    if (t >= 0) {
      if (placed[static_cast<size_t>(t)]) continue;
      placed[static_cast<size_t>(t)] = true;
      OcrBlock b;
      b.label = "Table";
      const Table& tb = tables[static_cast<size_t>(t)];
      for (size_t r = 0; r < tb.rows.size(); ++r) {
        for (size_t k : tb.rows[r]) {
          size_t c = 0;
          while (c + 1 < tb.cols.size() && page.lines[k].box.x0 >= tb.cols[c].second) ++c;
          b.lines.push_back(static_cast<int>(lines.size()));
          b.cells.push_back({static_cast<int>(r), static_cast<int>(c), {static_cast<int>(lines.size())}});
          lines.push_back(page.lines[k]);
        }
      }
      blocks.push_back(std::move(b));
      continue;
    }
    const OcrLine& l = page.lines[i];
    const bool paragraph = blocks.empty() || blocks.back().label != "Text" || [&] {
      const OcrLine& prev = lines.back();
      return l.box.y0 - prev.box.y1 > h || l.box.y1 < prev.box.y0;
    }();
    if (paragraph) blocks.push_back({"Text", 0.0f, {}, {}});
    blocks.back().lines.push_back(static_cast<int>(lines.size()));
    lines.push_back(l);
  }
  page.lines = std::move(lines);
  page.blocks = std::move(blocks);
  return static_cast<int>(tables.size());
}

int width_bucket(int crop_width, double ratio) {
  for (int b = 32;;) {
    if (crop_width <= b) return b;
    if (b >= 2048) return round_up(crop_width, 8);
    b = std::min(2048, std::max(b + 8, round_up(static_cast<int>(std::ceil(b * ratio)), 8)));
  }
}

int width_bucket(int crop_width) {
  for (int b = 32;;) {
    if (crop_width <= b) return b;
    if (b >= 2048) return round_up(crop_width, 8);
    b = std::min(2048, round_up(static_cast<int>(std::ceil(b * 1.3)), 8));
  }
}

std::string OcrPage::text() const {
  std::string s;
  for (const OcrLine& l : lines) {
    s += l.text;
    s += '\n';
  }
  return s;
}

std::array<std::array<double, 2>, 4> corners_as_given(const LineBox& b, const OcrPage& read) {
  const bool across = read.rotation == 90 || read.rotation == 270;
  const double w = across ? read.height : read.width, h = across ? read.width : read.height;  // upright
  std::array<std::array<double, 2>, 4> p = {{{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}}};
  if (read.skew != 0) {  // levelled by rotate_page: where each corner was before, inside the page
    constexpr double kPi = 3.14159265358979323846;
    const double a = read.skew * kPi / 180.0, s = std::sin(a), c = std::cos(a);
    for (auto& q : p) {
      const double dx = q[0] - w / 2, dy = q[1] - h / 2;
      q = {std::clamp(dx * c - dy * s + w / 2, 0.0, w), std::clamp(dx * s + dy * c + h / 2, 0.0, h)};
    }
  }
  for (auto& q : p) {  // turned back clockwise: the upright page's (x, y) on the page as given
    const double x = q[0], y = q[1];
    switch (read.rotation) {
      case 90: q = {h - y, x}; break;
      case 180: q = {w - x, h - y}; break;
      case 270: q = {y, w - x}; break;
      default: break;
    }
  }
  return p;
}

LineBox box_as_given(const LineBox& b, const OcrPage& read) {
  if (read.rotation == 0 && read.skew == 0) return b;
  const auto p = corners_as_given(b, read);
  LineBox u{p[0][0], p[0][1], p[0][0], p[0][1]};
  for (const auto& q : p) u = {std::min(u.x0, q[0]), std::min(u.y0, q[1]), std::max(u.x1, q[0]), std::max(u.y1, q[1])};
  return u;
}

std::string skew_text(double degrees) {
  std::string s;
  put_fixed(s, degrees, 2);
  return s;
}

std::string OcrPage::json() const {
  std::string s = "{\"width\": " + std::to_string(width) + ", \"height\": " + std::to_string(height) +
                  ", \"rotation\": " + std::to_string(rotation) + ", \"skew\": " + skew_text(skew) +
                  ", \"source\": ";
  json_escape(s, source);
  s += ", \"order\": ";
  json_escape(s, order);
  s += second_pass ? ", \"second_pass\": true" : ", \"second_pass\": false";
  if (!text_layer.empty()) {
    s += ", \"text_layer\": ";
    json_escape(s, text_layer);
  }
  if (!turn_reads.empty()) {
    s += ", \"turn_reads\": [";
    for (size_t i = 0; i < turn_reads.size(); ++i) {
      s += i ? ", {\"rotation\": " : "{\"rotation\": ";
      s += std::to_string(turn_reads[i].rotation) + ", \"sure\": ";
      put_fixed(s, turn_reads[i].sure, 4);
      s += "}";
    }
    s += "]";
  }
  s += ", \"lines\": [";
  for (size_t i = 0; i < lines.size(); ++i) {
    const OcrLine& l = lines[i];
    s += i ? ", {\"box\": " : "{\"box\": ";
    put_box(s, l.box);
    s += ", \"text\": ";
    json_escape(s, l.text);
    s += ", \"confidence\": ";
    put_fixed(s, l.confidence, 4);
    s += ", \"det_score\": ";
    put_fixed(s, l.det_score, 4);
    s += ", \"words\": [";
    for (size_t w = 0; w < l.words.size(); ++w) {
      s += w ? ", {\"box\": " : "{\"box\": ";
      put_box(s, l.words[w].box);
      s += ", \"text\": ";
      json_escape(s, l.words[w].text);
      s += ", \"confidence\": ";
      put_fixed(s, l.words[w].confidence, 4);
      s += '}';
    }
    s += "]}";
  }
  s += "], \"pictures\": [";
  for (size_t i = 0; i < pictures.size(); ++i) {
    if (i) s += ", ";
    put_box(s, pictures[i]);
  }
  s += "]";
  if (!dropped.empty()) {  // the lines the gate took for something other than text, and why
    s += ", \"dropped\": [";
    for (size_t i = 0; i < dropped.size(); ++i) {
      s += i ? ", {\"box\": " : "{\"box\": ";
      put_box(s, dropped[i].line.box);
      s += ", \"text\": ";
      json_escape(s, dropped[i].line.text);
      s += ", \"confidence\": ";
      put_fixed(s, dropped[i].line.confidence, 4);
      s += ", \"why\": ";
      json_escape(s, dropped[i].why);
      s += "}";
    }
    s += "]";
  }
  auto ints = [](const std::vector<int>& v) {
    std::string r = "[";
    for (size_t i = 0; i < v.size(); ++i) r += (i ? ", " : "") + std::to_string(v[i]);
    return r + "]";
  };
  if (!blocks.empty()) {
    s += ", \"blocks\": [";
    for (size_t b = 0; b < blocks.size(); ++b) {
      s += b ? ", {\"label\": " : "{\"label\": ";
      json_escape(s, blocks[b].label);
      s += ", \"confidence\": ";
      put_fixed(s, blocks[b].confidence, 4);
      s += ", \"lines\": " + ints(blocks[b].lines);
      if (!blocks[b].cells.empty()) {
        s += ", \"cells\": [";
        for (size_t c = 0; c < blocks[b].cells.size(); ++c) {
          const OcrCell& cell = blocks[b].cells[c];
          s += (c ? ", {\"row\": " : "{\"row\": ") + std::to_string(cell.row) + ", \"col\": " +
               std::to_string(cell.col) + ", \"lines\": " + ints(cell.lines);
          if (cell.row_span != 1) s += ", \"row_span\": " + std::to_string(cell.row_span);
          if (cell.col_span != 1) s += ", \"col_span\": " + std::to_string(cell.col_span);
          s += "}";
        }
        s += "]";
      }
      s += "}";
    }
    s += "]";
  }
  const std::pair<const char*, double> times[] = {{", \"ms\": {\"orient\": ", ms.orient},
                                                  {", \"detect\": ", ms.detect},
                                                  {", \"decode\": ", ms.decode},
                                                  {", \"second_pass\": ", ms.second_pass},
                                                  {", \"recognize\": ", ms.recognize},
                                                  {", \"total\": ", ms.total}};
  for (const auto& [key, v] : times) {
    s += key;
    put_fixed(s, v, 2);
  }
  s += "}}";
  return s;
}

// ---------------------------------------------------------------- the engine

std::string_view precision_name(Precision precision) {
  switch (precision) {
    case Precision::kAuto: return "auto";
    case Precision::kFp32: return "fp32";
    case Precision::kFp16: return "fp16";
    case Precision::kInt8: return "int8";
  }
  return "?";
}

std::optional<Precision> parse_precision(std::string_view name) {
  for (Precision p : {Precision::kAuto, Precision::kFp32, Precision::kFp16, Precision::kInt8}) {
    if (name == precision_name(p)) return p;
  }
  return std::nullopt;
}

std::string_view lm_mode_name(LmMode mode) {
  switch (mode) {
    case LmMode::kAuto: return "auto";
    case LmMode::kNone: return "none";
    case LmMode::kNgram: return "ngram";
    case LmMode::kTransformer: return "transformer";
    case LmMode::kBoth: return "both";
  }
  return "?";
}

std::optional<LmMode> parse_lm_mode(std::string_view name) {
  for (LmMode m : {LmMode::kAuto, LmMode::kNone, LmMode::kNgram, LmMode::kTransformer, LmMode::kBoth}) {
    if (name == lm_mode_name(m)) return m;
  }
  if (name == "off" || name == "greedy") return LmMode::kNone;
  if (name == "tlm") return LmMode::kTransformer;
  return std::nullopt;
}

namespace {

// A code point a letter of the scripts the recognizers read: ASCII's, Latin-1's and Latin Extended's (but x and the
// division sign), Greek's, Cyrillic's, Latin Extended Additional's and the Latin ligatures.
bool letter_code(uint32_t c) {
  if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') return true;
  if (c >= 0xC0 && c <= 0x24F) return c != 0xD7 && c != 0xF7;
  return (c >= 0x370 && c <= 0x3FF && c != 0x37E && c != 0x387) || (c >= 0x400 && c <= 0x52F) ||
         (c >= 0x1E00 && c <= 0x1EFF) || (c >= 0xFB00 && c <= 0xFB06);
}

}  // namespace

LineKind line_kind(std::string_view s) {
  int64_t letters = 0, digits = 0, all = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    const int n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
    uint32_t c = n == 1 ? b : b & (0x7F >> n);
    for (int j = 1; j < n && i + static_cast<size_t>(j) < s.size(); ++j) {
      c = (c << 6) | (static_cast<unsigned char>(s[i + static_cast<size_t>(j)]) & 0x3F);
    }
    i += static_cast<size_t>(n);
    if (c == ' ' || c == '\t' || c == 0xA0) continue;
    ++all;
    letters += letter_code(c);
    digits += c >= '0' && c <= '9';
  }
  if (digits > 0 && 2 * letters <= all) return LineKind::kCode;
  if (all > 0 && 10 * letters >= 6 * all && 10 * digits <= all) return LineKind::kProse;
  return LineKind::kMixed;
}

std::string_view line_kind_name(LineKind kind) {
  switch (kind) {
    case LineKind::kProse: return "prose";
    case LineKind::kMixed: return "mixed";
    case LineKind::kCode: return "code";
  }
  return "?";
}

std::optional<LineKind> parse_line_kind(std::string_view name) {
  for (LineKind k : {LineKind::kProse, LineKind::kMixed, LineKind::kCode}) {
    if (name == line_kind_name(k)) return k;
  }
  return std::nullopt;
}

SetModel choose_set_model(const std::filesystem::path& set, const std::string& name, std::optional<Backend> backend,
                          Precision precision) {
  const std::filesystem::path int8 = set / (name + ".int8.onnx"), fp32 = set / (name + ".onnx");
  const auto built = compiled_backends();
  const bool ort = std::find(built.begin(), built.end(), Backend::kOnnxRuntime) != built.end();
  // A precision asked for: its file, which the set must have.
  auto file = [&](const char* kind) {
    const std::filesystem::path f = set / (name + kind + ".onnx");
    if (!std::filesystem::is_regular_file(f)) {
      throw Error(f.string() + ": the set has no " + std::string(precision_name(precision)) + " file for " + name);
    }
    return f;
  };
  switch (precision) {
    case Precision::kFp32: return {backend.value_or(ort ? Backend::kOnnxRuntime : Backend::kNative), file("")};
    case Precision::kFp16:
      if (backend && backend != Backend::kNative) {
        throw Error(name + ": FP16 on the CPU runs on the native backend, not " +
                    std::string(backend_name(*backend)));
      }
      return {Backend::kNative, file(".fp16")};
    case Precision::kInt8: return {backend.value_or(Backend::kNative), file(".int8")};
    case Precision::kAuto: break;
  }
  const bool has_int8 = std::filesystem::is_regular_file(int8);
  if (backend == Backend::kNative || (!backend && has_int8)) return {Backend::kNative, has_int8 ? int8 : fp32};
  if (backend) return {*backend, fp32};
  return {ort ? Backend::kOnnxRuntime : Backend::kNative, fp32};
}

std::unique_ptr<Session> open_set_model(const std::filesystem::path& set, const std::string& name,
                                        std::optional<Backend> backend, const SessionOptions& options,
                                        Precision precision) {
  const SetModel m = choose_set_model(set, name, backend, precision);
  return open_session(m.backend, m.file, options);
}

struct Engine::Impl {
  struct Worker {
    std::shared_ptr<Session> orient, det, rec, order;  // a worker's own, or shared (share_sessions)
  };
  struct Wide {  // a multi-threaded detector, for a page that finds fast cores idle
    int threads = 0;
    std::unique_ptr<Session> session;
    std::mutex m;
  };
  // The detector's head, where its file has fullerene's (det_head.h): the workers' detectors and the wide ones
  // then run their file cut before it, and the engine runs the head (cpu::det_head).
  std::optional<detail::FusedHead> head, wide_head;
  std::optional<detail::RecHead> rec_head;
  struct Job {
    GrayView page{};
    std::shared_ptr<const void> keep;  // what holds the page's pixels, for a page of the stream
    GrayImage own;                     // or its own pixels
    std::filesystem::path file;        // or its file, decoded by the worker that takes the page
    std::span<const uint8_t> bytes;    // or its encoded image (held by keep), decoded so too
    bool unreadable = false;           // its file or bytes did not give an image
    PageTask task;                     // read as given, or from lines found already
    bool order_only = false;           // out given (a text layer's page): only its reading order
    detail::Upright up;  // the page turned upright and levelled, and its copy at the detector's scale
    OcrPage out;
    std::atomic<int> left{0};
    Clock::time_point start, lines_start;
    bool streamed = false;
    bool complete = false;  // under Stream::m
    std::mutex error_m;
    std::exception_ptr error;  // the first a task of the page met
    std::mutex unsure_m;
    std::vector<detail::UnsureLine> unsure;  // gated lines that wait for the rescorer (detail::rescore_page)

    void fail(std::exception_ptr e) {
      std::lock_guard lk(error_m);
      if (!error) error = std::move(e);
    }
  };
  // The stream's pages (Engine::submit, next): given and not yet taken, by number.
  struct Stream {
    std::mutex m;
    std::condition_variable cv;
    std::map<size_t, std::unique_ptr<Job>> jobs;
    size_t submitted = 0, completed = 0, taken = 0;
    bool unordered = false;  // a page taken by next_finished: next would skip pages
  };

  EngineOptions o;
  EngineOptions as_given;  // o, for a page read as it stands (PageTask::as_given): no turn, no deskew
  std::vector<std::string> vocab;
  WorkerPool pool;
  std::vector<Worker> w;
  std::vector<std::unique_ptr<Wide>> wides;
  Stream stream;

  // The engine's pool: a page starts on a fast core, and slow cores take the lines of pages already started
  // (an E-core detects a page 1.5 times slower than a P-core, sharing its cluster's L2: 10 workers read fewer pages
  // a second than the 6 P-cores alone when E-cores took whole pages).
  static PoolOptions engine_pool(PoolOptions p) {
    p.slow_takes_new = false;
    return p;
  }

  Impl(const std::filesystem::path& set, EngineOptions options)
      : o(std::move(options)), pool(engine_pool(o.pool)) {
    vocab = load_vocab(set / (o.rec + ".vocab.json"));
    detail::attach_language_model(o, set, vocab, o.tlm_gpu.value_or(-1));
    o.crop = detail::model_crop(set, o.rec, o.crop);
    if (!o.turn_probability) {  // the orient file this engine runs
      o.turn_probability = detail::model_turn_probability_of(choose_set_model(set, "orient", o.backend, o.precision).file);
    }
    w.resize(pool.size());
    SessionOptions single;
    single.threads = 1;
    const detail::OrderModel order_model = detail::choose_order(set, o);
    choose_set_model(set, "orient", o.backend, o.precision);  // its file first: a missing one is named first, as before
    const SetModel det = choose_set_model(set, "det", o.backend, o.precision);
    o.det = detail::model_det_rule(det.file, o.det);  // its thresholds, where its file carries them
    head = detail::fused_det_head(det.file);
    if (head && o.det_stem && det.backend == Backend::kOnnxRuntime) detail::with_det_stem(*head);
    SessionOptions det_options = single;
    if (head) det_options.model_bytes = head->cut;
    // With share_sessions an ONNX Runtime model is opened by worker 0 alone and its session given to every worker
    // (each run is still the caller's, on its own thread); a native one stays each worker's own. Each file is
    // chosen just before it is opened, so a missing or unopenable one is named in that order.
    auto own = [&](int k, Backend b) { return k == 0 || !o.share_sessions || b != Backend::kOnnxRuntime; };
    if (o.fused_rec_head && cpu::isa_available(cpu::Isa::kAvx2)) {  // where the head has its kernel
      const SetModel rec_m = choose_set_model(set, o.rec, o.backend, o.precision);
      if (rec_m.backend == Backend::kOnnxRuntime) rec_head = detail::fused_rec_head(rec_m.file);
      if (rec_head && rec_head->head.classes != static_cast<int>(vocab.size())) {
        throw Error(o.rec + "'s head gives " + std::to_string(rec_head->head.classes) + " classes, its vocabulary " +
                    std::to_string(vocab.size()));
      }
    }
    pool.on_each_worker([&](int k) {
      const SetModel orient_m = choose_set_model(set, "orient", o.backend, o.precision);
      if (own(k, orient_m.backend)) w[k].orient = open_session(orient_m.backend, orient_m.file, single);
      if (own(k, det.backend)) w[k].det = open_session(det.backend, det.file, det_options);
      const SetModel rec_m = choose_set_model(set, o.rec, o.backend, o.precision);
      SessionOptions rec_options = single;
      if (rec_head) rec_options.model_bytes = rec_head->cut;
      if (own(k, rec_m.backend)) w[k].rec = open_session(rec_m.backend, rec_m.file, rec_options);
      if (!order_model.file.empty() && own(k, order_model.backend)) {
        w[k].order = open_session(order_model.backend, order_model.file, single);
      }
    });
    for (size_t k = 1; k < w.size(); ++k) {
      if (!w[k].orient) w[k].orient = w[0].orient;
      if (!w[k].det) w[k].det = w[0].det;
      if (!w[k].rec) w[k].rec = w[0].rec;
      if (!w[k].order) w[k].order = w[0].order;
    }
    const Shape& lines_in = w[0].rec->inputs().at(0).shape;  // [N, 1, height, W]
    if (lines_in.size() == 4 && lines_in[2] > 0 && lines_in[2] != o.crop.height) {
      throw Error(o.rec + " reads lines " + std::to_string(lines_in[2]) + " px high, but its crop rule makes them " +
                  std::to_string(o.crop.height));
    }
    const Shape& logits = w[0].rec->outputs().at(0).shape;
    if (rec_head) {  // the cut file's features, [N, k, 1, T]
      if (logits.size() != 4 || (logits[1] > 0 && logits[1] != rec_head->head.k)) {
        throw Error(o.rec + " cut before its head gives " + shape_string(logits));
      }
    } else if (logits.size() != 3 || (logits[1] > 0 && logits[1] != static_cast<int64_t>(vocab.size()))) {
      throw Error(o.rec + " gives " + shape_string(logits) + " but its vocabulary has " +
                  std::to_string(vocab.size()) + " classes");
    }
    const auto built = compiled_backends();
    const bool ort = std::find(built.begin(), built.end(), Backend::kOnnxRuntime) != built.end();
    // (ONNX Runtime on det.onnx: FP32, so only where the workers' detector is det.onnx too)
    const bool fp32_det = detail::wide_detector_allowed(o.precision, set, det.file);
    // A wide detector's threads on the fast cores: on a hybrid CPU the OS may otherwise put them on an E-core,
    // which the whole run then waits for (processor group 0 alone, where ONNX Runtime's numbers are these).
    std::vector<int> fast_cpus;
    const CpuTopology& topo = cpu_topology();
    if (o.pool.pin && topo.groups == 1 && !topo.cores.empty() &&
        topo.cores.front().efficiency != topo.cores.back().efficiency) {
      for (const CpuCore& c : topo.cores) {
        if (c.efficiency == topo.cores.front().efficiency) fast_cpus.insert(fast_cpus.end(), c.cpus.begin(), c.cpus.end());
      }
    }
    if (ort && o.backend != Backend::kNative && fp32_det && pool.fast() >= 2) {
      wide_head = head;  // the workers' file is det.onnx (wide_detector_allowed)
      if (wide_head && o.det_stem && !wide_head->stem) detail::with_det_stem(*wide_head);
    }
    for (int t : {6, 4, 2}) {
      if (t > pool.fast() || !ort || o.backend == Backend::kNative || !fp32_det) continue;
      auto wd = std::make_unique<Wide>();
      wd->threads = t;
      SessionOptions so;
      so.threads = t;
      so.thread_cpus = fast_cpus;
      if (wide_head) so.model_bytes = wide_head->cut;
      wd->session = open_session(Backend::kOnnxRuntime, set / "det.onnx", so);
      wides.push_back(std::move(wd));
    }
    as_given = o;
    as_given.turn_probability = 2.0f;
    as_given.deskew = false;
  }

  ~Impl() {
    pool.wait();
    pool.on_each_worker([&](int k) { w[k] = Worker{}; });  // freed on the threads that made them
  }

  int free_fast(int k) const { return pool.idle() + (pool.is_fast(k) ? 1 : 0); }

  // A page's first task: its plan, and an error it meets kept with the page (a page with lines ends in
  // the last of its line tasks instead).
  void start(Job& j, int k) {
    try {
      if (j.order_only) {
        order_page(j.out, k);
        done(j);
        return;
      }
      if (!j.file.empty() || !j.bytes.empty()) {
        const auto t = Clock::now();
        try {
          j.own = j.file.empty() ? decode_image(j.bytes) : load_image(j.file);
        } catch (...) {
          j.unreadable = true;
          throw;
        }
        if (!j.bytes.empty()) {
          j.bytes = {};
          j.keep.reset();  // the bytes, decoded
        }
        j.page = j.own.view();
        j.out.ms.load = ms_since(t);
      }
      page(j, k);
    } catch (...) {
      j.fail(std::current_exception());
      done(j);
    }
  }
  void page(Job& j, int k);
  // The page's lines read: in tasks by width bucket, the last task its end.
  void read_page_lines(Job& j, int k);
  // The page's lines found on j.up (its detection, the second pass and the merge), into j.out.
  void detect(Job& j, int k);
  // A turn read before it is made (TurnCheck): the page's `count` widest lines on j.up read greedily as they stand
  // and (half_round) turned half round: each reading's sureness, the mean probability of its characters, spaces
  // aside (0 for none or unread).
  std::array<double, 2> read_both_ways(Job& j, int k, int count, bool half_round);
  void recognize(Job& j, std::span<const size_t> lines, int k);
  void read_lines(Job& j, std::span<const size_t> lines, int k);
  // The page's last task: its lines split and ordered, unless a task failed.
  void end(Job& j, int k) {
    if (!j.error) {
      try {
        finish(j, k);
      } catch (...) {
        j.fail(std::current_exception());
      }
    }
    done(j);
  }
  void done(Job& j) {
    if (!j.streamed) return;
    {
      std::lock_guard lk(stream.m);
      j.complete = true;
      ++stream.completed;
    }
    stream.cv.notify_all();
  }
  size_t give(std::unique_ptr<Job> job);
  void finish(Job& j, int k);

  // Runs fs side by side on the idle fast workers, the first here: each one nobody has taken by the time this
  // worker gets to it runs here too. Returns when every one has run; rethrows the first error.
  void together(std::vector<std::function<void()>> fs) {
    if (fs.size() <= 1 || pool.idle() == 0) {
      for (auto& f : fs) f();
      return;
    }
    struct Shared {
      explicit Shared(std::vector<std::function<void()>> f) : fs(std::move(f)), state(fs.size()), left(fs.size()) {}
      std::vector<std::function<void()>> fs;
      std::vector<std::atomic<int>> state;  // 0 waiting, 1 taken
      std::latch left;
      std::mutex m;
      std::exception_ptr error;
    };
    auto sh = std::make_shared<Shared>(std::move(fs));
    const auto run = [](Shared& s, size_t i) {
      if (s.state[i].exchange(1) != 0) return;
      try {
        s.fs[i]();
      } catch (...) {
        std::lock_guard lk(s.m);
        if (!s.error) s.error = std::current_exception();
      }
      s.left.count_down();
    };
    for (size_t i = 1; i < sh->fs.size(); ++i) pool.submit([sh, i, run](int) { run(*sh, i); });
    for (size_t i = 0; i < sh->fs.size(); ++i) run(*sh, i);
    sh->left.wait();
    if (sh->error) std::rethrow_exception(sh->error);
  }
  // The detector's maps from its head's input: [1, in, h/4, w/4] to [1, out, h/2, w/2], in row bands on the idle
  // fast workers (each row's maps the same however the rows are cut).
  Tensor head_maps(const Session::OutputView& y, const detail::FusedHead& h) {
    const Shape& s = y.shape;
    if (s.size() != 4 || s[0] != 1 || s[1] != h.in || y.dtype != DType::kFloat32) {
      throw Error("the detector cut before its head gives " + shape_string(s));
    }
    const int h4 = static_cast<int>(s[2]), w4 = static_cast<int>(s[3]);
    Tensor maps = Tensor::empty(DType::kFloat32, {1, h.out, 2 * h4, 2 * w4});
    const cpu::DetHeadWeights wt = h.weights();
    const float* x = y.as<float>();
    float* out = maps.data<float>().data();
    split_rows(2 * h4, [&](int r0, int r1) { cpu::det_head(x, h4, w4, wt, out, r0, r1); });
    return maps;
  }
  // A page's rows in a band for this worker and each idle fast one (RowSplit).
  void split_rows(int rows, const std::function<void(int, int)>& band) {
    const int parts = std::min(rows, 1 + pool.idle());
    if (parts <= 1) {
      band(0, rows);
      return;
    }
    std::vector<std::function<void()>> fs;
    for (int p = 0; p < parts; ++p) {
      const int r0 = static_cast<int>(static_cast<int64_t>(rows) * p / parts);
      const int r1 = static_cast<int>(static_cast<int64_t>(rows) * (p + 1) / parts);
      fs.push_back([&band, r0, r1] { band(r0, r1); });
    }
    together(std::move(fs));
  }
  void order_page(OcrPage& page, int k) { detail::order_page(page, w[k].order.get(), o); }
};

void Engine::Impl::page(Job& j, int k) {
  j.start = Clock::now();
  OcrPage& out = j.out;
  out.width = j.page.width;
  out.height = j.page.height;
  if (j.task.found) {  // its lines found already, on the page as given: straight to reading them
    const OcrPage& f = *j.task.found;
    if (f.width != out.width || f.height != out.height) {
      throw Error("Engine: the lines found are of a " + std::to_string(f.width) + " x " + std::to_string(f.height) +
                  " page, not this " + std::to_string(out.width) + " x " + std::to_string(out.height) + " one");
    }
    j.up.view = j.page;
    for (const OcrLine& l : f.lines) {
      OcrLine line;
      line.box = l.box;
      line.det_score = l.det_score;
      out.lines.push_back(std::move(line));
    }
    out.pictures = f.pictures;
    out.picture_mask = f.picture_mask;
    out.second_pass = f.second_pass;
    out.ms.orient = ms_since(j.start);
    read_page_lines(j, k);
    return;
  }
  const EngineOptions& po = j.task.as_given ? as_given : o;  // the page's: as its task reads it

  // The page at the detector's scale, once; orientation reads a thumbnail of it,
  // and turns the page only by a quarter turn, only when sure. Where it could not turn it (turn_probability over
  // 1: no probability reaches it), it is not run.
  GrayImage small = detail::det_scale(j.page, o.det_long_side, o.det_area);
  const int side = o.orient_side;
  const bool may_turn = *po.turn_probability <= 1.0f;
  // The turn read before it is made (TurnCheck), where one can be made at all; a quarter's three bins summed
  // where it is (sum_bins)
  const TurnCheck* check = po.turn_check && may_turn ? &*po.turn_check : nullptr;
  const bool by_quarters = po.turn_by_quarters || (check && check->sum_bins);
  std::vector<float> odds;  // orientation's logits, for the turn checks
  int unread = 0;           // its turn as it is made without the check: where no reading can judge a half turn
  const auto orient = [&] {
    if (!may_turn) return;
    Tensor thumb = Tensor::empty(DType::kFloat32, {1, 1, side, side});
    detail::thumbnail_input(small.view(), j.page.width, j.page.height, side, thumb.data<float>().data());
    const Tensor logits = std::move(w[k].orient->run(one(std::move(thumb)))[0]);
    const std::span<const float> z = logits.data<float>();
    odds.assign(z.begin(), z.end());
    out.rotation = detail::rotation_of(z, *po.turn_probability, by_quarters);
    unread = by_quarters == po.turn_by_quarters ? out.rotation
                                                : detail::rotation_of(z, *po.turn_probability, po.turn_by_quarters);
  };
  // With fast cores idle (a page alone), the skew's search on the page as given runs beside orientation: a page
  // orientation does not turn keeps it, a turned one searches again (the same bytes either way).
  std::optional<Skew> skew;
  if (po.deskew && may_turn && pool.idle() > 0) {
    together({orient, [&] { skew = find_skew(small.view(), po.max_skew); }});
  } else {
    orient();
  }
  // The turns read: a half turn, a quarter turn, or an unsure page whose sideways bins hold most of orientation's
  // probability (its likelier side).
  int sideways = 0;
  if (check && out.rotation == 0 && odds.size() >= 12) {
    const detail::SidewaysMass m = detail::sideways_mass(odds);
    if (m.right + m.left >= check->sideways) sideways = m.right >= m.left ? 90 : 270;
  }
  const bool checked = check && (out.rotation == 180 || (out.rotation != 0 && check->quarters) || sideways != 0);
  GrayImage small_given;  // the page at the detector's scale as given, for the page read another way up
  if (checked) small_given = small;
  const RowSplit split = [this](int rows, const std::function<void(int, int)>& band) { split_rows(rows, band); };
  // What is left of a turn, a few degrees: the page and its copy at the
  // detector's scale levelled, when the level angle clearly wins.
  detail::make_upright(j.page, out.rotation, std::move(small), po, j.up, skew, split);
  out.skew = j.up.skew;
  // its ruled lines, for the false-table check: on the upright page at the detector's scale, a rule's pixels as
  // its resampling greys them
  if (o.grid && o.grid->check) {
    out.rules = detail::find_rules(j.up.small.view(), j.up.view.width, j.up.view.height, detail::kRuleDarkScaled);
  }
  out.ms.orient = ms_since(j.start);
  detect(j, k);
  if (checked) {
    // the page read again, turned another way: made upright and its lines found again
    const auto turn_to = [&](int rotation) {
      out.rotation = rotation;
      out.lines.clear();
      out.pictures.clear();
      out.picture_mask = {};
      out.second_pass = false;
      out.ms.second_pass = 0;
      j.up = {};
      detail::make_upright(j.page, rotation, GrayImage(small_given), o, j.up, skew, split);
      out.skew = j.up.skew;
      detect(j, k);
    };
    double read_ms = 0;
    const auto read = [&](bool half_round) {
      const auto t0 = Clock::now();
      const std::array<double, 2> r = read_both_ways(j, k, check->lines, half_round);
      read_ms += ms_since(t0);
      out.turn_reads.push_back({out.rotation, r[0]});
      if (half_round) out.turn_reads.push_back({(out.rotation + 180) % 360, r[1]});
      return r;
    };
    if (sideways) {
      const double as_given = read(false)[0];
      turn_to(sideways);
      const std::array<double, 2> at = read(true);
      const int turn = detail::settle_sideways(sideways, as_given, at[0], at[1], *check);
      if (turn != sideways) turn_to(turn);
    } else {
      const std::array<double, 2> r = read(true);
      const int turn = detail::settle_turn(out.rotation, r[0], r[1], *check, unread);
      if (turn != out.rotation) turn_to(turn);
    }
    out.ms.orient += read_ms;
  }
  read_page_lines(j, k);
}

// Recognition: the lines by their width buckets, in a task for each free fast
// core, or in tasks of line_batch when every core is busy.
void Engine::Impl::read_page_lines(Job& j, int k) {
  OcrPage& out = j.out;
  j.lines_start = Clock::now();
  const size_t n = out.lines.size();
  if (n == 0) {
    end(j, k);
    return;
  }
  const detail::LineTasks plan = detail::line_tasks(out.lines, o.crop, pool.idle() > 0 ? free_fast(k) : 0,
                                                    o.line_batch, o.bucket_ratio);
  auto lines = std::make_shared<std::vector<size_t>>(std::move(plan.lines));
  const int tasks = static_cast<int>(plan.starts.size()) - 1;
  j.left.store(tasks);
  for (int t2 = 1; t2 < tasks; ++t2) {
    const size_t a = plan.starts[t2], b = plan.starts[t2 + 1];
    pool.submit([this, &j, lines, a, b](int v) { recognize(j, std::span<const size_t>(lines->data() + a, b - a), v); });
  }
  recognize(j, std::span<const size_t>(lines->data(), plan.starts[1]), k);
}

void Engine::Impl::detect(Job& j, int k) {
  OcrPage& out = j.out;
  // Detection: the page at its scale, padded to a multiple of 32, on threads
  // when fast cores are idle (the same bytes as on one).
  auto t = Clock::now();
  if (o.det_pitch > 0) {  // a page of large text at the scale that makes its pitch det_pitch
    const double pitch = detail::line_pitch(j.up.small.view());
    if (pitch > o.det_pitch) {
      const double f = std::max(0.5, o.det_pitch / pitch);
      const GrayView s0 = j.up.small.view();
      j.up.small = resize_gray(s0, std::max(1, static_cast<int>(std::lround(s0.width * f))),
                               std::max(1, static_cast<int>(std::lround(s0.height * f))));
    }
  }
  const GrayView sv = j.up.small.view();
  const int dw = sv.width, dh = sv.height;
  const int pw = round_up(dw, 32), ph = round_up(dh, 32);
  Tensor input = Tensor::empty(DType::kFloat32, {1, 1, ph, pw});
  ink_input(sv, dw, dh, pw, ph, input.data<float>().data());
  // A head with the stem fused takes the stride-4 tensor, made here from the ink map in row bands (on idle
  // fast cores where there are some)
  const auto fed = [&](const Tensor& x, const detail::FusedHead& h) {
    const detail::FusedStem& s = *h.stem;
    const Shape& xs = x.shape();  // [1, 1, ph, pw]
    const int xh = static_cast<int>(xs[2]), xw = static_cast<int>(xs[3]);
    Tensor s4 = Tensor::empty(DType::kFloat32, {1, s.c2, xh / 4, xw / 4});
    const cpu::DetStemWeights sw = s.weights();
    const float* px = x.data<float>().data();
    float* ps = s4.data<float>().data();
    split_rows(xh / 4, [&](int r0, int r1) { cpu::det_stem(px, xh, xw, sw, ps, r0, r1); });
    return s4;
  };
  const detail::DetectRun run = [&](const Tensor& x) {
    for (auto& wd : wides) {
      if (wd->threads > free_fast(k)) continue;
      std::unique_lock lk(wd->m, std::try_to_lock);
      if (!lk) continue;
      const Tensor s4 = wide_head && wide_head->stem ? fed(x, *wide_head) : Tensor{};
      const std::span<const Tensor> in(wide_head && wide_head->stem ? &s4 : &x, 1);
      if (!wide_head) return std::move(wd->session->run(in)[0]);
      Tensor maps;
      wd->session->run(in, [&](std::span<const Session::OutputView> y) { maps = head_maps(y[0], *wide_head); });
      return maps;
    }
    const Tensor s4 = head && head->stem ? fed(x, *head) : Tensor{};
    const std::span<const Tensor> in(head && head->stem ? &s4 : &x, 1);
    if (!head) return std::move(w[k].det->run(in)[0]);
    Tensor maps;
    w[k].det->run(in, [&](std::span<const Session::OutputView> y) { maps = head_maps(y[0], *head); });
    return maps;
  };
  const Tensor maps = run(input);
  out.ms.detect = ms_since(t);

  // The line decoder, its boxes back in the upright page's pixels; a page of tiny
  // text detected again at a larger scale (its strips by the same run) and the
  // two passes merged.
  t = Clock::now();
  const Shape& shape = maps.shape();
  const Detection d =
      decode_det(maps.data<float>().data(), static_cast<int>(shape[2]), static_cast<int>(shape[3]), 1.0, o.det);
  detail::place_detection(d, j.up.view, dw, dh, o, run, out);
  out.ms.decode = ms_since(t) - out.ms.second_pass;
}

std::array<double, 2> Engine::Impl::read_both_ways(Job& j, int k, int count, bool half_round) {
  // the page's widest boxes, in one batch at the widest of their buckets, each crop then again turned half round
  // within its own width (its padding as it was: its ground), read greedily
  const std::vector<OcrLine>& lines = j.out.lines;
  std::vector<size_t> by(lines.size());
  std::iota(by.begin(), by.end(), size_t{0});
  const size_t m = std::min(by.size(), static_cast<size_t>(std::max(0, count)));
  if (m == 0) return {0.0, 0.0};
  const auto wide = [&](size_t a) { return lines[a].box.x1 - lines[a].box.x0; };
  std::partial_sort(by.begin(), by.begin() + static_cast<std::ptrdiff_t>(m), by.end(),
                    [&](size_t a, size_t b) { return wide(a) != wide(b) ? wide(a) > wide(b) : a < b; });
  std::vector<LineBox> boxes;
  int bw = 0;
  for (size_t i = 0; i < m; ++i) {
    boxes.push_back(lines[by[i]].box);
    bw = std::max(bw, width_bucket(crop_region(boxes.back(), o.crop).width, o.bucket_ratio));
  }
  const int h = o.crop.height;
  const size_t ways = half_round ? 2 : 1;
  const int n = static_cast<int>(ways * m);
  const size_t per = static_cast<size_t>(h) * bw;
  std::vector<uint8_t> crops(ways * m * per);
  std::vector<int32_t> widths(ways * m);
  crop_lines(j.up.view, boxes, bw, crops.data(), std::span<int32_t>(widths.data(), m), o.crop);
  for (size_t i = 0; half_round && i < m; ++i) {
    const uint8_t* a = crops.data() + i * per;
    uint8_t* b = crops.data() + (m + i) * per;
    const int wi = widths[i];
    for (int y = 0; y < h; ++y) {
      const uint8_t* src = a + static_cast<size_t>(h - 1 - y) * bw;
      uint8_t* dst = b + static_cast<size_t>(y) * bw;
      for (int x = 0; x < wi; ++x) dst[x] = src[wi - 1 - x];
      std::copy(src + wi, src + bw, dst + wi);
    }
    widths[m + i] = wi;
  }
  Tensor x = Tensor::empty(DType::kFloat32, {n, 1, h, bw});
  float* px = x.data<float>().data();
  for (size_t i = 0; i < crops.size(); ++i) px[i] = 1.0f - crops[i] / 255.0f;
  std::vector<int32_t> lengths(static_cast<size_t>(n));
  std::vector<CtcLine> decoded;
  const std::vector<Tensor> in = one(std::move(x));
  w[k].rec->run(in, [&](std::span<const Session::OutputView> outs) {
    const Session::OutputView& v = outs[0];
    if (rec_head) {  // the head and the argmax a line at a time
      if (v.dtype != DType::kFloat32 || v.shape.size() != 4 || v.shape[0] != n || v.shape[1] != rec_head->head.k) {
        throw Error(o.rec + " gives features " + shape_string(v.shape) + " for " + std::to_string(n) + " lines");
      }
      const int kk = static_cast<int>(v.shape[1]), frames = static_cast<int>(v.shape[3]);
      std::vector<int32_t> ids(static_cast<size_t>(n) * frames, 0);
      std::vector<float> probs(static_cast<size_t>(n) * frames, 0.0f);
      const float* fv = v.as<float>();
      for (int i = 0; i < n; ++i) {
        lengths[i] = std::min<int32_t>(frames, widths[i] / o.crop.frame_px);
        cpu::ctc_head(fv + static_cast<size_t>(i) * kk * frames, kk, frames, lengths[i], rec_head->head,
                      ids.data() + static_cast<size_t>(i) * frames, probs.data() + static_cast<size_t>(i) * frames);
      }
      decoded = ctc_collapse(ids.data(), probs.data(), n, frames, lengths);
      return;
    }
    if (v.dtype != DType::kFloat32 || v.shape.size() != 3 || v.shape[0] != n) {
      throw Error(o.rec + " gives logits " + shape_string(v.shape) + " for " + std::to_string(n) + " lines");
    }
    for (int i = 0; i < n; ++i) {
      lengths[i] = std::min<int32_t>(static_cast<int32_t>(v.shape[2]), widths[i] / o.crop.frame_px);
    }
    decoded = ctc_greedy(v.as<float>(), n, static_cast<int>(v.shape[1]), static_cast<int>(v.shape[2]), lengths);
  });
  std::array<double, 2> sum{}, chars{};
  for (int i = 0; i < n; ++i) {
    const CtcLine& d = decoded[static_cast<size_t>(i)];
    const size_t way = static_cast<size_t>(i) < m ? 0 : 1;
    for (size_t c = 0; c < d.ids.size(); ++c) {
      const int32_t id = d.ids[c];
      if (id <= 0 || static_cast<size_t>(id) >= vocab.size()) continue;
      if (vocab[static_cast<size_t>(id)].find_first_not_of(" \t") == std::string::npos) continue;  // a space
      sum[way] += d.probs[c];
      chars[way] += 1;
    }
  }
  return {chars[0] > 0 ? sum[0] / chars[0] : 0.0, chars[1] > 0 ? sum[1] / chars[1] : 0.0};
}

void Engine::Impl::recognize(Job& j, std::span<const size_t> lines, int k) {
  try {
    read_lines(j, lines, k);
  } catch (...) {
    j.fail(std::current_exception());
  }
  if (j.left.fetch_sub(1) == 1) end(j, k);
}

void Engine::Impl::read_lines(Job& j, std::span<const size_t> lines, int k) {
  const int h = o.crop.height;
  for (size_t a = 0; a < lines.size();) {
    // one batch for each width bucket the task's lines fall in
    const int bw = width_bucket(crop_region(j.out.lines[lines[a]].box, o.crop).width, o.bucket_ratio);
    size_t b = a;
    std::vector<LineBox> boxes;
    while (b < lines.size() &&
           width_bucket(crop_region(j.out.lines[lines[b]].box, o.crop).width, o.bucket_ratio) == bw) {
      boxes.push_back(j.out.lines[lines[b]].box);
      ++b;
    }
    const int m = static_cast<int>(boxes.size());
    std::vector<uint8_t> crops(static_cast<size_t>(m) * h * bw);
    std::vector<int32_t> widths(m);
    crop_lines(j.up.view, boxes, bw, crops.data(), widths, o.crop);
    Tensor x = Tensor::empty(DType::kFloat32, {m, 1, h, bw});
    float* px = x.data<float>().data();
    for (size_t i = 0; i < crops.size(); ++i) px[i] = 1.0f - crops[i] / 255.0f;
    // The logits decoded where the recognizer wrote them (about 20 MB a page, read once): no copy.
    std::vector<int32_t> lengths(m);
    std::vector<CtcLine> decoded;
    std::vector<std::pair<size_t, std::vector<BeamLine>>> waiting;  // gated lines for the page's rescoring
    const std::vector<Tensor> in = one(std::move(x));
    w[k].rec->run(in, [&](std::span<const Session::OutputView> out) {
      const Session::OutputView& v = out[0];
      if (rec_head) {  // the head and the argmax a line at a time, on its own frames
        if (v.dtype != DType::kFloat32 || v.shape.size() != 4 || v.shape[0] != m || v.shape[1] != rec_head->head.k) {
          throw Error(o.rec + " gives features " + shape_string(v.shape) + " for " + std::to_string(m) + " lines");
        }
        const int kk = static_cast<int>(v.shape[1]), frames = static_cast<int>(v.shape[3]);
        std::vector<int32_t> ids(static_cast<size_t>(m) * frames, 0);
        std::vector<float> probs(static_cast<size_t>(m) * frames, 0.0f);
        const float* fv = v.as<float>();
        for (int i = 0; i < m; ++i) {
          lengths[i] = std::min<int32_t>(frames, widths[i] / o.crop.frame_px);
          cpu::ctc_head(fv + static_cast<size_t>(i) * kk * frames, kk, frames, lengths[i], rec_head->head,
                        ids.data() + static_cast<size_t>(i) * frames, probs.data() + static_cast<size_t>(i) * frames);
        }
        decoded = ctc_collapse(ids.data(), probs.data(), m, frames, lengths);
        detail::beam_lines(decoded, lengths, rec_head->head.classes, frames, o, vocab,
                           [&](size_t i, std::vector<float>& scratch) {  // the head's logits, for this line alone
                             scratch.resize(static_cast<size_t>(rec_head->head.classes) * frames);
                             cpu::rec_head_logits(fv + i * kk * frames, kk, frames, lengths[i], rec_head->head,
                                                  scratch.data());
                             return static_cast<const float*>(scratch.data());
                           },
                           &waiting);
        return;
      }
      if (v.dtype != DType::kFloat32 || v.shape.size() != 3 || v.shape[0] != m) {
        throw Error(o.rec + " gives logits " + shape_string(v.shape) + " for " + std::to_string(m) + " lines");
      }
      for (int i = 0; i < m; ++i) {
        lengths[i] = std::min<int32_t>(static_cast<int32_t>(v.shape[2]), widths[i] / o.crop.frame_px);
      }
      const int classes = static_cast<int>(v.shape[1]), frames = static_cast<int>(v.shape[2]);
      decoded = ctc_greedy(v.as<float>(), m, classes, frames, lengths);
      detail::beam_lines(
          decoded, lengths, classes, frames, o, vocab,
          [&](size_t i, std::vector<float>&) { return v.as<float>() + i * classes * frames; }, &waiting);
    });
    // the lines that wait for the page's rescoring (detail::rescore_page, in finish), read there with the line above
    std::vector<char> waits(static_cast<size_t>(m), 0);
    if (!waiting.empty()) {
      std::vector<detail::UnsureLine> mine;
      for (auto& [i, nb] : waiting) {
        detail::UnsureLine u;
        u.line = lines[a + i];
        u.length = lengths[i];
        u.nbest = std::move(nb);
        if (o.spaces || o.word_boxes_at_ink) {
          u.ink.resize(static_cast<size_t>(bw));
          const uint8_t* c = crops.data() + i * h * bw;
          if (detail::ink_columns(c, widths[i], h, bw, o.crop, u.ink.data())) {
            u.ink_width = widths[i];
          } else {
            u.ink.clear();
          }
        }
        waits[i] = 1;
        mine.push_back(std::move(u));
      }
      std::lock_guard lk(j.unsure_m);
      for (auto& u : mine) j.unsure.push_back(std::move(u));
    }
    if (o.spaces || o.word_boxes_at_ink) {  // each crop's columns of ink, for its spaces and its words' boxes
      std::vector<uint8_t> ink(static_cast<size_t>(bw));
      for (int i = 0; i < m; ++i) {
        if (waits[static_cast<size_t>(i)]) continue;
        const uint8_t* c = crops.data() + static_cast<size_t>(i) * h * bw;
        const bool has = detail::ink_columns(c, widths[i], h, bw, o.crop, ink.data());
        detail::read_line(j.out.lines[lines[a + i]], decoded[i], lengths[i], o.crop, vocab,
                          has ? ink.data() : nullptr, widths[i], o.spaces ? &*o.spaces : nullptr, o.char_confidence,
                          o.word_boxes_at_ink);
      }
    } else {
      for (int i = 0; i < m; ++i) {
        if (waits[static_cast<size_t>(i)]) continue;
        detail::read_line(j.out.lines[lines[a + i]], decoded[i], lengths[i], o.crop, vocab, nullptr, 0, nullptr,
                          o.char_confidence);
      }
    }
    a = b;
  }
}

void Engine::Impl::finish(Job& j, int k) {
  OcrPage& out = j.out;
  detail::rescore_page(out, j.unsure, o, vocab);
  j.unsure.clear();
  out.ms.recognize = ms_since(j.lines_start);
  detail::finish_page(out, w[k].order.get(), o);
  out.ms.total = ms_since(j.start);
}

// ---------------------------------------------------------------- the steps the pipeline shares

namespace detail {

LineTasks line_tasks(std::span<const OcrLine> lines, const CropRule& crop, int parts, int line_batch, double ratio) {
  const size_t n = lines.size();
  std::vector<int> bucket(n);
  for (size_t i = 0; i < n; ++i) bucket[i] = width_bucket(crop_region(lines[i].box, crop).width, ratio);
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return bucket[a] < bucket[b]; });
  LineTasks plan;
  if (parts <= 0) {  // every core busy: tasks of line_batch width-sorted lines, which other pages' workers steal
    const size_t chunk = static_cast<size_t>(std::max(1, line_batch));
    plan.lines = std::move(order);
    for (size_t a = 0; a < n; a += chunk) plan.starts.push_back(a);
    plan.starts.push_back(n);
    return plan;
  }
  // Idle cores: a task each, split by cost (a line costs its bucket's width): the widest first, each into the least
  // loaded task (equal counts of width-sorted lines left the widest task 2.3 times the mean on the median page);
  // inside each task the lines by width again, so a bucket's lines stay one batch.
  const int p = static_cast<int>(std::min<size_t>(static_cast<size_t>(parts), n));
  std::vector<std::vector<size_t>> part(p);
  std::vector<int64_t> load(p, 0);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const int t = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    load[t] += bucket[*it];
    part[t].push_back(*it);
  }
  for (auto& t : part) {
    std::stable_sort(t.begin(), t.end(), [&](size_t a, size_t b) { return bucket[a] < bucket[b]; });
    plan.starts.push_back(plan.lines.size());
    plan.lines.insert(plan.lines.end(), t.begin(), t.end());
  }
  plan.starts.push_back(n);
  return plan;
}

OrderModel choose_order(const std::filesystem::path& set, const EngineOptions& o) {
  OrderModel m;
  if (!o.use_order) return m;
  const auto built = compiled_backends();
  const bool has_ort = std::find(built.begin(), built.end(), Backend::kOnnxRuntime) != built.end();
  if (!o.order_model.empty()) {
    m.file = o.order_model;
    m.backend = o.order_model.extension() == ".bin" ? Backend::kNative : Backend::kOnnxRuntime;
    if (m.backend == Backend::kOnnxRuntime && !has_ort) {
      throw Error(o.order_model.string() + ": an ONNX order model runs on ONNX Runtime, not built in");
    }
  } else if (o.backend != Backend::kOnnxRuntime && std::filesystem::is_regular_file(set / "order.native.bin")) {
    m.file = set / "order.native.bin";
    m.backend = Backend::kNative;
  } else if (has_ort && std::filesystem::is_regular_file(set / "order.onnx")) {
    m.file = set / "order.onnx";
    m.backend = Backend::kOnnxRuntime;
  }
  return m;
}

int fit_side(int side, int longest, int to) {
  return std::max(1, static_cast<int>(std::lround(1.0 * side * to / longest)));
}

GrayImage det_scale(const GrayView& page, int long_side, int64_t area) {
  const int longest = std::max(page.width, page.height);
  int w = fit_side(page.width, longest, long_side), h = fit_side(page.height, longest, long_side);
  if (area > 0 && 2 * static_cast<int64_t>(w) * h < area) {  // a tall or wide page, by its area
    const double f = std::min(1.0, std::sqrt(static_cast<double>(area) / (1.0 * page.width * page.height)));
    w = std::max(1, static_cast<int>(std::lround(page.width * f)));
    h = std::max(1, static_cast<int>(std::lround(page.height * f)));
  }
  return resize_gray(page, w, h);
}

void thumbnail_input(const GrayView& small, int page_w, int page_h, int side, float* out) {
  const int longest = std::max(page_w, page_h);
  ink_input(small, fit_side(page_w, longest, side), fit_side(page_h, longest, side), side, side, out);
}

int rotation_of(std::span<const float> z, float turn_probability, bool quarters) {
  const size_t best = static_cast<size_t>(std::max_element(z.begin(), z.end()) - z.begin());
  double sum = 0;
  for (float v : z) sum += std::exp(v - z[best]);
  if (quarters && z.size() >= 12) {  // each quarter its three bins of 30 degrees (11, 0, 1 the upright's)
    std::array<double, 4> q{};
    for (size_t b = 0; b < 12; ++b) q[((b + 1) / 3) % 4] += std::exp(z[b] - z[best]) / sum;
    const size_t t = static_cast<size_t>(std::max_element(q.begin(), q.end()) - q.begin());
    return t != 0 && q[t] >= turn_probability ? static_cast<int>(t) * 90 : 0;
  }
  const double p = 1.0 / sum;
  return p >= turn_probability && (best == 3 || best == 6 || best == 9) ? static_cast<int>(best) * 30 : 0;
}

SidewaysMass sideways_mass(std::span<const float> z) {
  SidewaysMass m;
  if (z.size() < 12) return m;
  const float top = *std::max_element(z.begin(), z.end());
  double sum = 0;
  for (float v : z) sum += std::exp(v - top);
  for (size_t b = 2; b <= 4; ++b) m.right += std::exp(z[b] - top) / sum;
  for (size_t b = 8; b <= 10; ++b) m.left += std::exp(z[b] - top) / sum;
  return m;
}

int settle_turn(int rotation, double as_turned, double half_round, const TurnCheck& check, int unread) {
  const bool judged = std::max(as_turned, half_round) >= check.floor;  // else the readings are no evidence
  if (rotation == 180) return !judged ? unread : half_round > as_turned ? 0 : 180;
  if ((rotation == 90 || rotation == 270) && check.quarters && judged && half_round > as_turned) {
    return (rotation + 180) % 360;
  }
  return rotation;
}

int settle_sideways(int side, double as_given, double at_side, double opposite, const TurnCheck& check) {
  const int turn = opposite > at_side ? (side + 180) % 360 : side;
  const double sure = std::max(at_side, opposite);
  return sure >= check.floor && sure > as_given ? turn : 0;
}

void make_upright(const GrayView& page, int rotation, GrayImage small, const EngineOptions& o, Upright& u,
                  std::optional<Skew> skew, const RowSplit& split, const SkewSearch& find) {
  u.view = page;
  u.skew = 0;
  u.small = std::move(small);
  if (rotation) {
    const int q = 4 - rotation / 90;  // its text turned back counterclockwise
    u.turned = rotate_quarter(page, q);
    u.view = u.turned.view();
    u.small = rotate_quarter(u.small.view(), q);
  }
  if (o.deskew) {
    const Skew s = skew && !rotation ? *skew
                   : find            ? find(u.small.view(), o.max_skew)
                                     : find_skew(u.small.view(), o.max_skew);
    if (std::abs(s.degrees) >= o.min_skew && s.gain >= (std::abs(s.degrees) > 5.0 ? o.wide_skew_gain : o.min_skew_gain)) {
      u.skew = s.degrees;
      u.levelled = split ? rotate_page(u.view, s.degrees, split) : rotate_page(u.view, s.degrees);
      u.view = u.levelled.view();
      u.small = rotate_page(u.small.view(), s.degrees);
    }
  }
}

double line_pitch(const GrayView& page) {
  const int h = page.height;
  if (h < 16 || page.width <= 0) return 0;
  std::vector<double> c(static_cast<size_t>(h));
  double mean = 0;
  for (int y = 0; y < h; ++y) {
    const uint8_t* r = page.data + static_cast<int64_t>(y) * page.stride;
    int n = 0;
    for (int x = 0; x < page.width; ++x) n += r[x] <= 160;
    c[static_cast<size_t>(y)] = n;
    mean += n;
  }
  mean /= h;
  for (double& v : c) v -= mean;
  auto at = [&](int lag) {
    double s = 0;
    for (int y = 0; y + lag < h; ++y) s += c[static_cast<size_t>(y)] * c[static_cast<size_t>(y + lag)];
    return s / (h - lag);
  };
  const double r0 = at(0);
  if (r0 <= 0) return 0;
  const int most = std::min(64, h / 2);
  std::vector<double> r(static_cast<size_t>(most) + 2, 0.0);
  double top = 0;
  for (int lag = 3; lag <= most + 1; ++lag) {
    r[static_cast<size_t>(lag)] = at(lag);
    if (lag >= 4 && lag <= most) top = std::max(top, r[static_cast<size_t>(lag)]);
  }
  if (top < 0.3 * r0) return 0;
  // a periodic profile peaks again at twice its pitch: the smallest lag that is a peak within 90% of the largest
  for (int lag = 4; lag <= most; ++lag) {
    const double v = r[static_cast<size_t>(lag)];
    if (v >= 0.9 * top && v >= r[static_cast<size_t>(lag - 1)] && v >= r[static_cast<size_t>(lag + 1)]) return lag;
  }
  return 0;
}

Detection on_page(const Detection& d, int vw, int vh, int dw, int dh) {
  const double sx = 1.0 * vw / dw, sy = 1.0 * vh / dh;
  auto to_page = [&](DetBox b) {
    b.box = {std::clamp(b.box.x0 * sx, 0.0, 1.0 * vw), std::clamp(b.box.y0 * sy, 0.0, 1.0 * vh),
             std::clamp(b.box.x1 * sx, 0.0, 1.0 * vw), std::clamp(b.box.y1 * sy, 0.0, 1.0 * vh)};
    return b;
  };
  Detection p;
  p.lines.reserve(d.lines.size());
  for (const DetBox& l : d.lines) p.lines.push_back(to_page(l));
  for (const DetBox& b : d.pictures) p.pictures.push_back(to_page(b));
  p.picture_mask = d.picture_mask;  // its map pixels now cover the page's
  p.picture_mask.px_x *= sx;
  p.picture_mask.px_y *= sy;
  return p;
}

std::optional<Detection> second_pass(const GrayView& upright, int dw, int dh, const EngineOptions& o,
                                     const DetectRun& run, const Detection& first) {
  double f = std::min(o.det.second_pass_scale, 1.0 * o.second_pass_long_side / std::max(dw, dh));
  if (o.det.second_pass_target > 0) {  // the tiny lines to that height, within the page's own pixels
    std::vector<double> tiny;
    for (const DetBox& l : first.lines) {
      const double lh = l.box.y1 - l.box.y0;
      if (lh < o.det.second_pass_below) tiny.push_back(lh);
    }
    if (!tiny.empty()) {
      std::nth_element(tiny.begin(), tiny.begin() + tiny.size() / 2, tiny.end());
      const double cap = std::max(o.det.second_pass_scale, 1.0 * upright.width / std::max(1, dw));
      f = std::min(o.det.second_pass_target / std::max(1.0, tiny[tiny.size() / 2]), cap);
    }
  }
  const int w = std::max(1, static_cast<int>(std::lround(dw * f)));
  const int h = std::max(1, static_cast<int>(std::lround(dh * f)));
  if (w <= dw && h <= dh) return std::nullopt;
  const StripRule rule{StripRule{}.halo, StripRule{}.align, o.det.stride};
  const int64_t side = round_up(o.det_long_side, 32);
  const int pw = round_up(w, 32), ph = round_up(h, 32);
  if (o.det.second_pass_bands) {
    // The tiny lines' bands alone, whether the pass was taken by the median or by share. Their rows at the second
    // scale, widened either side by the tiny lines' median spacing (at least two of their heights): the first pass
    // misses tiny lines, often every other one, so a missed one lies within a spacing of a found one ...
    const double sy = 1.0 * h / dh;
    std::vector<const DetBox*> tiny;
    for (const DetBox& l : first.lines) {
      if (l.box.y1 - l.box.y0 < o.det.second_pass_below) tiny.push_back(&l);
    }
    std::vector<double> centres, steps, heights;
    for (const DetBox* l : tiny) {
      centres.push_back((l->box.y0 + l->box.y1) / 2);
      heights.push_back(l->box.y1 - l->box.y0);
    }
    std::sort(centres.begin(), centres.end());
    for (size_t i = 1; i < centres.size(); ++i) {
      if (centres[i] - centres[i - 1] > 0) steps.push_back(centres[i] - centres[i - 1]);
    }
    auto median = [](std::vector<double> v) {
      if (v.empty()) return 0.0;
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
      return v[v.size() / 2];
    };
    const double margin = std::max(2 * median(heights), median(steps));
    std::vector<std::pair<int, int>> cores;
    for (const DetBox* l : tiny) {
      const int c0 = std::max(0, static_cast<int>(std::floor((l->box.y0 - margin) * sy)));
      const int c1 = std::min(h, static_cast<int>(std::ceil((l->box.y1 + margin) * sy)));
      if (c1 > c0) cores.emplace_back(c0, c1);
    }
    std::sort(cores.begin(), cores.end());
    std::vector<std::pair<int, int>> joined;  // ... joined where closer than second_pass_join rows
    for (const auto& c : cores) {
      if (!joined.empty() && c.first - joined.back().second < o.det.second_pass_join) {
        joined.back().second = std::max(joined.back().second, c.second);
      } else {
        joined.push_back(c);
      }
    }
    Detection second;
    for (const auto& [c0, c1] : joined) {
      // the band: its core and a halo either side, aligned, within the padded page; its rows of the page at the
      // second scale as the whole page's resample makes them, paper below the page
      const int b0 = std::max(0, (c0 - rule.halo) / rule.align * rule.align);
      const int b1 = std::min(ph, round_up(c1 + rule.halo, rule.align));
      const int rows = std::min(b1, h) - b0;
      GrayImage band;
      band.width = w;
      band.height = rows;
      band.pixels.resize(static_cast<size_t>(w) * rows);
      resample_gray_rows(upright, 0, 0, upright.width, upright.height, w, h, b0, b0 + rows, band.pixels.data(), w);
      Tensor x = Tensor::empty(DType::kFloat32, {1, 1, b1 - b0, pw});
      ink_input(band.view(), w, rows, pw, b1 - b0, x.data<float>().data());
      const int64_t by_pixels = (static_cast<int64_t>(b1 - b0) * pw + side * side - 1) / (side * side);
      const int strips = static_cast<int>(std::clamp<int64_t>(by_pixels, 1, std::max(1, (b1 - b0) / (2 * rule.halo))));
      const Tensor maps = run_in_strips(x, strips, run, rule);
      const Shape& s = maps.shape();
      const Detection d = decode_det(maps.data<float>().data(), static_cast<int>(s[2]), static_cast<int>(s[3]), 1.0, o.det);
      auto keep = [&](const std::vector<DetBox>& from, std::vector<DetBox>& to) {  // centre in the core, moved to the page
        for (DetBox b : from) {
          const double cy = (b.box.y0 + b.box.y1) / 2 + b0;
          if (cy < c0 || cy >= c1) continue;
          b.box.y0 += b0;
          b.box.y1 += b0;
          to.push_back(b);
        }
      };
      keep(d.lines, second.lines);
      keep(d.pictures, second.pictures);
    }
    return on_page(second, upright.width, upright.height, w, h);
  }
  const GrayImage page = resize_gray(upright, w, h);
  Tensor x = Tensor::empty(DType::kFloat32, {1, 1, ph, pw});
  ink_input(page.view(), w, h, pw, ph, x.data<float>().data());
  // Strips of about a first pass's pixels (the detector's long side squared), so
  // the detector's memory, which keeps its largest run's, stays about a first
  // pass's; their cores at least two halos high, so the halos at most double
  // their rows.
  const int64_t by_pixels = (static_cast<int64_t>(ph) * pw + side * side - 1) / (side * side);
  const int strips = static_cast<int>(std::clamp<int64_t>(by_pixels, 1, std::max(1, ph / (2 * rule.halo))));
  const Tensor maps = run_in_strips(x, strips, run, rule);
  const Shape& s = maps.shape();
  return on_page(decode_det(maps.data<float>().data(), static_cast<int>(s[2]), static_cast<int>(s[3]), 1.0, o.det),
                 upright.width, upright.height, w, h);
}

void place_detection(const Detection& first, const GrayView& upright, int dw, int dh, const EngineOptions& o,
                     const DetectRun& run, OcrPage& out) {
  Detection d = on_page(first, upright.width, upright.height, dw, dh);
  if (run && takes_second_pass(first, o.det)) {
    const auto t = Clock::now();
    if (const std::optional<Detection> second = second_pass(upright, dw, dh, o, run, first)) {
      d = merge_passes(d, *second, 1.0 * upright.height / dh, o.det);
      out.second_pass = true;
      out.ms.second_pass = ms_since(t);
    }
  }
  for (const DetBox& l : d.lines) {
    const LineBox& b = l.box;
    if (b.x1 - b.x0 >= 1 && b.y1 - b.y0 >= 1) out.lines.push_back({b, "", 0.0f, l.score});
  }
  for (const DetBox& p : d.pictures) out.pictures.push_back(p.box);
  out.picture_mask = std::move(d.picture_mask);
}

bool ink_columns(const uint8_t* crop, int width, int h, int64_t stride, const CropRule& rule, uint8_t* out) {
  if (width <= 0 || h <= 0) return false;
  // the text's rows: the crop less its padding above and below (pad_v of the text's height each)
  const int pad = static_cast<int>(std::lround(h * rule.pad_v / (1 + 2 * rule.pad_v)));
  const int r0 = std::min(pad, h - 1), r1 = std::max(r0 + 1, h - pad);
  std::array<int32_t, 256> hist{};
  std::vector<uint8_t> low(static_cast<size_t>(width), 255);  // each column's darkest, in the text's rows
  for (int y = r0; y < r1; ++y) {
    const uint8_t* row = crop + y * stride;
    for (int x = 0; x < width; ++x) {  // a loop the compiler takes to pminub
      low[static_cast<size_t>(x)] = std::min(low[static_cast<size_t>(x)], row[x]);
      ++hist[row[x]];
    }
  }
  const int64_t n = static_cast<int64_t>(r1 - r0) * width;
  int darkest = 0;
  while (darkest < 255 && hist[static_cast<size_t>(darkest)] == 0) ++darkest;
  int64_t seen = 0;
  int p90 = 255;
  for (int v = 0; v < 256; ++v) {
    seen += hist[static_cast<size_t>(v)];
    if (seen * 10 >= n * 9) {
      p90 = v;
      break;
    }
  }
  if (p90 - darkest < 32) return false;
  const int t = (darkest + p90) / 2;
  for (int x = 0; x < width; ++x) out[x] = low[static_cast<size_t>(x)] < t;
  return true;
}

void rescore_page(OcrPage& page, std::vector<UnsureLine>& lines, const EngineOptions& o,
                  const std::vector<std::string>& vocab) {
  if (lines.empty()) return;
  const int32_t B = o.rescorer->boundary();
  // every line's text as read, a waiting line's its best reading: one another's context
  std::vector<std::string> text(page.lines.size());
  for (size_t i = 0; i < page.lines.size(); ++i) text[i] = page.lines[i].text;
  for (const UnsureLine& u : lines) {
    std::string t;
    for (const int32_t id : u.nbest.front().line.ids) {
      if (id > 0 && static_cast<size_t>(id) < vocab.size()) t += vocab[static_cast<size_t>(id)];
    }
    text[u.line] = std::move(t);
  }
  std::unordered_map<std::string, int32_t> index;
  size_t longest = 1;
  for (size_t c = 1; c < vocab.size(); ++c) {
    if (vocab[c].empty()) continue;
    index.emplace(vocab[c], static_cast<int32_t>(c));
    longest = std::max(longest, vocab[c].size());
  }
  // a text's classes, the longest class that matches at each place (a class may be more than one code point);
  // a code point no class starts with is skipped
  auto classes_of = [&](const std::string& s, std::vector<int32_t>& out) {
    for (size_t i = 0; i < s.size();) {
      size_t n = std::min(longest, s.size() - i);
      for (; n > 0; --n) {
        const auto it = index.find(s.substr(i, n));
        if (it != index.end()) {
          out.push_back(it->second);
          break;
        }
      }
      if (n > 0) {
        i += n;
        continue;
      }
      const unsigned char b = static_cast<unsigned char>(s[i]);
      i += b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
    }
  };
  std::vector<std::vector<int32_t>> contexts(lines.size());
  std::vector<std::vector<std::vector<int32_t>>> readings(lines.size());
  std::vector<RescoreQuery> queries(lines.size());
  for (size_t k = 0; k < lines.size(); ++k) {
    const UnsureLine& u = lines[k];
    const LineBox& b = page.lines[u.line].box;
    const double h = b.y1 - b.y0, mid = 0.5 * (b.y0 + b.y1);
    std::ptrdiff_t above = -1;
    for (size_t j = 0; j < page.lines.size(); ++j) {
      if (j == u.line) continue;
      const LineBox& a = page.lines[j].box;
      if (a.y1 > mid || b.y0 - a.y1 > 1.5 * h) continue;
      const double overlap = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
      if (overlap < 0.5 * std::min(a.x1 - a.x0, b.x1 - b.x0)) continue;
      if (above < 0 || a.y1 > page.lines[static_cast<size_t>(above)].box.y1) above = static_cast<std::ptrdiff_t>(j);
    }
    std::vector<int32_t>& ctx = contexts[k];
    ctx.push_back(B);
    if (above >= 0) {
      classes_of(text[static_cast<size_t>(above)], ctx);
      // the line above's last 96 at most, cut as a training window starts: mid-line, no boundary before it
      if (ctx.size() > 97) ctx.erase(ctx.begin(), ctx.end() - 96);
      ctx.push_back(B);
    }
    for (const BeamLine& r : u.nbest) readings[k].push_back(r.line.ids);
    queries[k] = {contexts[k], readings[k]};
  }
  std::vector<std::vector<double>> scores(lines.size());
  o.rescorer->score_lines(queries, scores);
  for (size_t k = 0; k < lines.size(); ++k) {
    UnsureLine& u = lines[k];
    size_t best = 0;
    for (size_t i = 1; i < u.nbest.size(); ++i) {
      if (u.nbest[i].score + o.beam.rescore * scores[k][i] > u.nbest[best].score + o.beam.rescore * scores[k][best]) {
        best = i;
      }
    }
    read_line(page.lines[u.line], u.nbest[best].line, u.length, o.crop, vocab, u.ink.empty() ? nullptr : u.ink.data(),
              u.ink_width, u.ink.empty() || !o.spaces ? nullptr : &*o.spaces, o.char_confidence, o.word_boxes_at_ink);
  }
}

namespace {

std::string model_group(const EngineOptions& o) { return o.rec.rfind("rec-", 0) == 0 ? o.rec.substr(4) : o.rec; }

// A mode's switches on o before the models are attached: the beam on, the model it does not name off; a model it
// names that is neither given nor in the set refused
void apply_lm_mode(EngineOptions& o, const std::filesystem::path& set) {
  if (o.lm_mode == LmMode::kAuto) return;
  if (o.lm_mode == LmMode::kNone) {
    o.beam.width = 0;
    return;
  }
  if (o.beam.width < 2) o.beam.width = kLmBeamWidth;
  const bool ngram = o.lm_mode != LmMode::kTransformer, transformer = o.lm_mode != LmMode::kNgram;
  const std::string mode(lm_mode_name(o.lm_mode)), group = model_group(o);
  if (!ngram) {
    o.language_model.reset();
    o.lm = "off";
  } else if (!o.language_model &&
             (o.lm == "off" || (o.lm.empty() && !std::filesystem::exists(set / ("lm-" + group + ".bin"))))) {
    throw Error("language models \"" + mode + "\": no n-gram model (the set has no lm-" + group +
                ".bin; give one: lm)");
  }
  if (!transformer) {
    o.rescorer.reset();
    o.tlm = "off";
  } else if (!o.rescorer &&
             (o.tlm == "off" || (o.tlm.empty() && !std::filesystem::exists(set / ("tlm-" + group + ".bin"))))) {
    throw Error("language models \"" + mode + "\": no transformer (the set has no tlm-" + group +
                ".bin; give one: tlm)");
  }
}

}  // namespace

void attach_language_model(EngineOptions& o, const std::filesystem::path& set, const std::vector<std::string>& vocab,
                           int rescorer_gpu) {
  apply_lm_mode(o, set);
  const float tlm_gate = attach_rescorer(o, set, vocab, rescorer_gpu);
  float ngram_gate = 0;
  if (o.beam.on() && !o.language_model && o.lm != "off") {
    std::filesystem::path file = o.lm;
    if (file.empty()) file = set / ("lm-" + model_group(o) + ".bin");
    if (!o.lm.empty() || std::filesystem::exists(file)) {  // the set has none: the beam reads with the recognizer alone
      std::shared_ptr<NgramModel> m = NgramModel::open(file);
      m->check_vocab(vocab, file.string());
      o.beam.alpha = o.lm_alpha.value_or(m->header().alpha);
      o.beam.beta = o.lm_beta.value_or(m->header().beta);
      ngram_gate = m->header().gate;
      o.language_model = std::move(m);
    }
  }
  if (o.lm_mode == LmMode::kAuto || o.lm_mode == LmMode::kNone) return;
  // the gate the models were tuned at: the n-gram's where it reads, else the transformer's
  const float tuned = o.lm_mode == LmMode::kTransformer ? tlm_gate : ngram_gate;
  if (tuned > 0) o.beam.gate = tuned;
  if (o.lm_gate) o.beam.gate = *o.lm_gate;
}

float attach_rescorer(EngineOptions& o, const std::filesystem::path& set, const std::vector<std::string>& vocab,
                      int gpu) {
  if (!o.beam.on() || o.rescorer || o.tlm == "off") return 0;
  std::filesystem::path file = o.tlm;
  if (file.empty()) {
    // the set's own transformer only where a mode names it: by hand (auto) the beam reads with the n-gram alone,
    // since the transformer gains little over the n-gram at about four times the CPU's time
    if (o.lm_mode == LmMode::kAuto) return 0;
    file = set / ("tlm-" + model_group(o) + ".bin");
    if (!std::filesystem::exists(file)) return 0;
  }
  std::shared_ptr<TransformerLM> t = TransformerLM::open(file);
  t->check_vocab(vocab, file.string());
  o.beam.rescore = o.tlm_alpha.value_or(t->header().alpha);
  const float gate = t->header().gate;
  if (gpu >= 0) {
    o.rescorer = cuda_transformer_lm(file, gpu);
  } else {
    o.rescorer = std::move(t);
  }
  return gate;
}

std::string decoded_text(const CtcLine& d, const std::vector<std::string>& vocab) {
  std::string s;
  for (const int32_t id : d.ids) {
    if (id > 0 && static_cast<size_t>(id) < vocab.size()) s += vocab[static_cast<size_t>(id)];
  }
  return s;
}

BeamRule beam_rule(const EngineOptions& o, const CtcLine& greedy, const std::vector<std::string>& vocab) {
  BeamRule r = o.beam;
  const bool any = std::any_of(o.lm_kinds.begin(), o.lm_kinds.end(), [](const EngineOptions::KindWeights& k) {
    return k.alpha || k.beta || k.gate;
  });
  if (!any) return r;
  const EngineOptions::KindWeights& k = o.lm_kinds[static_cast<size_t>(line_kind(decoded_text(greedy, vocab)))];
  if (k.alpha) r.alpha = *k.alpha;
  if (k.beta) r.beta = *k.beta;
  if (k.gate) r.gate = *k.gate;
  return r;
}

float decoded_confidence(const CtcLine& d, const std::vector<std::string>& vocab, bool char_confidence) {
  // read_line's sums, in its order
  if (!char_confidence) {
    double sum = 0;
    for (float p : d.probs) sum += p;
    return d.ids.empty() ? 0.0f : static_cast<float>(sum / d.ids.size());
  }
  double sum = 0;
  int64_t chars = 0;
  for (size_t c = 0; c < d.ids.size(); ++c) {
    const int32_t id = d.ids[c];
    if (id <= 0 || static_cast<size_t>(id) >= vocab.size()) continue;
    if (vocab[static_cast<size_t>(id)].find_first_not_of(" \t") == std::string::npos) continue;  // a space
    sum += d.probs[c];
    ++chars;
  }
  return chars ? static_cast<float>(sum / static_cast<double>(chars)) : 0.0f;
}

void read_line(OcrLine& line, const CtcLine& d, int32_t length, const CropRule& crop,
               const std::vector<std::string>& vocab, const uint8_t* ink, int ink_width, const SpaceRule* spaces,
               bool char_confidence, bool words_at_ink) {
  auto is_space = [&](size_t c) {
    const int32_t id = d.ids[c];
    return id > 0 && static_cast<size_t>(id) < vocab.size() &&
           vocab[static_cast<size_t>(id)].find_first_not_of(" \t") == std::string::npos;
  };
  auto is_char = [&](size_t c) {
    const int32_t id = d.ids[c];
    return id > 0 && static_cast<size_t>(id) < vocab.size() && !is_space(c);
  };
  // The line's median blank run between inks, in crop columns (SpaceRule::wider), found at the first unsure space.
  double median_gap = -1;
  auto line_gap = [&] {
    if (median_gap >= 0) return median_gap;
    std::vector<int> runs;
    int run = 0;
    bool inked = false;
    for (int x = 0; x < ink_width; ++x) {
      if (!ink[x]) {
        ++run;
        continue;
      }
      if (inked && run > 0) runs.push_back(run);
      run = 0;
      inked = true;
    }
    median_gap = 0;
    if (!runs.empty()) {
      std::nth_element(runs.begin(), runs.begin() + runs.size() / 2, runs.end());
      median_gap = runs[runs.size() / 2];
    }
    return median_gap;
  };
  // Whether the ink bears out the space at c: a blank run of the crop's columns, between its two neighbouring
  // characters' frames, `wider` times the line's median and min_gap of the text's height (no neighbour on a side:
  // kept).
  auto parted = [&](size_t c) {
    size_t a = c, b = c;
    while (a > 0 && !is_char(a - 1)) --a;
    while (b + 1 < d.ids.size() && !is_char(b + 1)) ++b;
    if (a == 0 || b + 1 >= d.ids.size()) return true;
    const int x0 = std::clamp(d.frames[a - 1] * crop.frame_px, 0, ink_width);
    const int x1 = std::clamp(d.frames[b + 1] * crop.frame_px, 0, ink_width);
    const double text_h = crop.height / (1 + 2 * crop.pad_v);
    int run = 0, longest = 0;
    for (int x = x0; x < x1; ++x) {
      run = ink[x] ? 0 : run + 1;
      longest = std::max(longest, run);
    }
    return longest >= std::max(spaces->min_gap * text_h, spaces->wider * line_gap());
  };
  // A frame's place on the page: frame f starts at crop x f * frame_px, and the
  // crop is its region of the page resampled to the crop's own width.
  const CropRegion r = crop_region(line.box, crop);
  const double per_px = (r.x1 - r.x0) / std::max(1, r.width);
  auto page_x = [&](int frame) { return std::clamp(r.x0 + frame * crop.frame_px * per_px, line.box.x0, line.box.x1); };
  auto page_cx = [&](int cx) { return std::clamp(r.x0 + cx * per_px, line.box.x0, line.box.x1); };
  const bool snap = ink && words_at_ink;
  double sum = 0, word_sum = 0, char_sum = 0;
  int word_chars = 0, word_cx0 = 0;
  int64_t chars = 0;
  float least = 1;
  bool any = false;
  OcrWord word;
  auto end_word = [&](int frame) {
    if (word.text.empty()) return;
    word.box.x1 = std::max(word.box.x0, page_x(frame));
    if (snap) {  // back from the gap to the word's last ink
      int cx = std::clamp(frame * crop.frame_px, 0, ink_width);
      while (cx > word_cx0 + 1 && !ink[cx - 1]) --cx;
      word.box.x1 = std::max(word.box.x0, page_cx(cx));
    }
    word.confidence = static_cast<float>(word_sum / std::max(1, word_chars));
    line.words.push_back(std::move(word));
    word = OcrWord{};
    word_sum = 0;
    word_chars = 0;
  };
  for (size_t c = 0; c < d.ids.size(); ++c) {
    const int32_t id = d.ids[c];
    sum += d.probs[c];
    if (id <= 0 || static_cast<size_t>(id) >= vocab.size()) continue;
    const std::string& ch = vocab[id];
    if (ch.find_first_not_of(" \t") == std::string::npos) {  // a space ends a word, unless the ink belies it
      if (ink && spaces && d.probs[c] < spaces->sure && !parted(c)) continue;
      line.text += ch;
      end_word(d.frames[c]);
      continue;
    }
    line.text += ch;
    if (word.text.empty()) {
      word.box = {page_x(d.frames[c]), line.box.y0, line.box.x1, line.box.y1};
      if (snap) {  // out of the first glyph to the blank before it
        int cx = std::clamp(d.frames[c] * crop.frame_px, 0, ink_width);
        while (cx > 0 && ink[cx - 1]) --cx;
        word_cx0 = cx;
        word.box.x0 = page_cx(cx);
      }
    }
    word.text += ch;
    word_sum += d.probs[c];
    char_sum += d.probs[c];
    ++chars;
    ++word_chars;
    least = std::min(least, d.probs[c]);
    any = true;
  }
  end_word(length);
  line.confidence = d.ids.empty() ? 0.0f : static_cast<float>(sum / d.ids.size());
  if (char_confidence) line.confidence = chars ? static_cast<float>(char_sum / static_cast<double>(chars)) : 0.0f;
  line.least = any ? least : 0.0f;
}

// ---------------------------------------------------------------- the gate (GateRule)

// A | at a line's edge, beside its text (GateRule::edge_bars): a column rule the line took in. Taken off the text
// and its words, with the spaces next to it; a word of bars alone goes, the line's box to its next word's edge. A
// line with no letter or digit is left as it is (the whole-line gate's).
static void trim_edge_bars(OcrLine& l) {
  if (kinds_of(l.text).alnum == 0) return;
  auto bars = [](const std::string& s) { return !s.empty() && s.find_first_not_of("| ") == std::string::npos; };
  auto strip = [](std::string& s) {  // the run of bars and spaces at each end, where a bar is in it
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == '|' || s[a] == ' ')) ++a;
    if (s.find('|') >= a) a = 0;
    while (b > a && (s[b - 1] == '|' || s[b - 1] == ' ')) --b;
    if (s.find('|', b) == std::string::npos) b = s.size();
    s = s.substr(a, b - a);
  };
  const std::string before = l.text;
  strip(l.text);
  if (l.text == before || l.words.empty()) return;
  const std::vector<OcrWord> words = l.words;
  while (!l.words.empty() && bars(l.words.back().text)) l.words.pop_back();
  while (!l.words.empty() && bars(l.words.front().text)) l.words.erase(l.words.begin());
  if (l.words.empty()) {  // the words are not the text's: they stay as they were
    l.words = words;
    return;
  }
  strip(l.words.front().text);
  if (l.words.size() > 1) strip(l.words.back().text);
  if (l.words.size() != words.size()) {
    double x0 = l.words.front().box.x0, x1 = l.words.front().box.x1;
    for (const OcrWord& w : l.words) {
      x0 = std::min(x0, w.box.x0);
      x1 = std::max(x1, w.box.x1);
    }
    if (bars(words.front().text)) l.box.x0 = x0;
    if (bars(words.back().text)) l.box.x1 = x1;
  }
}

void gate_whole_lines(OcrPage& page, const GateRule& rule) {
  const size_t n = page.lines.size();
  // The lone marks first (GateRule: bullet_join, dash_cell): a list's marker into the line on its right, an empty
  // cell's dash kept. Each looks at the text lines on its row: those whose heights overlap half of the smaller's.
  std::vector<int> join(n, -1);       // the line a marker joins
  std::vector<char> cell_dash(n, 0);  // a dash kept as a cell's
  std::vector<char> taken(n, 0);      // a line a marker joins already
  if (rule.bullet_join > 0 || rule.dash_cell > 0) {
    for (size_t i = 0; i < n; ++i) {
      const uint32_t c = lone_char(page.lines[i].text);
      const bool dash = is_dash(c), bullet = is_bullet(c);
      if (!dash && !bullet) continue;
      const LineBox& m = page.lines[i].box;
      const double h = std::max(1.0, m.y1 - m.y0);
      double right_gap = 1e300, left_gap = 1e300, far = 0;
      size_t right = n;
      for (size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const OcrLine& o = page.lines[j];
        const double over = std::min(m.y1, o.box.y1) - std::max(m.y0, o.box.y0);
        if (over < 0.5 * std::min(h, std::max(1.0, o.box.y1 - o.box.y0)) || kinds_of(o.text).alnum == 0) continue;
        if (o.box.x0 >= m.x0) {
          const double g = std::max(0.0, o.box.x0 - m.x1);
          if (g < right_gap) {
            right_gap = g;
            right = j;
          }
          far = std::max(far, g);
        } else {
          const double g = std::max(0.0, m.x0 - o.box.x1);
          left_gap = std::min(left_gap, g);
          far = std::max(far, g);
        }
      }
      // a bullet, or a dash with nothing before it on its row and its item close after it, is a list's marker
      const bool marker = bullet || (left_gap > rule.bullet_join * h && (rule.dash_cell <= 0 || right_gap < rule.dash_cell * h));
      if (rule.bullet_join > 0 && marker && right < n && right_gap <= rule.bullet_join * h && !taken[right]) {
        join[i] = static_cast<int>(right);
        taken[right] = 1;
      } else if (rule.dash_cell > 0 && dash && far > 0 && left_gap >= rule.dash_cell * h &&
                 right_gap >= rule.dash_cell * h) {
        cell_dash[i] = 1;  // apart from the text either side of it (a hyphen at a line's end is not)
      }
    }
    for (size_t i = 0; i < n; ++i) {
      if (join[i] < 0) continue;
      const OcrLine& mark = page.lines[i];
      OcrLine& to = page.lines[static_cast<size_t>(join[i])];
      std::string t = mark.text;
      t.erase(0, t.find_first_not_of(" \t"));
      t.erase(t.find_last_not_of(" \t") + 1);
      if (!to.words.empty()) to.words.insert(to.words.begin(), OcrWord{mark.box, t, mark.confidence});
      to.text = t + " " + to.text;
      to.box.x0 = std::min(to.box.x0, mark.box.x0);
    }
  }
  std::vector<OcrLine> kept;
  kept.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (join[i] >= 0) continue;  // a marker, now its item's first word
    OcrLine& l = page.lines[i];
    const TextKinds k = kinds_of(l.text);
    const double w = l.box.x1 - l.box.x0, h = l.box.y1 - l.box.y0;
    const bool sliver = h > rule.sliver * w && k.chars() <= rule.sliver_chars &&
                        (rule.sliver_thin <= 0 || h > rule.sliver_thin * w ||
                         l.text.find_first_not_of(" |lI1!ij()[]{}/\\:;.,'\"`") == std::string::npos);
    const char* why = cell_dash[i]                                                     ? nullptr
                      : k.chars() == 0                                                 ? "empty"
                      : k.alnum == 0 && k.other == 0                                   ? "rules"
                      : sliver                                                         ? "sliver"
                                                                                        : nullptr;
    if (why) {
      page.dropped.push_back({std::move(l), why});
    } else {
      kept.push_back(std::move(l));
    }
  }
  page.lines = std::move(kept);
}

void gate_pieces(OcrPage& page, const GateRule& rule) {
  const size_t n = page.lines.size();
  std::vector<const char*> why(n, nullptr);
  for (size_t i = 0; i < n; ++i) {  // read out of a picture, unsurely
    const OcrLine& l = page.lines[i];
    if ((l.confidence < rule.picture_sure || l.least < rule.picture_least) &&
        page.picture_mask.share(l.box) >= rule.picture_share) {
      why[i] = "picture";
    }
  }
  for (size_t i = 0; i < n; ++i) {  // a few unsure characters with nothing beside them on their row
    const OcrLine& l = page.lines[i];
    if (why[i] || l.confidence >= rule.lone_sure || kinds_of(l.text).alnum > rule.lone_chars) continue;
    if (rule.dash_cell > 0 && is_dash(lone_char(l.text))) continue;  // an empty cell's mark (gate_whole_lines)
    const double h = std::max(1.0, l.box.y1 - l.box.y0);
    bool beside = false;
    for (size_t j = 0; j < n && !beside; ++j) {
      if (j == i || why[j]) continue;
      const LineBox& b = page.lines[j].box;
      const double over = std::min(l.box.y1, b.y1) - std::max(l.box.y0, b.y0);
      const double gap = std::max(b.x0, l.box.x0) - std::min(b.x1, l.box.x1);
      beside = over >= 0.5 * std::min(h, b.y1 - b.y0) && gap <= h;
    }
    if (!beside) why[i] = "lone";
  }
  for (size_t i = 0; i < n; ++i) {  // a short piece over a longer line on its row: that line read its ink
    const OcrLine& l = page.lines[i];
    const int chars = kinds_of(l.text).chars();
    if (why[i] || rule.overlap_chars <= 0 || chars == 0 || chars > rule.overlap_chars) continue;
    const double h = std::max(1.0, l.box.y1 - l.box.y0), w = std::max(1.0, l.box.x1 - l.box.x0);
    for (size_t j = 0; j < n; ++j) {
      if (j == i || why[j] || kinds_of(page.lines[j].text).chars() <= chars) continue;
      const LineBox& b = page.lines[j].box;
      const double over = std::min(l.box.y1, b.y1) - std::max(l.box.y0, b.y0);
      const double across = std::min(l.box.x1, b.x1) - std::max(l.box.x0, b.x0);
      if (over >= 0.5 * std::min(h, b.y1 - b.y0) && across > rule.overlap_share * w) {
        why[i] = "overlap";
        break;
      }
    }
  }
  std::vector<OcrLine> kept;
  kept.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (why[i]) {
      page.dropped.push_back({std::move(page.lines[i]), why[i]});
    } else {
      if (rule.edge_bars) trim_edge_bars(page.lines[i]);
      kept.push_back(std::move(page.lines[i]));
    }
  }
  page.lines = std::move(kept);
}

void blocks_by_geometry(PageOrder& po, std::span<const LineBox> boxes, std::span<const std::string> texts) {
  if (po.blocks.size() <= 1) return;
  std::vector<double> hs, cws;
  for (size_t i = 0; i < boxes.size(); ++i) {
    const double h = boxes[i].y1 - boxes[i].y0, w = boxes[i].x1 - boxes[i].x0;
    const int c = code_points(texts[i]);
    if (h > 0) hs.push_back(h);
    if (c > 0 && w > 0) cws.push_back(w / c);
  }
  auto median = [](std::vector<double>& v, double none) {
    if (v.empty()) return none;
    std::nth_element(v.begin(), v.begin() + static_cast<int64_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  const double lh = std::max(1.0, median(hs, 1.0));
  const double cw = std::max(1.0, median(cws, lh / 2));
  std::vector<LineBox> bb;
  for (const OrderBlock& b : po.blocks) {
    LineBox u = boxes[b.lines.front()];
    for (size_t i : b.lines) {
      u = {std::min(u.x0, boxes[i].x0), std::min(u.y0, boxes[i].y0), std::max(u.x1, boxes[i].x1),
           std::max(u.y1, boxes[i].y1)};
    }
    bb.push_back(u);
  }
  std::vector<size_t> idx(bb.size()), order;
  std::iota(idx.begin(), idx.end(), size_t{0});
  unit_xy_cut(std::move(idx), bb, cw, lh, order);
  std::vector<OrderBlock> blocks;
  po.order.clear();
  for (size_t k : order) {
    po.order.insert(po.order.end(), po.blocks[k].lines.begin(), po.blocks[k].lines.end());
    blocks.push_back(std::move(po.blocks[k]));
  }
  po.blocks = std::move(blocks);
}

void table_spans(OcrPage& page) {
  for (OcrBlock& b : page.blocks) {
    const size_t m = b.cells.size();
    if (b.label != "Table" || m < 2) continue;
    std::vector<LineBox> box(m);
    for (size_t k = 0; k < m; ++k) {
      LineBox u{1e300, 1e300, -1e300, -1e300};
      for (int i : b.cells[k].lines) {
        const LineBox& l = page.lines[static_cast<size_t>(i)].box;
        u = {std::min(u.x0, l.x0), std::min(u.y0, l.y0), std::max(u.x1, l.x1), std::max(u.y1, l.y1)};
      }
      box[k] = u;
    }
    auto over = [](double a0, double a1, double b0, double b1) { return std::min(a1, b1) - std::max(a0, b0); };
    // A cell is wide where it covers more than half of two cells that lie apart across the page (a header over
    // columns); every other cell keeps the model's row and column.
    std::vector<bool> wide(m, false);
    std::vector<size_t> covered;
    for (size_t a = 0; a < m; ++a) {
      covered.clear();
      for (size_t c = 0; c < m; ++c) {
        if (c != a && over(box[a].x0, box[a].x1, box[c].x0, box[c].x1) > 0.5 * (box[c].x1 - box[c].x0)) {
          covered.push_back(c);
        }
      }
      for (size_t x = 0; x < covered.size() && !wide[a]; ++x) {
        for (size_t y = x + 1; y < covered.size(); ++y) {
          const LineBox &p = box[covered[x]], &q = box[covered[y]];
          if (over(p.x0, p.x1, q.x0, q.x1) <= 0) {
            wide[a] = true;
            break;
          }
        }
      }
    }
    if (std::find(wide.begin(), wide.end(), true) == wide.end()) continue;  // no span: the model's grid as it is
    // The model's columns by their narrow cells' extents; a column of wide cells alone (the model gave a header a
    // column of its own) goes, the rest numbered left to right.
    int cols = 0;
    for (const OcrCell& c : b.cells) cols = std::max(cols, c.col + 1);
    std::vector<std::pair<double, double>> extent(static_cast<size_t>(cols), {1e300, -1e300});
    for (size_t k = 0; k < m; ++k) {
      if (wide[k]) continue;
      auto& e = extent[static_cast<size_t>(b.cells[k].col)];
      e = {std::min(e.first, box[k].x0), std::max(e.second, box[k].x1)};
    }
    std::vector<int> kept;  // the model's columns that hold a narrow cell, by their left edge
    for (int c = 0; c < cols; ++c) {
      if (extent[static_cast<size_t>(c)].first <= extent[static_cast<size_t>(c)].second) kept.push_back(c);
    }
    if (kept.empty()) continue;
    std::stable_sort(kept.begin(), kept.end(),
                     [&](int x, int y) { return extent[static_cast<size_t>(x)].first < extent[static_cast<size_t>(y)].first; });
    std::vector<int> renumber(static_cast<size_t>(cols), -1);
    for (size_t t = 0; t < kept.size(); ++t) renumber[static_cast<size_t>(kept[t])] = static_cast<int>(t);
    for (size_t k = 0; k < m; ++k) {
      OcrCell& c = b.cells[k];
      if (!wide[k]) {
        c.col = renumber[static_cast<size_t>(c.col)];
        continue;
      }
      int f = -1, n = 0;  // the kept columns it covers more than half of
      for (size_t t = 0; t < kept.size(); ++t) {
        const auto& e = extent[static_cast<size_t>(kept[t])];
        if (over(box[k].x0, box[k].x1, e.first, e.second) > 0.5 * (e.second - e.first)) {
          if (f < 0) f = static_cast<int>(t);
          ++n;
        }
      }
      if (f < 0) {  // none by half: the column its centre is nearest
        const double x = (box[k].x0 + box[k].x1) / 2;
        double best = 1e300;
        for (size_t t = 0; t < kept.size(); ++t) {
          const auto& e = extent[static_cast<size_t>(kept[t])];
          const double d = x < e.first ? e.first - x : x > e.second ? x - e.second : 0;
          if (d < best) {
            best = d;
            f = static_cast<int>(t);
          }
        }
        n = 1;
      }
      c.col = f;
      c.col_span = std::max(1, n);
    }
    std::stable_sort(b.cells.begin(), b.cells.end(),
                     [](const OcrCell& x, const OcrCell& y) { return x.row != y.row ? x.row < y.row : x.col < y.col; });
  }
}

void text_tables_as_text(OcrPage& page, int max_cell_chars) {
  for (OcrBlock& b : page.blocks) {
    if (b.label != "Table" || b.cells.empty()) continue;
    std::vector<int> chars;
    for (const OcrCell& c : b.cells) {
      int n = 0;
      for (int i : c.lines) n += code_points(page.lines[static_cast<size_t>(i)].text);
      chars.push_back(n);
    }
    std::nth_element(chars.begin(), chars.begin() + static_cast<int64_t>(chars.size() / 2), chars.end());
    if (chars[chars.size() / 2] > max_cell_chars) {
      b.label = "Text";
      b.cells.clear();
    }
  }
}

void finish_page(OcrPage& page, Session* order, const EngineOptions& o) {
  if (o.gate) gate_whole_lines(page, *o.gate);
  if (o.split) page.lines = split_lines(std::move(page.lines), *o.split);
  if (o.gate) gate_pieces(page, *o.gate);
  page.picture_mask = PictureMask{};
  order_page(page, order, o);
}

void order_page(OcrPage& page, Session* model, const EngineOptions& o) {
  const size_t n = page.lines.size();
  std::vector<LineBox> boxes;
  std::vector<std::string> texts;
  for (const OcrLine& l : page.lines) {
    boxes.push_back(l.box);
    texts.push_back(l.text);
  }
  page.blocks.clear();
  page.order = "xy-cut";
  std::vector<size_t> order;
  std::vector<std::vector<float>> probs;  // each block's label probabilities, the model's (for GridRule::check)
  if (!model || n == 0) {
    order = reading_order(boxes);
  } else {
    // the boxes are the upright page's
    const bool across = page.rotation == 90 || page.rotation == 270;
    const int pw = across ? page.height : page.width, ph = across ? page.width : page.height;
    Tensor x = Tensor::empty(DType::kFloat32, {1, static_cast<int64_t>(n), kOrderFeatures});
    const std::vector<float> f = order_features(boxes, texts, pw, ph);
    std::copy(f.begin(), f.end(), x.data<float>().begin());
    std::vector<Tensor> y;
    OrderOutputs outs;
    if (!net::run_order_pairs(*model, f, static_cast<int>(n), outs)) {  // the native model's pairs where read
      y = model->run(one(std::move(x)));
      if (y.size() != 6) throw Error("the order model gives " + std::to_string(y.size()) + " outputs, not 6");
      auto at = [&](size_t i) { return std::span<const float>(y[i].data<float>()); };
      outs = OrderOutputs{static_cast<int>(n), at(0), at(1), at(2), at(3), at(4), at(5)};
    }
    PageOrder po = decode_order(outs, boxes, o.order);
    if (!po.fallback && o.blocks_by_geometry) blocks_by_geometry(po, boxes, texts);
    order = po.order;
    page.order = po.fallback ? "xy-cut" : "model";
    std::vector<int> pos(n);  // where each line goes
    for (size_t p = 0; p < n; ++p) pos[order[p]] = static_cast<int>(p);
    for (const OrderBlock& b : po.blocks) {
      OcrBlock ob;
      ob.label = block_label_name(b.label);
      ob.confidence = b.confidence;
      for (size_t i : b.lines) ob.lines.push_back(pos[i]);
      for (const TableCell& c : b.cells) {
        OcrCell cell{c.row, c.col, {}};
        for (size_t i : c.lines) cell.lines.push_back(pos[i]);
        ob.cells.push_back(std::move(cell));
      }
      page.blocks.push_back(std::move(ob));
      probs.push_back(b.probs);
    }
  }
  std::vector<OcrLine> ordered;
  for (size_t i : order) ordered.push_back(std::move(page.lines[i]));
  page.lines = std::move(ordered);
  // body text the model took for a table, by the model's cells (a table by geometry joins a cell's wrapped lines, so
  // its cells are no measure of that)
  text_tables_as_text(page, o.tables ? o.tables->max_cell_chars : TableRule{}.max_cell_chars);
  if (o.table_spans) table_spans(page);
  if (o.grid) tables_by_geometry(page, *o.grid, probs);  // the model's tables by geometry
  if (page.blocks.empty() && o.tables) find_tables(page, *o.tables);  // no model's blocks: tables from geometry
}

}  // namespace detail

Engine::Engine(const std::filesystem::path& set, EngineOptions options)
    : impl_(std::make_unique<Impl>(set, std::move(options))) {}

Engine::~Engine() = default;

int Engine::workers() const { return impl_->pool.size(); }

std::vector<OcrPage> Engine::ocr(std::span<const GrayView> pages) {
  std::vector<std::unique_ptr<Impl::Job>> jobs;
  for (const GrayView& p : pages) {
    if (!p.data || p.width <= 0 || p.height <= 0) throw Error("Engine::ocr: an empty page");
    jobs.push_back(std::make_unique<Impl::Job>());
    jobs.back()->page = p;
  }
  for (auto& j : jobs) {
    Impl::Job* job = j.get();
    impl_->pool.submit([this, job](int k) { impl_->start(*job, k); });
  }
  impl_->pool.wait();
  for (auto& j : jobs) {
    if (j->error) std::rethrow_exception(j->error);
  }
  std::vector<OcrPage> out;
  for (auto& j : jobs) out.push_back(std::move(j->out));
  return out;
}

size_t Engine::Impl::give(std::unique_ptr<Job> job) {
  job->streamed = true;
  const size_t cap = static_cast<size_t>(o.in_flight > 0 ? o.in_flight : 2 * pool.size());
  Job* j = job.get();
  {
    std::unique_lock lk(stream.m);
    stream.cv.wait(lk, [&] { return stream.submitted - stream.completed < cap; });
    stream.jobs.emplace(stream.submitted, std::move(job));
    ++stream.submitted;
  }
  pool.submit([this, j](int k) { start(*j, k); });
  return stream.submitted - 1;
}

size_t Engine::submit(const GrayView& page, std::shared_ptr<const void> keep) {
  if (!page.data || page.width <= 0 || page.height <= 0) throw Error("Engine::submit: an empty page");
  auto job = std::make_unique<Impl::Job>();
  job->page = page;
  job->keep = std::move(keep);
  return impl_->give(std::move(job));
}

size_t Engine::submit(GrayImage page) { return submit(std::move(page), PageTask{}); }

size_t Engine::submit(const GrayView& page, std::shared_ptr<const void> keep, PageTask task) {
  if (!page.data || page.width <= 0 || page.height <= 0) throw Error("Engine::submit: an empty page");
  auto job = std::make_unique<Impl::Job>();
  job->page = page;
  job->keep = std::move(keep);
  job->task = std::move(task);
  return impl_->give(std::move(job));
}

size_t Engine::submit_order(OcrPage page) {
  auto job = std::make_unique<Impl::Job>();
  job->out = std::move(page);
  job->order_only = true;
  return impl_->give(std::move(job));
}

size_t Engine::submit(GrayImage page, PageTask task) {
  if (page.pixels.empty() || page.width <= 0 || page.height <= 0) throw Error("Engine::submit: an empty page");
  auto job = std::make_unique<Impl::Job>();
  job->own = std::move(page);
  job->page = job->own.view();
  job->task = std::move(task);
  return impl_->give(std::move(job));
}

size_t Engine::submit(const std::filesystem::path& file) {
  if (file.empty()) throw Error("Engine::submit: no file");
  auto job = std::make_unique<Impl::Job>();
  job->file = file;
  return impl_->give(std::move(job));
}

size_t Engine::submit_encoded(std::span<const uint8_t> bytes, std::shared_ptr<const void> keep) {
  if (bytes.empty()) throw Error("Engine::submit_encoded: no bytes");
  auto job = std::make_unique<Impl::Job>();
  job->bytes = bytes;
  job->keep = std::move(keep);
  return impl_->give(std::move(job));
}

std::optional<OcrPage> Engine::next() {
  Impl::Stream& s = impl_->stream;
  std::unique_ptr<Impl::Job> job;
  {
    std::unique_lock lk(s.m);
    if (s.unordered) throw Error("Engine::next: this stream's pages are taken by next_finished");
    if (s.taken == s.submitted) return std::nullopt;
    s.cv.wait(lk, [&] { return s.jobs.at(s.taken)->complete; });
    auto it = s.jobs.find(s.taken);
    job = std::move(it->second);
    s.jobs.erase(it);
    ++s.taken;
  }
  if (job->error) std::rethrow_exception(job->error);
  return std::move(job->out);
}

std::optional<Engine::Finished> Engine::next_finished() {
  Impl::Stream& s = impl_->stream;
  std::unique_ptr<Impl::Job> job;
  Finished f;
  {
    std::unique_lock lk(s.m);
    s.unordered = true;
    if (s.taken == s.submitted) return std::nullopt;
    auto it = s.jobs.begin();
    s.cv.wait(lk, [&] {  // the pages not taken: at most in_flight being read, and those done
      for (it = s.jobs.begin(); it != s.jobs.end(); ++it) {
        if (it->second->complete) return true;
      }
      return false;
    });
    f.number = it->first;
    job = std::move(it->second);
    s.jobs.erase(it);
    ++s.taken;
  }
  f.error = job->error;
  f.unreadable = job->unreadable;
  if (!f.error) f.page = std::move(job->out);
  return f;
}

OcrPage Engine::ocr(const GrayView& page) { return std::move(ocr(std::span<const GrayView>(&page, 1))[0]); }

void Engine::order(std::span<OcrPage> pages) {
  for (OcrPage& p : pages) {
    OcrPage* page = &p;
    impl_->pool.submit([this, page](int k) { impl_->order_page(*page, k); });
  }
  impl_->pool.wait();
}

bool Engine::has_order_model() const { return !impl_->w.empty() && impl_->w[0].order != nullptr; }

const CropRule& Engine::crop() const { return impl_->o.crop; }

LineFinder::LineFinder(const std::filesystem::path& set, const EngineOptions& options) : o_(options) {
  const SetModel m = choose_set_model(set, "det", o_.backend, o_.precision);
  o_.det = detail::model_det_rule(m.file, o_.det);
  SessionOptions single;
  single.threads = 1;
  det_ = open_session(m.backend, m.file, single);  // the whole file: its maps, no head cut away
}

LineFinder::~LineFinder() = default;

std::vector<LineBox> LineFinder::find(const GrayView& page) {
  const OcrPage out = detect(page);
  std::vector<LineBox> boxes;
  boxes.reserve(out.lines.size());
  for (const OcrLine& l : out.lines) boxes.push_back(l.box);
  return boxes;
}

OcrPage LineFinder::detect(const GrayView& page) {
  if (!page.data || page.width <= 0 || page.height <= 0) throw Error("LineFinder::find: an empty page");
  const GrayImage small = detail::det_scale(page, o_.det_long_side, o_.det_area);
  const GrayView sv = small.view();
  const int dw = sv.width, dh = sv.height;
  Tensor input = Tensor::empty(DType::kFloat32, {1, 1, round_up(dh, 32), round_up(dw, 32)});
  ink_input(sv, dw, dh, round_up(dw, 32), round_up(dh, 32), input.data<float>().data());
  const detail::DetectRun run = [&](const Tensor& x) { return std::move(det_->run(std::span<const Tensor>(&x, 1))[0]); };
  const Tensor maps = run(input);
  const Shape& s = maps.shape();
  const Detection d = decode_det(maps.data<float>().data(), static_cast<int>(s[2]), static_cast<int>(s[3]), 1.0, o_.det);
  OcrPage out;
  out.width = page.width;
  out.height = page.height;
  detail::place_detection(d, page, dw, dh, o_, run, out);
  return out;
}

float Engine::turn_probability() const { return *impl_->o.turn_probability; }

}  // namespace carbon
