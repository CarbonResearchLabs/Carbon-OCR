// Reading order and layout (carbon/order.h): the order model's features, and the
// decoding of outputs made here: a chain, its repair, the XY-cut when unsure,
// blocks and their labels, a table's cells.

#include "carbon/order.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "carbon/engine.h"
#include "carbon/error.h"

namespace carbon {
namespace {

// The XY-cut as it was before it sorted once: both axes sorted again at every level, the boxes split by
// copying. The reference the single-sort cut must give the same order as.
void xy_cut_reference(std::vector<size_t> idx, const std::vector<LineBox>& b, std::vector<size_t>& out) {
  auto lo = [](const LineBox& x, int axis) { return axis ? x.y0 : x.x0; };
  auto hi = [](const LineBox& x, int axis) { return axis ? x.y1 : x.x1; };
  if (idx.size() <= 1) {
    out.insert(out.end(), idx.begin(), idx.end());
    return;
  }
  auto gap = [&](int axis) {
    std::sort(idx.begin(), idx.end(), [&](size_t p, size_t q) { return lo(b[p], axis) < lo(b[q], axis); });
    double end = hi(b[idx[0]], axis), best = 0, at = 0;
    for (size_t k = 1; k < idx.size(); ++k) {
      const double start = lo(b[idx[k]], axis);
      if (start > end && start - end > best) {
        best = start - end;
        at = (start + end) / 2;
      }
      end = std::max(end, hi(b[idx[k]], axis));
    }
    return std::pair{best, at};
  };
  const auto [gx, atx] = gap(0);
  const auto [gy, aty] = gap(1);
  if (gx > 0 || gy > 0) {
    const int axis = gx > gy ? 0 : 1;
    const double at = axis ? aty : atx;
    std::vector<size_t> before, after;
    for (size_t i : idx) (hi(b[i], axis) <= at ? before : after).push_back(i);
    xy_cut_reference(std::move(before), b, out);
    xy_cut_reference(std::move(after), b, out);
    return;
  }
  std::sort(idx.begin(), idx.end(), [&](size_t p, size_t q) {
    return b[p].y0 != b[q].y0 ? b[p].y0 < b[q].y0 : b[p].x0 < b[q].x0;
  });
  out.insert(out.end(), idx.begin(), idx.end());
}

// The XY-cut sorted once gives the order it gave before on pages of columns, tables, overlaps and scattered
// boxes (no two boxes at the same corner, where the old order was the sort's to choose); and a page of 3,000 evenly
// spaced lines, which cut one line off at each level, comes back top to bottom at once.
TEST(Order, TheXyCutSortedOnceIsTheXyCut) {
  std::mt19937 rng(7);
  for (int page = 0; page < 300; ++page) {
    std::uniform_int_distribution<int> lines(1, 120), kind(0, 2);
    const int n = lines(rng), k = kind(rng);
    std::vector<LineBox> boxes;
    std::uniform_real_distribution<double> u(0, 1);
    for (int i = 0; i < n; ++i) {
      double x0, y0, w, h;
      if (k == 0) {  // columns of lines
        const int col = static_cast<int>(u(rng) * 3);
        x0 = 50 + col * 330 + u(rng) * 20;
        y0 = 40 + u(rng) * 1200;
        w = 200 + u(rng) * 100;
        h = 12 + u(rng) * 10;
      } else if (k == 1) {  // a grid of cells
        x0 = 40 + static_cast<int>(u(rng) * 6) * 150 + u(rng) * 5;
        y0 = 40 + static_cast<int>(u(rng) * 30) * 40 + u(rng) * 5;
        w = 60 + u(rng) * 70;
        h = 15 + u(rng) * 10;
      } else {  // anywhere, overlapping
        x0 = u(rng) * 900;
        y0 = u(rng) * 1300;
        w = 10 + u(rng) * 400;
        h = 5 + u(rng) * 60;
      }
      boxes.push_back({x0, y0, x0 + w, y0 + h});
    }
    std::vector<size_t> want;
    std::vector<size_t> idx(boxes.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    xy_cut_reference(idx, boxes, want);
    ASSERT_EQ(reading_order(boxes), want) << "page " << page << " of kind " << k;
  }
  std::vector<LineBox> column;
  for (int i = 0; i < 3000; ++i) column.push_back({100, 10.0 + 20 * i, 900, 22.0 + 20 * i});
  const std::vector<size_t> order = reading_order(column);
  ASSERT_EQ(order.size(), column.size());
  for (size_t i = 0; i < order.size(); ++i) ASSERT_EQ(order[i], i);
}

// A box that ends before it starts (x1 < x0, as a text layer's out-of-order words once made one) past a gap: the gap
// parts nothing, so the part is read as a leaf, not cut again forever; every box comes back once.
TEST(Order, TheXyCutEndsWhereAGapPartsNothing) {
  std::vector<LineBox> boxes;
  for (int i = 0; i < 20; ++i) boxes.push_back({100, 10.0 + 30 * i, 900, 30.0 + 30 * i});
  boxes.push_back({2416.67, 609.8, 1317.75, 662.5});  // inverted, beyond a gutter at x 900 to 1317
  const std::vector<size_t> order = reading_order(boxes);
  ASSERT_EQ(order.size(), boxes.size());
  std::vector<size_t> sorted = order;
  std::sort(sorted.begin(), sorted.end());
  for (size_t i = 0; i < sorted.size(); ++i) EXPECT_EQ(sorted[i], i);
}

// Outputs for n lines, every logit 0 (the model sure of nothing).// Outputs for n lines, every logit 0 (the model sure of nothing).
struct Outputs {
  int n;
  std::vector<float> successor, same_block, row, col, cell, labels;
  explicit Outputs(int lines)
      : n(lines),
        successor(static_cast<size_t>(lines + 1) * (lines + 1), 0.0f),
        same_block(static_cast<size_t>(lines) * lines, 0.0f),
        row(same_block),
        col(same_block),
        cell(same_block),
        labels(static_cast<size_t>(lines) * kBlockLabels, 0.0f) {}
  // a chain the successor is sure of: start, the lines in `order`, end
  void chain(const std::vector<int>& order, float logit = 8.0f) {
    int from = 0;
    for (int i : order) {
      successor[static_cast<size_t>(from) * (n + 1) + i + 1] = logit;
      from = i + 1;
    }
    successor[static_cast<size_t>(from) * (n + 1)] = logit;
  }
  void pair(std::vector<float>& m, int a, int b, float v) {
    m[static_cast<size_t>(a) * n + b] = v;
    m[static_cast<size_t>(b) * n + a] = v;
  }
  void label(int line, const char* name) { labels[static_cast<size_t>(line) * kBlockLabels + block_label(name)] = 8; }
  OrderOutputs view() const { return {n, successor, same_block, row, col, cell, labels}; }
};

TEST(Order, Features) {
  const std::vector<LineBox> boxes = {{100, 50, 500, 70}, {100, 80, 300, 100}, {100, 110, 400, 150}};
  const std::vector<std::string> texts = {"• Item one", "Results 2024 12", "ends with a hyphen-"};
  const std::vector<float> f = order_features(boxes, texts, 1000, 2000);
  ASSERT_EQ(f.size(), 3u * kOrderFeatures);
  EXPECT_FLOAT_EQ(f[0], 0.1f);   // x0 / W
  EXPECT_FLOAT_EQ(f[1], 0.025f); // y0 / H
  EXPECT_FLOAT_EQ(f[4], 0.3f);   // centre x
  EXPECT_FLOAT_EQ(f[6], 0.4f);   // width
  EXPECT_NEAR(f[7], 0.0f, 1e-6);  // the median height: 20
  EXPECT_NEAR(f[2 * kOrderFeatures + 7], std::log(2.0f), 1e-6);
  EXPECT_NEAR(f[8], std::log(20.0f), 1e-5);  // 400 / 20
  EXPECT_FLOAT_EQ(f[9], 0.01f);  // 20 / 2000
  EXPECT_NEAR(f[10], std::log1p(8.0f), 1e-6);  // "•Itemone": 8 characters, spaces aside
  EXPECT_EQ(f[12], 1.0f);  // a bullet
  EXPECT_EQ(f[15], 0.0f);  // "•" is no capital
  EXPECT_NEAR(f[kOrderFeatures + 11], 6.0f / 13, 1e-6);  // digits
  EXPECT_EQ(f[kOrderFeatures + 12], 0.0f);
  EXPECT_EQ(f[kOrderFeatures + 15], 1.0f);
  EXPECT_EQ(f[2 * kOrderFeatures + 13], 1.0f);  // the hyphen
  EXPECT_EQ(f[2 * kOrderFeatures + 14], 0.0f);
  for (const char* marker : {"1. First", "(iv) Fourth", "a) one", "– dash", "12) twelve"}) {
    EXPECT_EQ(order_features(std::vector<LineBox>{{0, 0, 10, 10}}, std::vector<std::string>{marker}, 10, 10)[12], 1.0f)
        << marker;
  }
  for (const char* plain : {"1999 was", "Mr. Smith", "(see below)", "e.g. this"}) {
    EXPECT_EQ(order_features(std::vector<LineBox>{{0, 0, 10, 10}}, std::vector<std::string>{plain}, 10, 10)[12], 0.0f)
        << plain;
  }
  for (const char* end : {"The end.", "Really?”", "He said (so).", "完。"}) {
    EXPECT_EQ(order_features(std::vector<LineBox>{{0, 0, 10, 10}}, std::vector<std::string>{end}, 10, 10)[14], 1.0f)
        << end;
  }
  EXPECT_EQ(order_features(std::vector<LineBox>{{0, 0, 10, 10}}, std::vector<std::string>{"Жuk"}, 10, 10)[15], 1.0f);
  EXPECT_THROW(order_features(boxes, std::vector<std::string>{"one"}, 10, 10), Error);
  EXPECT_TRUE(order_features({}, {}, 10, 10).empty());
}

// The decoding as it was before cluster kept each group's best partner (it scanned every pair a merge, O(m^3) a
// table) and a row's log was taken once, kept as the reference: the same order, blocks, labels and cells.
namespace before {

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<std::vector<size_t>> cluster(const std::vector<size_t>& items, std::span<const float> logits, size_t n,
                                         float join) {
  const size_t m = items.size();
  std::vector<std::vector<size_t>> g;
  for (size_t i : items) g.push_back({i});
  std::vector<double> s(m * m, 0.0);  // the summed probabilities between two groups' members
  for (size_t a = 0; a < m; ++a) {
    for (size_t b = 0; b < m; ++b) {
      if (a == b) continue;
      s[a * m + b] = (sigmoid(logits[items[a] * n + items[b]]) + sigmoid(logits[items[b] * n + items[a]])) / 2;
    }
  }
  std::vector<bool> alive(m, true);
  for (;;) {
    double best = join;
    size_t ba = m, bb = m;
    for (size_t a = 0; a < m; ++a) {
      for (size_t b = a + 1; alive[a] && b < m; ++b) {
        if (!alive[b]) continue;
        const double mean = s[a * m + b] / static_cast<double>(g[a].size() * g[b].size());
        if (mean >= best) {
          best = mean;
          ba = a;
          bb = b;
        }
      }
    }
    if (ba == m) break;
    for (size_t c = 0; c < m; ++c) {
      if (!alive[c] || c == ba || c == bb) continue;
      s[ba * m + c] += s[bb * m + c];
      s[c * m + ba] = s[ba * m + c];
    }
    g[ba].insert(g[ba].end(), g[bb].begin(), g[bb].end());
    alive[bb] = false;
  }
  std::vector<std::vector<size_t>> out;
  for (size_t a = 0; a < m; ++a) {
    if (alive[a]) out.push_back(std::move(g[a]));
  }
  return out;
}

PageOrder decode_order(const OrderOutputs& out, std::span<const LineBox> boxes, const OrderRule& rule) {
  const int n = out.n;
  const size_t N = static_cast<size_t>(n), T = N + 1;
  if (boxes.size() != N || out.successor.size() != T * T || out.same_block.size() != N * N ||
      out.table_row.size() != N * N || out.table_col.size() != N * N || out.table_cell.size() != N * N ||
      out.labels.size() != N * kBlockLabels) {
    throw Error("decode_order: outputs not the size of " + std::to_string(n) + " lines");
  }
  PageOrder po;
  if (n == 0) {
    po.sure = 1;
    return po;
  }
  // log probabilities of the successor, each row a softmax over the other tokens (column 0 the end)
  std::vector<double> lp(T * T, -1e30);
  for (size_t i = 0; i < T; ++i) {
    double m = -1e30;
    for (size_t j = 0; j < T; ++j) {
      if (j != i) m = std::max(m, static_cast<double>(out.successor[i * T + j]));
    }
    double z = 0;
    for (size_t j = 0; j < T; ++j) {
      if (j != i) z += std::exp(out.successor[i * T + j] - m);
    }
    for (size_t j = 0; j < T; ++j) {
      if (j != i) lp[i * T + j] = out.successor[i * T + j] - m - std::log(z);
    }
  }
  // the chain, as tokens: start, then lines (token = line + 1), then the end (0)
  std::vector<size_t> chain = {0};
  std::vector<bool> used(T, false);
  for (int k = 0; k < n; ++k) {
    const size_t cur = chain.back();
    size_t best = 0;
    double bv = -1e300;
    for (size_t j = 1; j < T; ++j) {
      if (!used[j] && lp[cur * T + j] > bv) {
        bv = lp[cur * T + j];
        best = j;
      }
    }
    used[best] = true;
    chain.push_back(best);
  }
  chain.push_back(0);
  // repair: move one line to where the chain's log probability rises most, while it does
  for (int sweep = 0; sweep < rule.sweeps; ++sweep) {
    bool moved = false;
    for (size_t p = 1; p + 1 < chain.size(); ++p) {
      const size_t x = chain[p], a = chain[p - 1], b = chain[p + 1];
      const double out_gain = lp[a * T + b] - lp[a * T + x] - lp[x * T + b];
      double best = 1e-9;
      size_t to = 0;
      for (size_t q = 0; q + 1 < chain.size(); ++q) {  // between chain[q] and chain[q + 1], x taken out
        if (q == p - 1 || q == p) continue;
        const size_t c = chain[q], d = chain[q + 1];
        const double gain = out_gain + lp[c * T + x] + lp[x * T + d] - lp[c * T + d];
        if (gain > best) {
          best = gain;
          to = q + 1;
        }
      }
      if (to) {
        chain.erase(chain.begin() + static_cast<int64_t>(p));
        chain.insert(chain.begin() + static_cast<int64_t>(to > p ? to - 1 : to), x);
        moved = true;
      }
    }
    if (!moved) break;
  }
  double sum = 0;
  for (size_t k = 0; k + 1 < chain.size(); ++k) sum += std::exp(lp[chain[k] * T + chain[k + 1]]);
  po.sure = static_cast<float>(sum / static_cast<double>(chain.size() - 1));
  if (po.sure < rule.min_sure) {
    po.fallback = true;
    po.order = reading_order(boxes);
  } else {
    for (size_t k = 1; k + 1 < chain.size(); ++k) po.order.push_back(chain[k] - 1);
  }
  // blocks: runs of the order whose neighbours share a block
  for (size_t k = 0; k < N; ++k) {
    const size_t i = po.order[k];
    if (k == 0 || sigmoid(out.same_block[po.order[k - 1] * N + i]) < rule.join) po.blocks.emplace_back();
    po.blocks.back().lines.push_back(i);
  }
  for (OrderBlock& b : po.blocks) {
    std::vector<double> mean(kBlockLabels, 0.0);
    for (size_t i : b.lines) {
      const float* z = &out.labels[i * kBlockLabels];
      const float m = *std::max_element(z, z + kBlockLabels);
      double s = 0;
      for (int c = 0; c < kBlockLabels; ++c) s += std::exp(z[c] - m);
      for (int c = 0; c < kBlockLabels; ++c) mean[c] += std::exp(z[c] - m) / s / static_cast<double>(b.lines.size());
    }
    b.label = static_cast<int>(std::max_element(mean.begin(), mean.end()) - mean.begin());
    b.confidence = static_cast<float>(mean[b.label]);
    if (b.label != block_label("Table")) continue;
    // cells, then rows and columns of cells
    std::vector<std::vector<size_t>> cells = cluster(b.lines, out.table_cell, N, rule.join);
    for (auto& c : cells) {  // a cell's lines in reading order
      std::sort(c.begin(), c.end(), [&](size_t x, size_t y) {
        return std::find(b.lines.begin(), b.lines.end(), x) < std::find(b.lines.begin(), b.lines.end(), y);
      });
    }
    std::vector<size_t> heads(cells.size());  // a cell stands for its lines by its first
    for (size_t c = 0; c < cells.size(); ++c) heads[c] = cells[c].front();
    auto groups = [&](std::span<const float> logits, bool rows) {
      std::vector<std::vector<size_t>> g = cluster(heads, logits, N, rule.join);
      auto at = [&](const std::vector<size_t>& v) {  // the group's mean centre across it
        double s = 0;
        for (size_t i : v) s += rows ? boxes[i].y0 + boxes[i].y1 : boxes[i].x0 + boxes[i].x1;
        return s / static_cast<double>(v.size());
      };
      std::sort(g.begin(), g.end(), [&](const auto& x, const auto& y) { return at(x) < at(y); });
      std::vector<int> of(N, 0);
      for (size_t k = 0; k < g.size(); ++k) {
        for (size_t i : g[k]) of[i] = static_cast<int>(k);
      }
      return of;
    };
    const std::vector<int> row = groups(out.table_row, true), col = groups(out.table_col, false);
    for (auto& c : cells) b.cells.push_back({row[c.front()], col[c.front()], std::move(c)});
    std::sort(b.cells.begin(), b.cells.end(),
              [](const TableCell& x, const TableCell& y) { return x.row != y.row ? x.row < y.row : x.col < y.col; });
  }
  return po;
}

}  // namespace before

// Two columns of two lines; the model reads them across, which the XY-cut would not.
TEST(Order, DecodesTheChainItIsSureOf) {
  const std::vector<LineBox> boxes = {{0, 0, 90, 10}, {0, 20, 90, 30}, {110, 0, 200, 10}, {110, 20, 200, 30}};
  Outputs o(4);
  o.chain({0, 2, 1, 3});
  const PageOrder p = decode_order(o.view(), boxes);
  EXPECT_FALSE(p.fallback);
  EXPECT_GT(p.sure, 0.99f);
  EXPECT_EQ(p.order, (std::vector<size_t>{0, 2, 1, 3}));
}

// Greedy goes wrong at the start (line 1 a little likelier than line 0), and the
// repair moves line 0 back to the front.
TEST(Order, RepairsTheGreedyChain) {
  const std::vector<LineBox> boxes = {{0, 0, 90, 10}, {0, 20, 90, 30}, {0, 40, 90, 50}};
  Outputs o(3);
  auto s = [&](int from, int to, float v) { o.successor[static_cast<size_t>(from) * 4 + to] = v; };
  s(0, 2, 3.0f);  // start -> line 1
  s(0, 1, 2.9f);  // start -> line 0
  s(1, 2, 8.0f);  // 0 -> 1
  s(2, 3, 8.0f);  // 1 -> 2
  s(3, 0, 8.0f);  // 2 -> end
  OrderRule rule;
  rule.min_sure = 0;
  rule.sweeps = 0;
  EXPECT_EQ(decode_order(o.view(), boxes, rule).order, (std::vector<size_t>{1, 2, 0})) << "greedy alone";
  rule.sweeps = 4;
  EXPECT_EQ(decode_order(o.view(), boxes, rule).order, (std::vector<size_t>{0, 1, 2}));
}

TEST(Order, FallsBackToTheXyCut) {
  const std::vector<LineBox> boxes = {{110, 0, 200, 10}, {0, 20, 90, 30}, {0, 0, 90, 10}, {110, 20, 200, 30}};
  Outputs o(4);  // sure of nothing
  const PageOrder p = decode_order(o.view(), boxes);
  EXPECT_TRUE(p.fallback);
  EXPECT_LT(p.sure, 0.5f);
  EXPECT_EQ(p.order, reading_order(boxes));
  EXPECT_EQ(p.order, (std::vector<size_t>{2, 1, 0, 3}));  // the left column, then the right
}

TEST(Order, BlocksAndTheirLabels) {
  const std::vector<LineBox> boxes = {{0, 0, 90, 10}, {0, 20, 90, 30}, {0, 40, 90, 50}, {0, 60, 90, 70}};
  Outputs o(4);
  o.chain({0, 1, 2, 3});
  o.pair(o.same_block, 0, 1, -6);  // a heading, then a paragraph of three lines
  o.pair(o.same_block, 1, 2, 6);
  o.pair(o.same_block, 2, 3, 6);
  o.label(0, "Section-Header");
  for (int i : {1, 2, 3}) o.label(i, "Text");
  o.labels[2 * kBlockLabels + block_label("Text")] = 1;  // one line less sure
  const PageOrder p = decode_order(o.view(), boxes);
  ASSERT_EQ(p.blocks.size(), 2u);
  EXPECT_STREQ(block_label_name(p.blocks[0].label), "Section-Header");
  EXPECT_EQ(p.blocks[0].lines, (std::vector<size_t>{0}));
  EXPECT_STREQ(block_label_name(p.blocks[1].label), "Text");
  EXPECT_EQ(p.blocks[1].lines, (std::vector<size_t>{1, 2, 3}));
  EXPECT_GT(p.blocks[0].confidence, 0.99f);
  EXPECT_LT(p.blocks[1].confidence, 0.99f);
  EXPECT_GT(p.blocks[1].confidence, 0.6f);
  EXPECT_TRUE(p.blocks[1].cells.empty());
  EXPECT_EQ(block_label("Nothing"), -1);
  EXPECT_STREQ(block_label_name(99), "Other");
}

// Blocks first: the chain reads two columns across, line by line, so its runs are four blocks of one line; the
// same-block head's clusters are the two columns, each in the chain's order, the first line's block first.
TEST(Order, BlocksFirstFromTheSameBlockHead) {
  const std::vector<LineBox> boxes = {{0, 0, 90, 10}, {0, 20, 90, 30}, {110, 0, 200, 10}, {110, 20, 200, 30}};
  Outputs o(4);
  o.chain({0, 2, 1, 3});
  o.pair(o.same_block, 0, 1, 6);
  o.pair(o.same_block, 2, 3, 6);
  o.pair(o.same_block, 0, 2, -6);
  o.pair(o.same_block, 1, 3, -6);
  o.pair(o.same_block, 0, 3, -6);
  o.pair(o.same_block, 1, 2, -6);
  const PageOrder runs = decode_order(o.view(), boxes);
  EXPECT_EQ(runs.blocks.size(), 4u);
  OrderRule rule;
  rule.blocks_first = true;
  const PageOrder p = decode_order(o.view(), boxes, rule);
  ASSERT_EQ(p.blocks.size(), 2u);
  EXPECT_EQ(p.blocks[0].lines, (std::vector<size_t>{0, 1}));
  EXPECT_EQ(p.blocks[1].lines, (std::vector<size_t>{2, 3}));
  EXPECT_EQ(p.order, (std::vector<size_t>{0, 1, 2, 3}));
  rule.blocks_first_most = 3;  // a page of more lines: the runs
  EXPECT_EQ(decode_order(o.view(), boxes, rule).blocks.size(), 4u);
}

// A 2 x 3 table, one cell of two lines; rows and columns numbered by place.
TEST(Order, ATablesCells) {
  //   [0]      [1]    [2]
  //   [3 + 4]  [5]    [6]
  const std::vector<LineBox> boxes = {{0, 0, 50, 10},  {100, 0, 150, 10}, {200, 0, 250, 10}, {0, 20, 50, 30},
                                      {0, 32, 50, 42}, {100, 20, 150, 30}, {200, 20, 250, 30}};
  Outputs o(7);
  o.chain({0, 1, 2, 3, 4, 5, 6});
  for (int a = 0; a < 7; ++a) {
    o.label(a, "Table");
    for (int b = a + 1; b < 7; ++b) {
      o.pair(o.same_block, a, b, 6);
      o.pair(o.cell, a, b, -6);
      const bool top_a = a < 3, top_b = b < 3;
      o.pair(o.row, a, b, top_a == top_b ? 6.0f : -6.0f);
      const int ca = a < 3 ? a : a == 3 || a == 4 ? 0 : a - 4, cb = b < 3 ? b : b == 3 || b == 4 ? 0 : b - 4;
      o.pair(o.col, a, b, ca == cb ? 6.0f : -6.0f);
    }
  }
  o.pair(o.cell, 3, 4, 6);
  const PageOrder p = decode_order(o.view(), boxes);
  ASSERT_EQ(p.blocks.size(), 1u);
  EXPECT_STREQ(block_label_name(p.blocks[0].label), "Table");
  const auto& cells = p.blocks[0].cells;
  ASSERT_EQ(cells.size(), 6u);
  const int want[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}};
  for (int c = 0; c < 6; ++c) {
    EXPECT_EQ(cells[c].row, want[c][0]) << c;
    EXPECT_EQ(cells[c].col, want[c][1]) << c;
  }
  EXPECT_EQ(cells[3].lines, (std::vector<size_t>{3, 4}));
  EXPECT_EQ(cells[5].lines, (std::vector<size_t>{6}));
}

// Dense pages and tables, their logits on a coarse grid or a pair's alike, so means tie often: the decoding gives what it gave before,
// to the bit (the chain's sureness, the labels' confidences) and the cells' rows and columns.
TEST(Order, DensePagesAndTablesAsBefore) {
  std::mt19937 rng(13);
  std::uniform_int_distribution<int> grid(-4, 4), pick(0, 99);
  for (const int n : {1, 2, 3, 7, 40, 160}) {
    for (int trial = 0; trial < 4; ++trial) {
      std::vector<LineBox> boxes;
      for (int i = 0; i < n; ++i) {
        const double x = 100.0 * (i % 4), y = 12.0 * (i / 4);
        boxes.push_back({x, y, x + 80, y + 10});
      }
      Outputs o(n);
      std::vector<int> order(n);
      for (int i = 0; i < n; ++i) order[i] = i;
      std::shuffle(order.begin(), order.end(), rng);
      for (auto& v : o.successor) v = 1.5f * static_cast<float>(grid(rng));
      if (trial % 2 == 0) o.chain(order, 9.0f);  // sure, and the repair has a chain to mend
      for (int a = 0; a < n; ++a) {
        o.label(a, trial == 3 && a % 5 == 0 ? "Text" : "Table");
        for (int b = 0; b < n; ++b) {
          if (a == b) continue;
          const size_t k = static_cast<size_t>(a) * n + b;
          o.same_block[k] = pick(rng) < 90 ? 6.0f : -6.0f;
          o.cell[k] = 2.0f * static_cast<float>(grid(rng));
          o.row[k] = 2.0f * static_cast<float>(grid(rng));
          o.col[k] = static_cast<float>(grid(rng) / 2);
        }
        for (int b = a + 1; trial == 1 && b < n; ++b) {  // a pair's two logits alike and +-6: means tie exactly
          o.pair(o.cell, a, b, pick(rng) < 30 ? 6.0f : -6.0f);
          o.pair(o.row, a, b, pick(rng) < 50 ? 6.0f : -6.0f);
          o.pair(o.col, a, b, pick(rng) < 50 ? 6.0f : -6.0f);
        }
      }
      for (const float join : {0.5f, 0.3f}) {
        OrderRule rule;
        rule.join = join;
        const PageOrder want = before::decode_order(o.view(), boxes, rule);
        const PageOrder got = decode_order(o.view(), boxes, rule);
        SCOPED_TRACE("n " + std::to_string(n) + " trial " + std::to_string(trial));
        ASSERT_EQ(got.order, want.order);
        EXPECT_EQ(got.fallback, want.fallback);
        EXPECT_EQ(std::memcmp(&got.sure, &want.sure, sizeof(float)), 0);
        ASSERT_EQ(got.blocks.size(), want.blocks.size());
        for (size_t k = 0; k < got.blocks.size(); ++k) {
          const OrderBlock &g = got.blocks[k], &w = want.blocks[k];
          EXPECT_EQ(g.label, w.label);
          EXPECT_EQ(std::memcmp(&g.confidence, &w.confidence, sizeof(float)), 0);
          EXPECT_EQ(g.lines, w.lines);
          ASSERT_EQ(g.cells.size(), w.cells.size());
          for (size_t c = 0; c < g.cells.size(); ++c) {
            EXPECT_EQ(g.cells[c].row, w.cells[c].row);
            EXPECT_EQ(g.cells[c].col, w.cells[c].col);
            EXPECT_EQ(g.cells[c].lines, w.cells[c].lines);
          }
        }
      }
    }
  }
}

// A line of words at x0..x1 (h 20 px), each word's confidence its index's tenth.
OcrLine words_line(const std::vector<std::pair<double, double>>& spans) {
  OcrLine l;
  for (size_t i = 0; i < spans.size(); ++i) {
    l.words.push_back({{spans[i].first, 100, spans[i].second, 120}, std::string(1, static_cast<char>('a' + i)),
                       0.1f * static_cast<float>(i + 1)});
    l.text += (i ? " " : "") + l.words.back().text;
  }
  l.box = {spans.front().first, 100, spans.back().second, 120};
  l.confidence = 0.5f;
  l.det_score = 0.9f;
  return l;
}

// Split at a column gutter and between a table row's cells; loose justified text,
// and a line without words, kept whole.
TEST(Split, LinesAtWideGaps) {
  // word spaces of 5 px (0.25 h), then a gutter of 40 (2 h)
  const std::vector<OcrLine> gutter = split_lines({words_line({{0, 30}, {35, 60}, {100, 140}})});
  ASSERT_EQ(gutter.size(), 2u);
  EXPECT_EQ(gutter[0].text, "a b");
  EXPECT_EQ(gutter[1].text, "c");
  EXPECT_EQ(gutter[0].box.x1, 60);
  EXPECT_EQ(gutter[1].box.x0, 100);
  EXPECT_EQ(gutter[1].box.y0, 100);
  EXPECT_EQ(gutter[1].words.size(), 1u);
  EXPECT_NEAR(gutter[0].confidence, 0.15f, 1e-6);  // its words', by characters
  EXPECT_EQ(gutter[1].det_score, 0.9f);
  // justified loosely: every gap 11 px (0.55 h), under min_gap: its own spaces
  EXPECT_EQ(split_lines({words_line({{0, 30}, {41, 70}, {81, 120}, {131, 160}})}).size(), 1u);
  // ... and a gap of 1.2 h among them, twice its spaces: not enough
  EXPECT_EQ(split_lines({words_line({{0, 30}, {41, 70}, {94, 120}})}).size(), 1u);
  // a table row: one word a cell, every gap 14 px (0.7 h): no spaces, so 0.25 h each
  EXPECT_EQ(split_lines({words_line({{0, 30}, {44, 70}, {84, 120}})}).size(), 3u);
  // a gap of 1.5 h splits whatever the spaces
  EXPECT_EQ(split_lines({words_line({{0, 30}, {41, 70}, {100, 130}})}).size(), 2u);
  // a list's bullet first, its item 2 h after it: one line (SplitRule::marker), as a letter there would not be
  {
    OcrLine item = words_line({{0, 10}, {50, 80}, {85, 120}});
    item.words[0].text = "•";
    EXPECT_EQ(split_lines({item}).size(), 1u);
    item.words[0].text = "x";
    EXPECT_EQ(split_lines({item}).size(), 2u);
    item.words[0].text = "-";  // a dash can be an empty cell's: not held
    EXPECT_EQ(split_lines({item}).size(), 2u);
    item.words[0].text = "•";
    SplitRule off;
    off.marker = 0;
    EXPECT_EQ(split_lines({item}, off).size(), 2u);
    OcrLine far = words_line({{0, 10}, {70, 100}, {105, 130}});  // 3 h: past the marker's reach
    far.words[0].text = "•";
    EXPECT_EQ(split_lines({far}).size(), 2u);
  }
  // words out of order (a text layer's): each piece's box spans its words, never x1 < x0
  OcrLine back = words_line({{0, 30}, {35, 60}, {100, 140}});
  std::swap(back.words[0].box, back.words[1].box);
  for (const OcrLine& p : split_lines({back})) EXPECT_LE(p.box.x0, p.box.x1) << p.text;  // a gap of 1.5 h splits whatever the spaces
  EXPECT_EQ(split_lines({words_line({{0, 30}, {41, 70}, {100, 130}})}).size(), 2u);
  OcrLine bare;
  bare.box = {0, 0, 500, 20};
  bare.text = "no words";
  const std::vector<OcrLine> kept = split_lines({bare});
  ASSERT_EQ(kept.size(), 1u);
  EXPECT_EQ(kept[0].text, "no words");
}

OcrLine at(double x0, double y0, double x1, const char* text) {
  OcrLine l;
  l.box = {x0, y0, x1, y0 + 20};
  l.text = text;
  return l;
}

// A 3 x 3 table between two paragraphs, its lines in the XY-cut's order (column by
// column): found, read row by row, its cells numbered; the paragraphs Text blocks.
TEST(Tables, FromGeometry) {
  OcrPage p;
  p.width = 600;
  p.height = 300;
  p.lines = {at(50, 20, 550, "A paragraph above the table, long enough to be one."),
             at(50, 60, 120, "Name"), at(50, 90, 110, "Ann"), at(50, 120, 110, "Bob"),
             at(200, 60, 240, "Age"), at(200, 90, 225, "31"), at(200, 120, 215, "4"),
             at(350, 60, 400, "City"), at(350, 90, 410, "Oslo"), at(350, 120, 405, "Rome"),
             at(50, 200, 300, "After the table.")};
  ASSERT_EQ(find_tables(p), 1);
  ASSERT_EQ(p.blocks.size(), 3u);
  EXPECT_EQ(p.blocks[0].label, "Text");
  EXPECT_EQ(p.blocks[0].lines, std::vector<int>{0});
  const OcrBlock& t = p.blocks[1];
  EXPECT_EQ(t.label, "Table");
  EXPECT_EQ(t.confidence, 0.0f) << "no model's";
  ASSERT_EQ(t.cells.size(), 9u);
  std::vector<std::string> read;
  for (int i : t.lines) read.push_back(p.lines[static_cast<size_t>(i)].text);
  EXPECT_EQ(read, (std::vector<std::string>{"Name", "Age", "City", "Ann", "31", "Oslo", "Bob", "4", "Rome"}));
  EXPECT_EQ(t.cells[4].row, 1);
  EXPECT_EQ(t.cells[4].col, 1);
  EXPECT_EQ(p.lines[static_cast<size_t>(t.cells[4].lines[0])].text, "31");
  EXPECT_EQ(p.blocks[2].lines, std::vector<int>{10});
  EXPECT_EQ(find_tables(p), 0) << "a page with blocks is left as it is";
}

// Two columns of body text line up as rows of two, but their lines are long: no table.
TEST(Tables, NotColumnsOfText) {
  OcrPage p;
  p.width = 600;
  p.height = 400;
  for (int r = 0; r < 6; ++r) {
    p.lines.push_back(at(40, 40 + 25.0 * r, 280, "the left column's body text, a long line of it"));
    p.lines.push_back(at(320, 40 + 25.0 * r, 560, "and the right column's, as long as the left's"));
  }
  const std::vector<OcrLine> before = p.lines;
  EXPECT_EQ(find_tables(p), 0);
  EXPECT_TRUE(p.blocks.empty());
  EXPECT_EQ(p.lines.size(), before.size());
  OcrPage one;  // a single row of cells is no table
  one.lines = {at(0, 0, 40, "a"), at(100, 0, 140, "b"), at(200, 0, 240, "c"), at(0, 200, 400, "text")};
  EXPECT_EQ(find_tables(one), 0);
}

TEST(Order, OutputsMustFitTheLines) {
  Outputs o(3);
  const std::vector<LineBox> two = {{0, 0, 1, 1}, {0, 2, 1, 3}};
  EXPECT_THROW(decode_order(o.view(), two), Error);
  const PageOrder none = decode_order(Outputs(0).view(), {});
  EXPECT_TRUE(none.order.empty());
  EXPECT_TRUE(none.blocks.empty());
}

// A line's thumbnail is its box with the crop rule's padding resampled to 12 rows: a short line at its own
// width (paper past it), a long one squeezed to 48; never flipped where light on dark; a box with no area all paper.
TEST(Order, LineThumbnailsAreTheCropRulesRegionsAtTwelveRows) {
  GrayImage page;
  page.width = 600;
  page.height = 200;
  page.pixels.assign(static_cast<size_t>(page.width) * page.height, 255);
  for (int y = 0; y < page.height; ++y) {
    for (int x = 0; x < page.width; ++x) {
      uint8_t& v = page.pixels[static_cast<size_t>(y) * page.width + x];
      if (y >= 22 && y < 38 && x >= 22 && x < 60 && (x / 3) % 2 == 0) v = 0;    // a short dark word
      if (y >= 80 && y < 100 && x >= 20 && x < 580) v = (x / 5) % 3 ? 40 : 230;  // a long light-on-dark band
    }
  }
  const std::vector<LineBox> boxes = {{20, 20, 62, 40}, {20, 80, 580, 100}, {30, 150, 30, 160}};
  std::vector<uint8_t> got(boxes.size() * kThumbHeight * kThumbWidth);
  line_thumbnails(page.view(), boxes, got.data());
  CropRule r;
  r.height = kThumbHeight;
  r.width_step = 1;
  for (size_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    const CropRegion c = crop_region(boxes[i], r);
    const int tw = std::min(c.width, kThumbWidth);
    EXPECT_EQ(c.width < kThumbWidth, i == 0) << "the word fits, the band is squeezed";
    std::vector<uint8_t> want(kThumbHeight * kThumbWidth, 255);
    resample_gray(page.view(), c.x0, c.y0, c.x1, c.y1, tw, kThumbHeight, want.data(), kThumbWidth);
    const uint8_t* g = got.data() + i * kThumbHeight * kThumbWidth;
    EXPECT_TRUE(std::equal(want.begin(), want.end(), g));
    for (int y = 0; y < kThumbHeight; ++y) {
      for (int x = tw; x < kThumbWidth; ++x) EXPECT_EQ(g[y * kThumbWidth + x], 255) << "paper past the line";
    }
  }
  // the band stays dark: its middle row's mean far below the paper's
  const uint8_t* band = got.data() + kThumbHeight * kThumbWidth + (kThumbHeight / 2) * kThumbWidth;
  double mean = 0;
  for (int x = 0; x < kThumbWidth; ++x) mean += band[x];
  EXPECT_LT(mean / kThumbWidth, 150);
  const uint8_t* empty = got.data() + 2 * kThumbHeight * kThumbWidth;
  EXPECT_TRUE(std::all_of(empty, empty + kThumbHeight * kThumbWidth, [](uint8_t v) { return v == 255; }));
}

}  // namespace
}  // namespace carbon
