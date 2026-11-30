// PDF documents through PDFium (carbon/pdf.h), on tests/data/text.pdf
// (tools/make_test_pdfs.py): "Hello PDF" and a black bar on a 300 x 150 pt page,
// and the same page shown turned a quarter (/Rotate 90).

#include "carbon/pdf.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "carbon/error.h"
#include "carbon/output.h"
#include "carbon/textlayer.h"

namespace carbon {
namespace {

std::filesystem::path data(const char* name) { return std::filesystem::path(CARBON_TEST_DATA) / name; }

// The darkest pixel inside a box.
int darkest(const GrayImage& img, float x0, float y0, float x1, float y1) {
  int lo = 255;
  for (int y = std::max(0, static_cast<int>(y0)); y < std::min(img.height, static_cast<int>(std::ceil(y1))); ++y) {
    for (int x = std::max(0, static_cast<int>(x0)); x < std::min(img.width, static_cast<int>(std::ceil(x1))); ++x) {
      lo = std::min<int>(lo, img.pixels[static_cast<size_t>(y) * img.width + x]);
    }
  }
  return lo;
}

TEST(Pdf, ReadsPagesAsShown) {
  PdfDocument doc(data("text.pdf"));
  ASSERT_EQ(doc.pages(), 2);
  EXPECT_DOUBLE_EQ(doc.page_size(0).width, 300);
  EXPECT_DOUBLE_EQ(doc.page_size(0).height, 150);
  EXPECT_DOUBLE_EQ(doc.page_size(1).width, 150);  // turned a quarter
  EXPECT_DOUBLE_EQ(doc.page_size(1).height, 300);
  const GrayImage img = doc.render(0, 2.0);
  ASSERT_EQ(img.width, 600);
  ASSERT_EQ(img.height, 300);
  EXPECT_EQ(darkest(img, 0, 0, 30, 30), 255) << "paper is white";
  // the bar: x 200..260, y 100..130 in PDF space (origin at the bottom) is
  // x 400..520, y 40..100 in pixels at 2 px a point
  EXPECT_LT(darkest(img, 410, 50, 510, 90), 10);
  EXPECT_EQ(img.pixels[static_cast<size_t>(70) * img.width + 460], 0);
  const GrayImage turned = doc.render(1, 2.0);
  ASSERT_EQ(turned.width, 300);
  ASSERT_EQ(turned.height, 600);
  // turned clockwise: the upright page's pixel (X, Y) shows at (150 - Y, X) points, and
  // the upright page's (X, Y) is PDF (x, 150 - y), so PDF (x, y) shows at (y, x): the bar
  // is x 100..130, y 200..260 points, x 200..260, y 400..520 pixels
  EXPECT_EQ(turned.pixels[static_cast<size_t>(460) * turned.width + 230], 0);
  EXPECT_EQ(turned.pixels[static_cast<size_t>(460) * turned.width + 70], 255);
  EXPECT_TRUE(doc.pictures(0, 2.0).empty()) << "the bar is a path, not a picture";
}

TEST(Pdf, ReadsTheTextLayerOverItsInk) {
  PdfDocument doc(data("text.pdf"));
  for (int page = 0; page < 2; ++page) {
    SCOPED_TRACE("page " + std::to_string(page));
    const GrayImage img = doc.render(page, 2.0);
    const std::vector<PdfChar> chars = doc.chars(page, 2.0);
    std::u32string text;
    for (const PdfChar& c : chars) {
      if (c.generated) continue;
      text += c.code;
      EXPECT_FALSE(c.bad_map);
      EXPECT_FALSE(c.invisible);
      EXPECT_EQ(c.object, 0) << "one show-text run";
      EXPECT_NEAR(c.size, 24.0f, 0.01f);
      // the loose box holds the tight one
      EXPECT_LE(c.lx0, c.x0 + 0.5f);
      EXPECT_LE(c.ly0, c.y0 + 0.5f);
      EXPECT_GE(c.lx1, c.x1 - 0.5f);
      EXPECT_GE(c.ly1, c.y1 - 0.5f);
      EXPECT_GE(c.x0, 0);
      EXPECT_GE(c.y0, 0);
      EXPECT_LE(c.x1, img.width);
      EXPECT_LE(c.y1, img.height);
      EXPECT_LT(c.x0, c.x1);
      EXPECT_LT(c.y0, c.y1);
      if (c.code != U' ') EXPECT_LT(darkest(img, c.x0, c.y0, c.x1, c.y1), 100) << "no ink under " << char(c.code);
    }
    EXPECT_EQ(text, U"Hello PDF");
    // in reading order: along x on the upright page, along y on the turned one
    const PdfChar &h = chars.front(), &f = chars.back();
    if (page == 0) {
      EXPECT_LT(h.x0, f.x0);
      EXPECT_NEAR(h.x0, 40, 4);  // the text starts at x = 20 pt
    } else {
      EXPECT_LT(h.y0, f.y0);
    }
  }
}

// figure.pdf's picture: its image object's box, (180, 30) to (280, 110) in PDF space,
// x 360..560, y 80..240 pixels at 2 px a point.
TEST(Pdf, FindsPictures) {
  PdfDocument doc(data("figure.pdf"));
  const std::vector<LineBox> pictures = doc.pictures(0, 2.0);
  ASSERT_EQ(pictures.size(), 1u);
  EXPECT_NEAR(pictures[0].x0, 360, 0.5);
  EXPECT_NEAR(pictures[0].y0, 80, 0.5);
  EXPECT_NEAR(pictures[0].x1, 560, 0.5);
  EXPECT_NEAR(pictures[0].y1, 240, 0.5);
}

// Characters' angles on the page as shown (text.pdf's second page shows its text down the page), and a page
// whose text runs sideways or upside down read upright (kPdfUpright): turned.pdf's pages, text.pdf's first drawn
// turned by their content (and once shown upright by /Rotate), each read as text.pdf's first page is, its image
// and characters turned; an upright page, and one /Rotate shows upright, not turned.
TEST(Pdf, ReadsASidewaysPageUpright) {
  PdfDocument text(data("text.pdf")), turned(data("turned.pdf"));
  const double scale = 2.0;
  auto angles = [](const std::vector<PdfChar>& chars) {
    std::vector<float> out;
    for (const PdfChar& c : chars) {
      if (!c.generated) out.push_back(c.angle);
    }
    return out;
  };
  auto off = [](float angle, float want) {  // degrees between two angles, 0 to 180
    const float d = std::fmod(std::abs(angle - want), 360.0f);
    return std::min(d, 360.0f - d);
  };
  for (float a : angles(text.chars(0, scale))) EXPECT_LT(off(a, 0), 0.01) << a;
  for (float a : angles(text.chars(1, scale))) EXPECT_LT(off(a, 90), 0.01) << a;  // down the page as shown
  for (float a : angles(turned.chars(0, scale))) EXPECT_LT(off(a, 270), 0.01) << a;  // up it
  for (float a : angles(turned.chars(2, scale))) EXPECT_LT(off(a, 180), 0.01) << a;
  const unsigned want = kPdfImage | kPdfChars | kPdfPictures | kPdfUpright;
  const PdfPage upright = text.page(0, scale, want);
  EXPECT_EQ(upright.turn, 0);
  EXPECT_EQ(upright.image.pixels, text.render(0, scale).pixels) << "an upright page as it is";
  EXPECT_EQ(text.page(1, scale, want).turn, 3);
  const std::vector<PdfChar> base = text.chars(0, scale);
  for (int page : {0, 1, 2}) {
    SCOPED_TRACE("turned.pdf page " + std::to_string(page));
    const PdfPage p = turned.page(page, scale, want);
    EXPECT_EQ(p.turn, page == 0 ? 1 : page == 1 ? 0 : 2);  // page 1: its /Rotate shows it upright already
    ASSERT_EQ(p.image.width, 600);
    ASSERT_EQ(p.image.height, 300);
    EXPECT_LT(darkest(p.image, 410, 50, 510, 90), 10) << "the bar where text.pdf's first page has it";
    EXPECT_EQ(darkest(p.image, 0, 0, 30, 30), 255);
    ASSERT_EQ(p.chars.size(), base.size());
    for (size_t i = 0; i < base.size(); ++i) {
      const PdfChar &c = p.chars[i], &b = base[i];
      EXPECT_EQ(c.code, b.code);
      if (c.generated) continue;
      EXPECT_LT(off(c.angle, 0), 0.01) << c.angle;
      EXPECT_NEAR(c.x0, b.x0, 0.5);
      EXPECT_NEAR(c.y0, b.y0, 0.5);
      EXPECT_NEAR(c.x1, b.x1, 0.5);
      EXPECT_NEAR(c.y1, b.y1, 0.5);
      EXPECT_NEAR(c.lx0, b.lx0, 0.5);
      EXPECT_NEAR(c.ly1, b.ly1, 0.5);
      if (c.code != U' ') EXPECT_LT(darkest(p.image, c.x0, c.y0, c.x1, c.y1), 100) << "no ink under it";
    }
    EXPECT_EQ(turned.page(page, scale, kPdfImage | kPdfChars).turn, 0) << "turned only when asked";
  }
  // a line of three runs shown upside down: PDFium reads a page's runs as shown (upside down, the last first), so
  // the page is read turned as an upright page is, its runs in their order
  auto text_of = [](const std::vector<PdfChar>& chars) {
    std::u32string s;
    for (const PdfChar& c : chars) s += c.code;
    return s;
  };
  EXPECT_EQ(text_of(turned.chars(3, scale)), U" 12 PDF Hello") << "as shown";
  const PdfPage runs = turned.page(3, scale, want);
  EXPECT_EQ(runs.turn, 2);
  EXPECT_EQ(text_of(runs.chars), U"Hello PDF 12");
  const PdfPage chars_only = turned.page(0, scale, kPdfUpright);
  EXPECT_EQ(chars_only.turn, 1);
  EXPECT_TRUE(chars_only.chars.empty());
  EXPECT_TRUE(chars_only.image.pixels.empty());
  // read turned, the document is as it was: the page shown as before, its characters as shown
  EXPECT_DOUBLE_EQ(turned.page_size(0).width, 150);
  EXPECT_EQ(turned.render(0, scale).width, 300);
  for (float a : angles(turned.chars(0, scale))) EXPECT_LT(off(a, 270), 0.01) << a;
#if defined(CARBON_PDF_HELPER)
  PdfPool pool(1, CARBON_PDF_HELPER);
  const PdfPage q = pool.page(data("turned.pdf"), 0, scale, want), d = turned.page(0, scale, want);
  EXPECT_EQ(q.turn, 1);
  EXPECT_EQ(q.image.pixels, d.image.pixels);
  ASSERT_EQ(q.chars.size(), d.chars.size());
  for (size_t i = 0; i < q.chars.size(); ++i) {
    EXPECT_EQ(q.chars[i].angle, d.chars[i].angle);
    EXPECT_EQ(q.chars[i].x0, d.chars[i].x0);
  }
#endif
}

// A PDF's scripts by PDFium's own geometry (scripts.pdf): a subscript set smaller and lowered by its text rise, a
// superscript on a line whose fonts are set at 1 pt in a text matrix scaled 24 times (its size as drawn, size times
// matrix_scale), marked in the layer's lines.
TEST(Pdf, ReadsAPdfsScripts) {
  PdfDocument doc(data("scripts.pdf"));
  const std::vector<PdfChar> chars = doc.chars(0, 2.0);
  const TextLayer t = read_text_layer(chars, GrayView{nullptr, 0, 0, 0});
  ASSERT_EQ(t.lines.size(), 2u);  // in the order drawn
  EXPECT_EQ(t.lines[0].text, "H2O is wet");
  EXPECT_EQ(t.lines[0].scripts, (std::vector<TextScript>{{1, 2, true}}));
  EXPECT_EQ(t.lines[1].text, "E = mc2");
  EXPECT_EQ(t.lines[1].scripts, (std::vector<TextScript>{{6, 7, false}}));
  int last = -1, objects = 0;  // H, 2, "O is wet", "E = mc", 2: five show-text runs
  for (const PdfChar& c : chars) {
    if (c.generated) continue;
    if (c.object != last) ++objects;
    last = c.object;
  }
  EXPECT_EQ(objects, 5);
  for (const PdfChar& c : chars) {
    if (c.generated || c.code == U' ') continue;
    if (c.ly1 < 120) {  // the scaled line, at the top of the page
      EXPECT_NEAR(c.size, c.code == U'2' ? 0.667f : 1.0f, 0.001f);
      EXPECT_NEAR(c.matrix_scale, 24.0f, 0.01f);
    } else {
      EXPECT_NEAR(c.matrix_scale, 1.0f, 0.001f);
    }
  }
}

// Pages render into one kept buffer: a page after a larger one and a smaller one is the same bytes as at first,
// and a page too large to keep (over 64 MiB of BGRx) renders into its own, its ink where it is.
TEST(Pdf, RendersIntoAKeptBuffer) {
  PdfDocument doc(data("text.pdf")), other(data("figure.pdf"));
  const GrayImage first = doc.render(0, 2.0);
  const GrayImage large = other.render(0, 6.0), small = doc.render(1, 0.5);
  EXPECT_EQ(doc.render(0, 2.0).pixels, first.pixels);
  EXPECT_EQ(other.render(0, 6.0).pixels, large.pixels);
  EXPECT_EQ(doc.render(1, 0.5).pixels, small.pixels);
  const GrayImage huge = doc.render(0, 20.0);  // 6000 x 3000 px: 72 MB of BGRx
  ASSERT_EQ(huge.width, 6000);
  ASSERT_EQ(huge.height, 3000);
  EXPECT_LT(darkest(huge, 4100, 500, 5100, 900), 10) << "the bar";
  EXPECT_EQ(darkest(huge, 0, 0, 300, 300), 255);
  EXPECT_EQ(doc.render(0, 2.0).pixels, first.pixels) << "and the kept buffer after it";
}

TEST(Pdf, RefusesWhatIsNotAPdf) {
  EXPECT_THROW(PdfDocument(data("no-such.pdf")), Error);
  EXPECT_THROW(PdfDocument(data("colsum_argmax.onnx")), Error);
  PdfDocument doc(data("text.pdf"));
  EXPECT_THROW(doc.render(2, 1.0), Error);
  EXPECT_THROW(doc.chars(-1, 1.0), Error);
}

// A searchable PDF (carbon/output.h) read back by PDFium: the page its image,
// the size the dpi says, a picture over the whole page, the words its text,
// invisible, each in its box; a page orientation turned, upright.
TEST(Pdf, ReadsBackTheSearchablePdfItWrites) {
  GrayImage img;
  img.width = 400;
  img.height = 200;
  img.pixels.assign(400 * 200, 255);
  for (int y = 30; y < 50; ++y) {
    for (int x = 20; x < 180; x += 3) img.pixels[static_cast<size_t>(y) * 400 + x] = 30;  // "ink"
  }
  OcrPage page;
  page.width = 400;
  page.height = 200;
  OcrLine line;
  line.box = {20, 30, 180, 50};
  line.text = "Hello wörld";
  line.confidence = 0.9f;
  line.words = {{{20, 30, 80, 50}, "Hello", 0.9f}, {{100, 30, 180, 50}, "wörld", 0.9f}};
  OcrLine second;
  second.box = {20, 120, 300, 150};
  second.text = "Second";  // no words: written as one
  page.lines = {line, second};
  const std::vector<OcrPage> pages = {page};
  const std::vector<GrayView> views = {img.view()};
  const std::string pdf = to_pdf(pages, views, 144);
  const auto path = std::filesystem::temp_directory_path() / "carbon-searchable.pdf";
  std::ofstream(path, std::ios::binary).write(pdf.data(), static_cast<std::streamsize>(pdf.size()));
  {
    PdfDocument doc(path);
    ASSERT_EQ(doc.pages(), 1);
    EXPECT_DOUBLE_EQ(doc.page_size(0).width, 200);  // 400 px at 144 dpi
    EXPECT_DOUBLE_EQ(doc.page_size(0).height, 100);
    const GrayImage back = doc.render(0, 2.0);  // the image's own pixels
    ASSERT_EQ(back.width, 400);
    ASSERT_EQ(back.height, 200);
    int worst = 0;
    for (size_t i = 0; i < back.pixels.size(); ++i) worst = std::max(worst, std::abs(back.pixels[i] - img.pixels[i]));
    EXPECT_LE(worst, 2) << "the image under the text, and nothing of the text drawn";
    const std::vector<LineBox> pictures = doc.pictures(0, 2.0);
    ASSERT_EQ(pictures.size(), 1u);
    EXPECT_NEAR(pictures[0].x0, 0, 0.5);
    EXPECT_NEAR(pictures[0].y0, 0, 0.5);
    EXPECT_NEAR(pictures[0].x1, 400, 0.5);
    EXPECT_NEAR(pictures[0].y1, 200, 0.5);
#if defined(CARBON_PDF_HELPER)
    PdfPool pool(1, CARBON_PDF_HELPER);
    const std::vector<LineBox> through = pool.pictures(path, 0, 2.0);
    ASSERT_EQ(through.size(), 1u);
    EXPECT_EQ(through[0].x0, pictures[0].x0);
    EXPECT_EQ(through[0].y1, pictures[0].y1);
#endif
    std::u32string text;
    for (const PdfChar& c : doc.chars(0, 2.0)) {
      if (c.generated) {
        if (c.code == U' ' && !text.empty() && text.back() != U' ') text += U' ';
        continue;
      }
      EXPECT_TRUE(c.invisible);
      text += c.code;
      // inside its line's box, give or take a pixel
      const LineBox& box = c.ly1 < 100 ? line.box : second.box;
      EXPECT_GE(c.lx0, box.x0 - 1);
      EXPECT_LE(c.lx1, box.x1 + 1);
      EXPECT_GE(c.ly0, box.y0 - 1);
      EXPECT_LE(c.ly1, box.y1 + 1);
    }
    EXPECT_NE(text.find(U"Hello"), std::u32string::npos);
    EXPECT_NE(text.find(U"w\u00f6rld"), std::u32string::npos);
    EXPECT_NE(text.find(U"Second"), std::u32string::npos);
  }
  // the text layer alone (OCRmyPDF grafts it onto the page): white, its words still there
  const std::string text_only = to_pdf(pages, views, 144, true);
  std::ofstream(path, std::ios::binary).write(text_only.data(), static_cast<std::streamsize>(text_only.size()));
  {
    PdfDocument doc(path);
    EXPECT_DOUBLE_EQ(doc.page_size(0).width, 200);
    const GrayImage back = doc.render(0, 1.0);
    EXPECT_EQ(*std::min_element(back.pixels.begin(), back.pixels.end()), 255) << "no image, no ink";
    EXPECT_TRUE(doc.pictures(0, 1.0).empty());
    std::u32string text;
    for (const PdfChar& c : doc.chars(0, 1.0)) text += c.code;
    EXPECT_NE(text.find(U"Hello"), std::u32string::npos);
  }
  // noise, every row unlike the one above it: the image's Up predictor wraps mod 256 and still reads back
  {
    GrayImage noise;
    noise.width = 256;
    noise.height = 64;
    noise.pixels.resize(256 * 64);
    uint32_t r = 12345;
    for (uint8_t& v : noise.pixels) {
      r = r * 1664525u + 1013904223u;
      v = static_cast<uint8_t>(r >> 24);
    }
    OcrPage np;
    np.width = 256;
    np.height = 64;
    const std::vector<OcrPage> nps = {np};
    const std::vector<GrayView> nvs = {noise.view()};
    const std::string noisy = to_pdf(nps, nvs, 72);
    std::ofstream(path, std::ios::binary).write(noisy.data(), static_cast<std::streamsize>(noisy.size()));
    PdfDocument doc(path);
    const GrayImage back = doc.render(0, 1.0);
    ASSERT_EQ(back.width, 256);
    ASSERT_EQ(back.height, 64);
    int worst = 0;
    for (size_t i = 0; i < back.pixels.size(); ++i) {
      worst = std::max(worst, std::abs(back.pixels[i] - noise.pixels[i]));
    }
    EXPECT_LE(worst, 2) << "the noise's pixels, read back through the predictor";
  }
  // turned: the image embedded upright, as the boxes are
  std::vector<OcrPage> turned_pages = pages;
  turned_pages[0].rotation = 90;
  const std::string turned = to_pdf(turned_pages, views, 72);
  std::ofstream(path, std::ios::binary).write(turned.data(), static_cast<std::streamsize>(turned.size()));
  {
    PdfDocument doc(path);
    EXPECT_DOUBLE_EQ(doc.page_size(0).width, 200);  // 200 x 400 upright, at 72 dpi
    EXPECT_DOUBLE_EQ(doc.page_size(0).height, 400);
    const std::vector<LineBox> pictures = doc.pictures(0, 1.0);
    ASSERT_EQ(pictures.size(), 1u);
    EXPECT_NEAR(pictures[0].x1, 200, 0.5);
    EXPECT_NEAR(pictures[0].y1, 400, 0.5);
  }
  std::filesystem::remove(path);
}

#if defined(CARBON_PDF_HELPER)
// Pages in helper processes: the bytes of the process's own render, from many
// threads at once; a file that is not a PDF an error, not a crash; a helper that
// dies replaced, and the pool still working.
TEST(PdfPool, RendersInHelperProcesses) {
  PdfPool pool(2, CARBON_PDF_HELPER);
  ASSERT_EQ(pool.processes(), 2);
  EXPECT_EQ(pool.pages(data("text.pdf")), 2);
  PdfDocument doc(data("text.pdf"));
  const GrayImage want[2] = {doc.render(0, 1.5), doc.render(1, 1.5)};
  std::vector<std::thread> threads;
  std::atomic<int> same{0};
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (int k = 0; k < 6; ++k) {
        const int page = (t + k) % 2;
        const GrayImage got = pool.render(data("text.pdf"), page, 1.5);
        if (got.width == want[page].width && got.height == want[page].height && got.pixels == want[page].pixels) ++same;
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(same.load(), 24);
  EXPECT_THROW(pool.render(data("colsum_argmax.onnx"), 0, 1.0), Error);
  EXPECT_THROW(pool.render(data("text.pdf"), 5, 1.0), Error);
  try {
    pool.render(data("text.pdf"), -1, 1.0);  // the helper exits, as if it crashed
    FAIL() << "rendered";
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("died"), std::string::npos) << e.what();
  }
  for (int k = 0; k < 4; ++k) EXPECT_EQ(pool.render(data("text.pdf"), k % 2, 1.5).pixels, want[k % 2].pixels);
  EXPECT_THROW(PdfPool(1, data("no-such-helper.exe")), Error);
}

// The pixels through each helper's shared region, through the pipe where a page is
// larger than the region, and with no region: the same bytes as the process's own.
TEST(PdfPool, RendersThroughSharedMemoryOrThePipe) {
  PdfDocument doc(data("text.pdf"));
  const GrayImage want = doc.render(1, 2.0);
  for (size_t bytes : {PdfPool::kSharedBytes, want.pixels.size(), want.pixels.size() - 1, size_t{0}}) {
    PdfPool pool(1, CARBON_PDF_HELPER, bytes);
    for (int k = 0; k < 3; ++k) {
      const GrayImage got = pool.render(data("text.pdf"), 1, 2.0);
      EXPECT_EQ(got.width, want.width) << bytes;
      EXPECT_EQ(got.height, want.height) << bytes;
      EXPECT_TRUE(got.pixels == want.pixels) << bytes << " bytes, render " << k;
      EXPECT_EQ(pool.render(data("text.pdf"), 0, 1.0).pixels, doc.render(0, 1.0).pixels) << bytes;
    }
    try {
      pool.render(data("text.pdf"), -1, 1.0);  // the helper dies; its replacement maps the region again
    } catch (const Error&) {
    }
    EXPECT_TRUE(pool.render(data("text.pdf"), 1, 2.0).pixels == want.pixels) << bytes << " bytes, after a restart";
  }
}

// The text layer through the helpers: their characters are the process's own,
// and make the page's one line, trusted, upright and turned.
// A page's parts from one load and one request are what each part's own call gives, byte for byte: in the
// process, and through the pool by its shared region and by the pipe.
TEST(PdfPool, APagesPartsInOneRequestAreItsOwnCalls) {
  std::vector<std::filesystem::path> files = {data("text.pdf"), data("figure.pdf")};
  if (const char* extra = std::getenv("CARBON_S6_PDF")) files.emplace_back(extra);  // another PDF to hold to it
  for (const auto& file : files) {
  const PdfDocument doc(file);
  const unsigned all = kPdfImage | kPdfChars | kPdfPictures | kPdfStructure;
  auto same_chars = [](const std::vector<PdfChar>& a, const std::vector<PdfChar>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      const PdfChar &x = a[i], &y = b[i];
      if (x.code != y.code || x.x0 != y.x0 || x.y0 != y.y0 || x.x1 != y.x1 || x.y1 != y.y1 || x.lx0 != y.lx0 ||
          x.ly0 != y.ly0 || x.lx1 != y.lx1 || x.ly1 != y.ly1 || x.size != y.size || x.angle != y.angle ||
          x.matrix_scale != y.matrix_scale || x.object != y.object || x.generated != y.generated ||
          x.bad_map != y.bad_map || x.invisible != y.invisible || x.mcid != y.mcid) {
        return false;
      }
    }
    return true;
  };
  auto same_boxes = [](const std::vector<LineBox>& a, const std::vector<LineBox>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].x0 != b[i].x0 || a[i].y0 != b[i].y0 || a[i].x1 != b[i].x1 || a[i].y1 != b[i].y1) return false;
    }
    return true;
  };
  const double scale = 150.0 / 72;
  for (int page = 0; page < doc.pages(); ++page) {
    const GrayImage img = doc.render(page, scale);
    const std::vector<PdfChar> chars = doc.chars(page, scale);
    const std::vector<LineBox> pics = doc.pictures(page, scale);
    const PdfStructure st = doc.structure(page);
    const PdfPage p = doc.page(page, scale, all);
    EXPECT_EQ(p.image.width, img.width);
    EXPECT_EQ(p.image.pixels, img.pixels);
    EXPECT_TRUE(same_chars(p.chars, chars));
    EXPECT_TRUE(same_boxes(p.pictures, pics));
    EXPECT_EQ(p.structure.runs, st.runs);
    std::vector<uint8_t> region(img.pixels.size());
    const PdfPage into = doc.page(page, scale, kPdfImage, region.data(), region.size());
    EXPECT_TRUE(into.image.pixels.empty());
    EXPECT_EQ(region, img.pixels);
    for (size_t shared : {PdfPool::kSharedBytes, size_t{0}}) {
      PdfPool pool(1, CARBON_PDF_HELPER, shared);
      const PdfPage q = pool.page(file, page, scale, all);
      EXPECT_EQ(q.image.pixels, img.pixels) << "shared " << shared;
      EXPECT_TRUE(same_chars(q.chars, chars));
      EXPECT_TRUE(same_boxes(q.pictures, pics));
      EXPECT_EQ(q.structure.runs, st.runs);
      EXPECT_EQ(q.structure.elements.size(), st.elements.size());
      const PdfPage only = pool.page(file, page, scale, kPdfChars);
      EXPECT_TRUE(only.image.pixels.empty());
      EXPECT_TRUE(same_chars(only.chars, chars));
    }
  }
  }
}

// --dpi auto. A page's own scale is within 200 to 400 dpi, the same from the document and through the pool, and
// a page asked at its own scale is the page asked at that scale; a scale asked comes back as asked.
TEST(PdfPool, APageAtItsOwnScale) {
  for (const char* name : {"text.pdf", "figure.pdf"}) {
    const auto file = data(name);
    const PdfDocument doc(file);
    PdfPool pool(1, CARBON_PDF_HELPER);
    for (int page = 0; page < doc.pages(); ++page) {
      const double s = doc.auto_scale(page);
      EXPECT_GE(s, 200.0 / 72 - 1e-9) << name;
      EXPECT_LE(s, 400.0 / 72 + 1e-9) << name;
      const PdfPage own = pool.page(file, page, 0, kPdfImage | kPdfChars);
      EXPECT_EQ(own.scale, s);
      const PdfPage at = doc.page(page, s, kPdfImage);
      EXPECT_EQ(own.image.pixels, at.image.pixels);
      EXPECT_EQ(pool.page(file, page, 1.5, kPdfChars).scale, 1.5);
    }
  }
}

// The six lines of fonts.pdf (tools/make_test_pdfs.py): each character's weight PDFium's (from its descriptor's StemV:
// 80 is 400, 140 is 700, CMBX10's 114 is 570) and its font named or flagged bold (Helvetica-Bold, CMBX10, ForceBold),
// in the process and through the helpers alike; and each line's font from them (line_fonts).
TEST(PdfPool, ReadsEachCharactersFontWeight) {
  PdfPool pool(1, CARBON_PDF_HELPER);
  PdfDocument doc(data("fonts.pdf"));
  const std::vector<PdfChar> got = pool.chars(data("fonts.pdf"), 0, 2.0), want = doc.chars(0, 2.0);
  ASSERT_EQ(got.size(), want.size());
  std::map<int, std::pair<int, bool>> by_object;  // each show-text run's (one font's) weight and bold name
  for (size_t i = 0; i < got.size(); ++i) {
    EXPECT_EQ(got[i].weight, want[i].weight);
    EXPECT_EQ(got[i].bold_name, want[i].bold_name);
    if (got[i].generated) continue;
    auto [it, fresh] = by_object.emplace(got[i].object, std::make_pair(got[i].weight, got[i].bold_name));
    EXPECT_EQ(it->second, std::make_pair(got[i].weight, got[i].bold_name)) << "one font a run";
  }
  ASSERT_EQ(by_object.size(), 6u);
  EXPECT_TRUE(by_object[0].second);   // Helvetica-Bold
  EXPECT_FALSE(by_object[1].second);  // Helvetica
  EXPECT_EQ(by_object[2], std::make_pair(400, false));  // ABCDEF+Plain
  EXPECT_EQ(by_object[3], std::make_pair(700, false));  // ABCDEF+Strong: its StemV alone says bold
  EXPECT_EQ(by_object[4], std::make_pair(570, true));   // CMBX10
  EXPECT_EQ(by_object[5], std::make_pair(400, true));   // ABCDEF+Forced: its flags
  const GrayImage img = pool.render(data("fonts.pdf"), 0, 2.0);
  const TextLayer t = read_text_layer(got, img.view());
  ASSERT_TRUE(t.check.usable) << t.check.reason;
  ASSERT_EQ(t.lines.size(), 6u);
  const std::vector<LineFont> f = line_fonts(t.lines, got, 2.0);
  const double weights[] = {700, -1, 400, 700, 700, 700};  // Helvetica's: whatever PDFium gives, under 600
  for (size_t k = 0; k < 6; ++k) {
    SCOPED_TRACE(t.lines[k].text);
    EXPECT_NEAR(f[k].em, k == 0 ? 36 : 24, 0.01);
    if (weights[k] > 0) {
      EXPECT_DOUBLE_EQ(f[k].weight, weights[k]);
    } else {
      EXPECT_LT(f[k].weight, 600);
    }
  }
}

TEST(PdfPool, ReadsTextLayers) {
  PdfPool pool(1, CARBON_PDF_HELPER);
  PdfDocument doc(data("text.pdf"));
  for (int page = 0; page < 2; ++page) {
    SCOPED_TRACE("page " + std::to_string(page));
    const std::vector<PdfChar> got = pool.chars(data("text.pdf"), page, 2.0), want = doc.chars(page, 2.0);
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(got[i].code, want[i].code);
      EXPECT_EQ(got[i].lx0, want[i].lx0);
      EXPECT_EQ(got[i].y1, want[i].y1);
      EXPECT_EQ(got[i].generated, want[i].generated);
    }
    const GrayImage img = pool.render(data("text.pdf"), page, 2.0);
    const TextLayer t = read_text_layer(got, img.view());
    EXPECT_TRUE(t.check.usable) << t.check.reason;
    ASSERT_EQ(t.lines.size(), 1u);
    EXPECT_EQ(t.lines[0].text, "Hello PDF");
  }
}
#endif

}  // namespace
}  // namespace carbon
