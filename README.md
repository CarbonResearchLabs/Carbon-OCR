<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="Carbon-OCR: fast OCR in C++ and CUDA, with the Fullerene models. Measured, not claimed." width="100%">
</picture>

<p>
  <img alt="engine: built and tested" src="https://img.shields.io/badge/engine-built%20and%20tested-5bbff4?style=flat-square&labelColor=1a1a1a">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-74f2d6?style=flat-square&labelColor=1a1a1a">
  <img alt="GPU: TensorRT 11" src="https://img.shields.io/badge/GPU-TensorRT%2011-79ee5f?style=flat-square&labelColor=1a1a1a">
  <img alt="CPU: ONNX Runtime 1.31" src="https://img.shields.io/badge/CPU-ONNX%20Runtime%201.31-f2b43c?style=flat-square&labelColor=1a1a1a">
  <img alt="models: fullerene-3M and fullerene-1.1-3M on Hugging Face" src="https://img.shields.io/badge/models-fullerene--3M%20and%20fullerene--1.1--3M%20on%20Hugging%20Face-d6352a?style=flat-square&labelColor=1a1a1a">
  <img alt="code: Apache 2.0" src="https://img.shields.io/badge/code-Apache%202.0-5bbff4?style=flat-square&labelColor=1a1a1a">
  <img alt="weights: OpenRAIL-AMS" src="https://img.shields.io/badge/weights-OpenRAIL--AMS-74f2d6?style=flat-square&labelColor=1a1a1a">
</p>

**Carbon-OCR is an OCR engine in C++ and CUDA, and Fullerene is its family of small models.** It reads scans, photos of documents and PDFs, and gives text, markdown, HTML and JSON with boxes. It runs on CPUs with its own int8 kernels or ONNX Runtime, one worker per core, and on NVIDIA GPUs through TensorRT, with many pages in flight. On either, a model runs in FP32, FP16 or INT8, from the set's file of that precision. You can call it from the command line, C++ or Python, or over HTTP.

The goal is to be far more accurate than Tesseract and faster than every open engine of its class. Every number here is measured, never estimated. The engine is complete and tested. Two Latin sets are out on Hugging Face under the Carbon-OCR OpenRAIL-AMS license, [`fullerene-3M`](https://huggingface.co/CarbonResearchLabs/fullerene-3M) and the newer [`fullerene-1.1-3M`](https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M); the other script groups follow. Every set's files and metadata are specified ([docs/MODELS.md](docs/MODELS.md)), so the engine reads each one as it ships.

## <img src="docs/assets/chip-01.svg" height="22" alt=""> At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/glance-dark.svg">
  <img src="docs/assets/glance-light.svg" alt="fullerene-1.1-3M: 2.77 M parameters in its four networks; 10.8 GMAC per Latin page; OmniParseBench 1.8 headline 63.74 on the CPU with the 7-gram. Measured: 219.6 pages a second on one RTX A6000 and 114.0 on 30 cores of a Threadripper 3970X; 362 tests, 326 of them in CI" width="100%">
</picture>

The top row is the Latin set `fullerene-1.1-3M`: its parameters and its compute for a page, counted from the models' layer shapes, and its score on OmniParseBench 1.8 as the engine reads it now. The bottom row is the engine's speed on OmniParseBench 1.8's pages, on one GPU and on a CPU's cores, and the tests (Measured so far, below).

## <img src="docs/assets/chip-02.svg" height="22" alt=""> How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img src="docs/assets/pipeline-light.svg" alt="The Carbon-OCR pipeline: input, detect, recognize, order, output; on CPU one worker per core, on GPU many pages in flight" width="100%">
</picture>

- **Input.** Pages come in as images (PNG, JPEG, BMP, PNM, GIF or WebP, each told by its first bytes) or PDFs. PDFium renders a PDF in helper processes, so a PDF that crashes it takes down a helper, not your program. When a born-digital page's text layer passes the checks, the page is read from that layer, its words set in the lines the detector finds, and only its pictures go through OCR. A layer that runs sideways or upside down is read turned upright, and its sub- and superscripts come out as such in the HTML.
- **Orient and deskew.** A small model turns a page by quarter turns when it is sure, and the recognizer reads the page's widest lines both ways before the turn is made, so upright text the model takes for upside down stays as it is. A projection search levels what remains, up to 45 degrees, so a page photographed askew reads too.
- **Detect and recognize.** A small line detector, then CTC recognizers per script, read every line of every page in flight in a few batched calls. A page of tiny text is detected again at twice the scale and the two passes merged line by line. On the GPU, the recognizer's last layer runs fused with greedy CTC decoding, so the logits never leave the chip: only ids, confidences and frame positions come back. The lines it is unsure of can be read again by a CTC prefix beam with the set's language models, a character n-gram and a small transformer (`--lm-mode`, off by default).
- **Order and output.** A reading-order and layout model orders the lines and groups them into labeled blocks. Where it is unsure, an XY-cut does the ordering. In the blocks it marks as tables, the engine builds the grid from the lines' rows and columns: a table cut in two joined again, a cell set on two lines kept as one, row labels spanning their rows, a heading over the value columns taken in, its caption and title row left out, a centred section row across the table. The result goes out as text, markdown, HTML, JSON, hOCR, ALTO, PAGE XML or a searchable PDF.

On the CPU, a pinned worker per physical core reads pages in parallel, from a list or a stream (`submit` and `next`) that keeps every core busy. Work is cut smaller than a page, so a single page also uses every core. The int8 kernels are picked at run time for the CPU: AVX2, AVX-VNNI, AVX-512, NEON or the Arm dot product. On the GPU, `carbon::Pipeline` batches each model across all the pages in flight. `carbon-ocr serve` keeps a set loaded and reads pages sent over HTTP/1.1, with every client's pages sharing the CPU's workers or the GPU's batches. [docs/ENGINE.md](docs/ENGINE.md) covers the engine in full.

## <img src="docs/assets/chip-03.svg" height="22" alt=""> The models

The trained Latin sets are on Hugging Face: [`fullerene-3M`](https://huggingface.co/CarbonResearchLabs/fullerene-3M), and [`fullerene-1.1-3M`](https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M), its four networks trained again on another mix of rendered and real lines and pages, with a 7-gram and a transformer.

Fullerene is eight small networks, shipped in two sets named by their parameter count:
- **`fullerene-3M`**, the Latin set, 2.83 M parameters: `orient`, `det`, `script`, `rec-latin` and `order`.
- **`fullerene-10M`**, every script, 10.30 M parameters: the Latin set plus `rec-rtl`, `rec-indic` and `rec-cjk`.

| model | job | parameters | cost |
|---|---|---|---|
| `orient` | page orientation: 12 angle bins and a vertical flag | 0.34 M | 255 MMAC a page |
| `det` | line detection | 0.44 M | 2.09 GMAC a page |
| `script` | the script group of a line | 0.06 M | 3.7 MMAC a line |
| `rec-latin` | reads Latin, Cyrillic and Greek | 1.51 M | 208 MMAC a 512-px line |
| `rec-rtl` | reads Arabic script and Hebrew | 1.41 M | 195 MMAC a line |
| `rec-indic` | reads Indic and Southeast Asian scripts | 1.69 M | 231 MMAC a line |
| `rec-cjk` | reads Chinese, Japanese and Korean | 4.37 M | 565 MMAC a line |
| `order` | reading order, block labels, tables | 0.48 M | 22 MMAC a 40-line page |

All the models use ReLU and channels in multiples of 16. Their RepVGG blocks are folded into plain 3×3 convolutions in the shipped files. Each model ships as ONNX in FP32, FP16 and INT8 (Q/DQ), and the engine runs each precision on the CPU and, through TensorRT, on the GPU (`--precision`); the GPU's INT8 is a symmetric file of its own. The recognizers read a 32-px band of the line and give a CTC frame per 4 px of width.

Beside the networks, a set can ship two language models per script group, which read again only the lines a recognizer is unsure of: a character 7-gram (`lm-latin.bin`, memory-mapped) and a small character transformer of 0.9 M parameters (`tlm-latin.bin`, in FP32 and FP16) that rescores a line's best readings after the line above it. They are off by default and switched on with `--lm-mode ngram`, `transformer` or `both`. The Latin set `fullerene-1.1-3M` ships both, and `fullerene-3M` the 7-gram.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig-page-compute-dark.svg">
  <img src="docs/assets/fig-page-compute-light.svg" alt="Compute per page by stage, in GMAC: recognition is four fifths of a Latin page." width="100%">
</picture>

A Latin page is 10.8 GMAC, and 77% of that is recognition. That is why the recognizers got the GPU kernels first. [docs/MODELS.md](docs/MODELS.md) describes every model layer by layer, along with the files of a set and the metadata the engine reads from them.

## <img src="docs/assets/chip-04.svg" height="22" alt=""> Measured so far

**The engine as it is now** (Carbon-OCR from 28 November 2026 on; its GPU path from 29 November): [`fullerene-1.1-3M`](https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M) in the setting its model card gives, on every page of three benchmarks, each graded by its own grader. On the CPU it reads its INT8 files (`order` in FP32) with the 7-gram (`--lm-mode ngram`); on the GPU, its FP16 files on TensorRT with the 7-gram. OmniParseBench's pages (2,149 PDFs and 788 images) are read through `carbon-ocr ocr` as you would run it: a PDF page from its text layer where the layer passes its checks, its pictures by OCR, and by OCR otherwise. The engine's rules were tuned on OmniParseBench. olmOCR-Bench and OmniDocBench were held out, only graded, to check that what helps one benchmark holds on pages it was not tuned on. Tesseract 5.5, with its defaults, was not run on OmniParseBench 1.8; on the other two it read the same pages, and accuracy does not depend on the machine.

| benchmark | `fullerene-1.1-3M`, CPU | `fullerene-1.1-3M`, GPU | Tesseract 5.5 |
|---|---|---|---|
| OmniParseBench 1.8, all 2,937 pages: headline | **63.74** | **63.98** | not run |
| OmniParseBench 1.8: text, tables, layout | 40.80, 63.00, 87.43 | 41.09, 63.26, 87.60 | not run |
| olmOCR-Bench, 1,403 PDFs read as images | **52.7** ± 0.9 | not run | 34.2 ± 1.0 |
| olmOCR-Bench, read as PDFs | **52.7** | not run | not run |
| OmniDocBench v1.6, 755 English pages: text (edit distance, lower is better) | 0.147 | not run | **0.129** |
| OmniDocBench: tables (TEDS) | **52.5** | not run | none |
| OmniDocBench: reading order (edit distance, lower is better) | 0.272 | not run | **0.253** |

Where `fullerene-1.1-3M` loses: Tesseract reads OmniDocBench's plain text better and puts it in a better order. Neither writes LaTeX. [docs/ENGINE.md](docs/ENGINE.md) has every run's conditions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig-bench-dark.svg">
  <img src="docs/assets/fig-bench-light.svg" alt="OmniParseBench 1.8, all 2,937 pages: fullerene-1.1-3M with the 7-gram scores a headline of 63.74 on the CPU and 63.98 on a GPU (text 40.80 and 41.09, tables 63.00 and 63.26, layout 87.43 and 87.60); olmOCR-Bench 52.7 against Tesseract 5.5's 34.2." width="100%">
</picture>

**Speed**, on an AMD Ryzen Threadripper 3970X (Zen 2, 32 cores) with two RTX A6000s, Linux, nothing else running: `fullerene-1.1-3M` on 900 of OmniParseBench 1.8's pages (662 PDFs, 238 images) through `carbon-ocr ocr`, each page's JSON with its HTML and markdown. Tesseract was not timed on this machine, so no speed ratio is given against it.
- **114.0 pages a second on 30 workers**, greedy, sustained over about four minutes of passes; 105.1 with the 7-gram. On 8 workers, 38.1 and 35.6.
- **4.19 pages a second on one core**, greedy (a median page of 168 ms); 3.95 with the 7-gram. The 3970X's AVX2 has no VNNI, so its int8 products widen to 16 bits and one worker reads a page sooner in FP32: 5.01 pages a second with `--precision fp32`. Many workers read more pages in INT8, the default; `carbon-ocr cpus` says which a CPU is.
- **219.6 pages a second on one RTX A6000**, greedy, the batched pipeline with the FP16 files on TensorRT, sustained; 204.2 with the 7-gram. On two A6000s, a process on each, 227.7 together (206.9 with the 7-gram): rendering the PDF pages on the CPU caps the mix, whose 238 image pages alone run at about 415 a second on one. One page at a time, 23.0 pages a second (about 43 ms a page).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig-bench-speed-dark.svg">
  <img src="docs/assets/fig-bench-speed-light.svg" alt="Pages a second, fullerene-1.1-3M on 900 of OmniParseBench 1.8's pages, greedy and with the 7-gram: 4.19 and 3.95 on one core of a Threadripper 3970X, 38.1 and 35.6 on 8 workers, 114.0 and 105.1 on 30; on one RTX A6000 23.0 and 18.6 one page at a time, 219.6 and 204.2 batched; 227.7 and 206.9 on two." width="100%">
</picture>

**Pages, read**: `fullerene-1.1-3M` on three invented pages, a report page, a page of two tables and a rough photo of the first, every picture drawn from the engine's own output. On the report page it found every line, read 253 of 255 words right, put 22 blocks in the page's own reading order and wrote HTML, in 169 ms on one core of the 3970X; it turned the photo 180° and levelled it; it wrote all 73 table cells in their row and column, every one character for character. Every fault found is listed with where it comes from ([docs/DEMO.md](docs/DEMO.md), [PDF](docs/Carbon-OCR-Demo.pdf), [dark](docs/Carbon-OCR-Demo-Dark.pdf); the scripts in [docs/demo/](docs/demo/)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/demo-read-dark.png">
  <img src="docs/assets/demo-read-light.png" alt="The report page with every line boxed in its block's colour and every block numbered in reading order, beside the HTML the engine wrote for it." width="100%">
</picture>

## <img src="docs/assets/chip-05.svg" height="22" alt=""> Build

You need CMake 3.25 or newer (for the presets) and a C++20 compiler: MSVC 2022, GCC 11+ or Clang 14+. CMake downloads the pinned dependencies (ONNX Runtime 1.31.0, PDFium, libdeflate, libwebp 1.6.0, stb_image and GoogleTest 1.18.0) and checks their SHA-256.

```shell
# Linux, macOS, or a Visual Studio developer shell
cmake --preset ninja-release
cmake --build --preset ninja-release
ctest --preset ninja-release

# Windows, Visual Studio 2022
cmake --preset vs2022
cmake --build --preset vs2022
ctest --preset vs2022

# the Python module, carbon_ocr
pip install ./python
```

For the GPU you need CUDA 12.9 or 13.x and an unpacked TensorRT 11 with `TensorRT_ROOT` set to it; then use the `ninja-trt` or `vs2022-trt` preset. [docs/BUILD.md](docs/BUILD.md) covers every preset and option, the GPU build and the Python module.

## <img src="docs/assets/chip-06.svg" height="22" alt=""> Use

```shell
# the set, from Hugging Face
huggingface-cli download CarbonResearchLabs/fullerene-1.1-3M --local-dir models/fullerene-1.1-3M

# plain text
carbon-ocr ocr page.png scan.jpg --set models/fullerene-1.1-3M

# PDFs, from their text layers where they pass; at 300 dpi, or at the dpi each page needs
carbon-ocr ocr report.pdf --set models/fullerene-1.1-3M --dpi 300
carbon-ocr ocr report.pdf --set models/fullerene-1.1-3M --dpi auto

# boxes, words and confidences; or hocr, alto, page, markdown, html
carbon-ocr ocr page.png --set models/fullerene-1.1-3M --format json
carbon-ocr ocr scan.png --set models/fullerene-1.1-3M --format hocr

# a searchable PDF
carbon-ocr ocr scan.pdf --set models/fullerene-1.1-3M --format pdf --output searchable.pdf

# on the GPU: FP16 by default, or another precision
carbon-ocr ocr scans/*.png --set models/fullerene-1.1-3M --device cuda --engine-cache .engines
carbon-ocr ocr scans/*.png --set models/fullerene-1.1-3M --device cuda --precision fp32

# unsure lines read again with the language models, on a set that ships them
carbon-ocr ocr page.png --set models/fullerene-1.1-3M --lm-mode ngram
carbon-ocr ocr page.png --set models/fullerene-1.1-3M --lm-mode both --tlm-gpu 0

# an HTTP server on 127.0.0.1:8080, and a page and a PDF sent to it
carbon-ocr serve --set models/fullerene-1.1-3M
curl --data-binary @page.png "http://127.0.0.1:8080/ocr?format=text"
curl --data-binary @report.pdf "http://127.0.0.1:8080/ocr?format=markdown"

# the CPU's kernels, timed
carbon-ocr cpus --gemm
```

`serve` keeps the models loaded and answers each page or PDF sent to `POST /ocr` in any of `ocr`'s formats (JSON by default), reading a PDF as `ocr` does, with every client's pages sharing the CPU's workers or, with `--device cuda`, the GPU's batches.

`--lm-mode` switches the language models as one option. `none` reads every line greedily, as the engine does by default; `ngram` reads the lines under the gate again with a CTC prefix beam of 8 and the set's 7-gram (`lm-latin.bin`); `transformer` rescores the beam's best readings with the set's transformer (`tlm-latin.bin`), each after the line above it; `both` does both. Each model runs at the weights and gate tuned into its file for the set's recognizer. `--lm-gate`, `--lm-alpha`, `--lm-beta` and `--tlm-alpha` override them, and `--tlm-gpu N` runs the transformer on that GPU (on the CPU otherwise; with `--device cuda`, on the pipeline's GPU). A mode whose model the set lacks is an error. On `fullerene-1.1-3M` the 7-gram costs 6% of greedy's pages a second on one core (3.95 to 4.19) and 8% on 30 workers (105.1 to 114.0). `serve` takes the same options.

```python
import carbon_ocr

engine = carbon_ocr.Engine("models/fullerene-1.1-3M")
page = engine.ocr([carbon_ocr.load_image("page.png")])[0]
print(page["text"])
for line in page["lines"]:
    print(line["box"], line["confidence"], line["text"])

engine = carbon_ocr.Engine("models/fullerene-1.1-3M", lm_mode="ngram")  # as --lm-mode ngram
```

Carbon-OCR also runs as OCRmyPDF's OCR engine:

```shell
ocrmypdf --plugin tools/ocrmypdf/carbon_ocrmypdf.py \
    --carbon-set models/fullerene-1.1-3M in.pdf out.pdf
```

[docs/USAGE.md](docs/USAGE.md) covers every command and option, the output formats, the Python module and the plugin. [Examples/](Examples) has Jupyter notebooks that work through the engine from Python and the command line: a quickstart, every option tried on a page where it matters, streams and batches, each step by hand, measuring accuracy, the HTTP server, and the language models.

## <img src="docs/assets/chip-07.svg" height="22" alt=""> Repository

| path | what |
|---|---|
| [`carbon/`](carbon) | the engine library: [`include/carbon/`](carbon/include/carbon) is the public API (`carbon.h` includes all of it but the server, `server.h`); `src/` holds the CPU kernels, the CUDA kernels, the backends, the PDF helpers and the HTTP server |
| [`cli/`](cli) | `carbon-ocr` (and its HTTP server, `carbon-ocr serve`), and `carbon-pdf`, the helper process PDFs are rendered in |
| [`python/`](python) | `carbon_ocr`, the engine for Python ([python/README.md](python/README.md)) |
| [`Examples/`](Examples) | Jupyter notebooks on using the engine and tuning it ([Examples/README.md](Examples/README.md)) |
| [`models/`](models) | where model sets go, and how a set is laid out ([models/README.md](models/README.md)) |
| [`tests/`](tests) | the C++ tests (GoogleTest), the Python tests and their fixtures: small ONNX models and PDFs |
| [`tools/ocrmypdf/`](tools/ocrmypdf) | the OCRmyPDF plugin |
| [`docs/`](docs) | the documentation below |

## <img src="docs/assets/chip-08.svg" height="22" alt=""> Documentation

Three of them are also typeset as PDFs, each in a light and a dark edition:
- **The engine guide**: the engine, building it and using it, in one document ([PDF](docs/Carbon-OCR-Engine-Guide.pdf), [dark](docs/Carbon-OCR-Engine-Guide-Dark.pdf)).
- **The models** ([PDF](docs/Carbon-OCR-Models.pdf), [dark](docs/Carbon-OCR-Models-Dark.pdf)).
- **Pages, read**: `fullerene-1.1-3M` at work on three pages ([PDF](docs/Carbon-OCR-Demo.pdf), [dark](docs/Carbon-OCR-Demo-Dark.pdf)).

The PDFs and the Markdown pages, [ENGINE](docs/ENGINE.md), [USAGE](docs/USAGE.md), [BUILD](docs/BUILD.md), [MODELS](docs/MODELS.md) and [DEMO](docs/DEMO.md), describe the engine as it is now.

| document | what it covers |
|---|---|
| [docs/ENGINE.md](docs/ENGINE.md) | how the engine reads a page and a batch of pages: inputs, each stage, the CPU layout and the HTTP server, the backends and the precisions, the GPU pipeline, the options |
| [docs/MODELS.md](docs/MODELS.md) | the Fullerene models: each one's job, inputs and outputs, layers, parameters and compute; the files of a set and their metadata |
| [docs/BUILD.md](docs/BUILD.md) | building on Windows, Linux and macOS, CPU and GPU; the CMake options; the Python module |
| [docs/USAGE.md](docs/USAGE.md) | the `carbon-ocr` commands, the HTTP server, the output formats, the Python API, the OCRmyPDF plugin |
| [docs/DEMO.md](docs/DEMO.md) | `fullerene-1.1-3M` on three pages: turned and levelled, lines, blocks and order, tables, the HTML, the numbers, every fault and where it comes from; its scripts and their output in [docs/demo/](docs/demo/) |

## <img src="docs/assets/chip-09.svg" height="22" alt=""> License

The code is licensed under [Apache 2.0](LICENSE). The Fullerene weights are licensed under the [Carbon-OCR OpenRAIL-AMS license](LICENSE-WEIGHTS.md): royalty-free use, modification and redistribution, under the use restrictions of its Attachment A, which every derivative and redistribution carries. The trained sets are on Hugging Face: [CarbonResearchLabs/fullerene-3M](https://huggingface.co/CarbonResearchLabs/fullerene-3M) and [CarbonResearchLabs/fullerene-1.1-3M](https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M).

Third-party code is pinned and checked by SHA-256 in [cmake/CarbonDependencies.cmake](cmake/CarbonDependencies.cmake), each under its own license: ONNX Runtime (MIT), PDFium (BSD-3-Clause; the libraries its build carries come with their licenses, in its archive's `licenses/`), libdeflate (MIT), libwebp (BSD-3-Clause, with Google's patent grant), stb_image (public domain or MIT), GoogleTest and nanobind (BSD-3-Clause). TensorRT, optional, is NVIDIA's.

## <img src="docs/assets/chip-10.svg" height="22" alt=""> Citation and credits

If you use Carbon-OCR or the Fullerene models, please cite them (also in [CITATION.cff](CITATION.cff), which GitHub offers as "Cite this repository"):

```bibtex
@software{vora2026carbonocr,
  author       = {Karan Vora},
  title        = {Carbon-OCR and Fullerene: OCR in C++ and CUDA, with the Fullerene models},
  organization = {Carbon Research Labs},
  year         = {2026},
  url          = {https://github.com/CarbonResearchLabs/Carbon-OCR}
}

@misc{vora2026fullerene11,
  author       = {Karan Vora},
  title        = {Fullerene 1.1 3M: the Latin model set of Carbon-OCR, with language models},
  organization = {Carbon Research Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M}}
}
```

**Credits.** Carbon-OCR and Fullerene are built by Karan Vora at Carbon Research Labs ([getcarbonresearch.com](https://getcarbonresearch.com)), with [David Delaurier](https://www.linkedin.com/in/david-delaurier/), lead MLOps, and [Karthik Kumar Viswanathan](https://www.linkedin.com/in/vkaku/), technical advisor.
