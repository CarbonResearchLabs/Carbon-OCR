<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img src="assets/banner-light.svg" alt="Carbon-OCR: fast OCR in C++ and CUDA, with the Fullerene models. Measured, not claimed." width="100%">
</picture>

# Fullerene at work: pages, read

<p>
  <img alt="model set: fullerene-1.1-3M" src="https://img.shields.io/badge/set-fullerene--1.1--3M-5bbff4?style=flat-square&labelColor=1a1a1a">
  <img alt="words right: 253 of 255" src="https://img.shields.io/badge/words%20right-253%20of%20255-74f2d6?style=flat-square&labelColor=1a1a1a">
  <img alt="table cells exact: 73 of 73" src="https://img.shields.io/badge/cells%20exact-73%20of%2073-79ee5f?style=flat-square&labelColor=1a1a1a">
  <img alt="one CPU core: 169 ms a page" src="https://img.shields.io/badge/one%20core-169%20ms%20a%20page-f2b43c?style=flat-square&labelColor=1a1a1a">
</p>

**What `fullerene-1.1-3M` does with a page, shown on three: a page of an annual report, a page of two tables, and a rough photo of the first, upside down and tilted.** Every picture here is drawn from the engine's own output for that page, and every number is measured on one machine's CPU. The pages are invented for this report, so their text is known word for word and none of it was ever trained on. The scripts that made them are in [demo/](demo/), so anyone with the engine and the set can make them again (section 10).

On the report page the engine found every line, read 253 of its 255 words right (the miss is the footnote mark, read as a plain 1 into the word before it), labelled its blocks, put them in the page's own reading order and wrote HTML, in 169 ms on one core. On the page of tables it found both tables and wrote all 73 cells in their row and column, every one character for character, each caption outside its table. The photo it turned the right way up, levelled by the 2.5° it was off and read 251 of the 255 words right. It still gets some of the pages' structure wrong: section 8 lists each fault, where it comes from, and what fixes it.

## <img src="assets/chip-01.svg" height="22" alt=""> The run

| | |
|---|---|
| the models | `fullerene-1.1-3M` from [Hugging Face](https://huggingface.co/CarbonResearchLabs/fullerene-1.1-3M): `orient`, `det`, `rec-latin` and `order`, 2.77 M parameters, under the Carbon-OCR OpenRAIL-AMS license; the files as published, in the set's default precision on a CPU: its INT8 files, `order` in FP32; greedy decoding, the language models off |
| the engine | Carbon-OCR as of 29 November 2026, through its Python module: `carbon_ocr.Engine(set, workers=1)` and `workers=6`, `ocr(pages, html=True)` |
| the machine | an AMD Ryzen Threadripper 3970X (Zen 2; AVX2 without VNNI), the run kept to 8 of its cores, Linux, CPU only |
| the inputs | `page.png` and `tables.png`, the two HTML pages printed by headless Chromium at 1700 × 2200 (a Letter page at 200 dpi); `photo.png`, 1796 × 2274, made from `page.png` (below) |
| the times | medians of seven runs after a warm-up |

The report page ([demo/page.html](demo/page.html)) is a page of a water district's annual report in two columns: a running header and footer, a title and a subtitle, four headings, five paragraphs, a list of four items, a three-column table, a figure with its caption, and a footnote. The page of tables ([demo/tables.html](demo/tables.html)) is the same district's quarterly figures: a title, two short paragraphs, a heading, a table of six columns and eight rows with a bold total, a table of five columns and five rows, and their captions. The photo is the report page turned 182.5°, so upside down and 2.5° off, on paper tinted under a light that brightens to the right, with noise, a slight blur and JPEG at quality 60.

## <img src="assets/chip-02.svg" height="22" alt=""> Turned and levelled

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-photo-dark.png">
  <img src="assets/demo-photo-light.png" alt="The photo, upside down and 2.5 degrees off, and the page as the engine read it: turned 180 degrees, levelled by 2.5 degrees, every line boxed in its block's colour and numbered in reading order." width="100%">
</picture>

Before it looks for a line, the engine scales the page to the detector's size once, and `orient` reads a 512 × 512 thumbnail of that copy: 12 angle bins and a vertical flag. The engine turns the page only by a quarter turn, and only when the winning bin is 90°, 180° or 270° and its probability passes the threshold in `orient.onnx`'s metadata: 0.537, where `orient` keeps every upright page of its tests and turns 96.1% of the turned ones right. Before a turn is made, the recognizer reads the page's 8 widest lines as they stand and turned, and the turn is made only where the turned reading is at least as sure. The photo scored 180°, its turned lines read surer, and it was turned; the clean pages scored upright and were left alone.

What is left of a tilt is found without a model: a projection search over angles up to 45° on the detector-scale copy, kept when the level angle clearly wins. It found the photo's 2.5°, and levelled the page and its copy by it. This whole step (the scaling, the thumbnail, the model, the turn and the levelling) is 12 ms on a clean page and 109 ms on the photo, where the widest lines are read both ways and the whole page is turned and then rotated.

The photo's reading is close to the clean page's: 251 of 255 words against 253, 47 lines against 46, and a mean line confidence of 0.9985 against 0.9977. Its two extra misses are the photo's own: the header's line split at its "V" ("Harbor" and "alley Water District") and "A new" read as one word.

## <img src="assets/chip-03.svg" height="22" alt=""> What the detector sees

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-detector-dark.png">
  <img src="assets/demo-detector-light.png" alt="The detector's line-core map over the report page, and the 46 line boxes the engine's decoder made of it." width="100%">
</picture>

`det` reads the page at 1024 px on its long side (791 × 1024 here, padded to 800 × 1024) and writes four maps at half that scale: each line's core band (the middle 40% of its height, shortened at both ends), the distances from the band to the line's top and bottom, and pictures. The left half of the figure is the core map over the page. The engine's decoder thresholds it, takes the connected bands, and sets each line's top and bottom from the distance maps, in C++ with no model: 0.3 ms for the page.

On the report page it found every printed line, 46, and nothing else; the figure is found as a picture, one box on the grey panel, so no line is looked for inside it. On the page of tables it found every line, 84: a line for every cell and the page's other lines. Detection is 54 ms on one core. The set's INT8 detector runs on each worker's own thread, so a page's detection takes as long on six workers as on one (the engine's detection on idle cores runs only the FP32 `det.onnx`; [ENGINE.md](ENGINE.md), section 4).

## <img src="assets/chip-04.svg" height="22" alt=""> Lines, blocks and reading order

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-read-dark.png">
  <img src="assets/demo-read-light.png" alt="The report page with every line boxed in its block's colour and every block numbered in reading order, beside the HTML the engine wrote for it." width="100%">
</picture>

`order` reads 16 numbers for each line (its box, its size and shape against the page's, and a few things about its text: its length, its share of digits, a list marker, a trailing hyphen, a sentence end, a capital start) and gives, for every pair of lines, how likely one follows the other and whether they share a block; for each line one of 13 block labels; and the table structure, as which lines share a row, a column, a cell. The engine decodes it in C++: a chain through the lines from the most likely first one, repaired by moving a line wherever the chain's probability rises most; blocks as the runs of that chain whose neighbours share a block; and each block's label as the mean of its lines'. The blocks are then put in order by their geometry, a page's columns one after the other, the model's order kept inside each. When the chain is not sure enough the XY-cut, a rule on the boxes alone, orders the page instead; on all three pages the model's order was kept.

The report page's 22 blocks, in the order the engine gave them:

| # | label | what it holds | block confidence |
|---|---|---|---|
| 1, 2 | page header | the district's name; "Annual Report 2026" | 0.97, 1.00 |
| 3 | heading | the title | 0.99 |
| 4 | heading | the subtitle | 0.77 |
| 5 | heading | "A record year for repairs" | 0.90 |
| 6, 7 | text | the two paragraphs under it | 0.97, 0.97 |
| 8 | heading | "What we finished" | 0.73 |
| 9 to 12 | list | the four items, one block each | 0.88 to 0.93 |
| 13 | heading | "Water quality" | 0.95 |
| 14 | text | its paragraph | 0.97 |
| 15 | table | the table's 15 cells | 0.99 |
| 16 | caption | the table's caption | 0.99 |
| 17 | text | the figure's caption | 0.56 |
| 18 | heading | "Looking ahead" | 0.85 |
| 19 | text | its paragraph | 0.95 |
| 20 | text | the footnote | 0.82 |
| 21, 22 | page footer | the site; "Page 3" | 0.99, 1.00 |

This is the page's own order: the left column, then the right, the table, its caption and the figure's caption in place, the footnote after the last paragraph, then the footers. The faults are in the same table: the subtitle written as a heading of its own (block 4), the figure's caption labelled text, the model's least sure label (block 17), and a block for each list item (9 to 12; section 8).

## <img src="assets/chip-05.svg" height="22" alt=""> Tables

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-tables-dark.png">
  <img src="assets/demo-tables-light.png" alt="The page of two tables with every cell boxed in its column's colour, beside the HTML tables the engine wrote: every cell in its row and column." width="100%">
</picture>

`order` finds each table as a block; the engine builds its grid from its lines' places: rows from the lines' centres, columns from the fullest rows, a cell set on two lines kept as one. It writes the grid as an HTML table, row by row. On the page of tables both tables were found as tables, and all 73 cells landed in their own row and column, character for character, the header rows and the bold totals included:

| | table 1 | table 2 | both |
|---|---|---|---|
| rows, columns | 8 × 6 | 5 × 5 | 13 rows |
| cells | 48 | 25 | 73 |
| in their row and column | 48 | 25 | **73** |
| exact, character for character | 48 | 25 | **73** |
| rows written | 8 | 5 | 13 |

Each caption is left out of its table and written after it. On the report page the three-column table is read the same way: its 15 cells in place, every one exact.

## <img src="assets/chip-06.svg" height="22" alt=""> The HTML it writes

The report page as `ocr(pages, html=True)` (or `carbon-ocr ocr --format html`) wrote it, its long lines wrapped here:

```html
<header><p>Harbor Valley Water District</p></header>
<header><p>Annual Report 2026</p></header>
<h2>Clean Water for a Growing Valley</h2>
<h2>A year of new pipes, cleaner rivers and lower bills</h2>
<h2>A record year for repairs</h2>
<p>This year the district replaced more old pipe than in any year since it was founded.
  Crews worked through the spring floods and the dry summer to keep water flowing to every
  home on the east side of the river.</p>
<p>Leaks fell by a third across the network. The money saved on lost water went back into
  repairs, and the district kept its rates flat for the second year in a row.</p>
<h2>What we finished</h2>
<ul><li>Twelve miles of new main under Mill Road and Cedar Avenue.</li></ul>
<ul><li>A second pump at the north reservoir.</li></ul>
<ul><li>Smart meters for four thousand homes.</li></ul>
<ul><li>A new lab for testing river water every week.</li></ul>
<h2>Water quality</h2>
<p>Every sample taken this year met the state standard. The new lab now tests the river each
  week instead of each month, so problems are found days sooner.1</p>
<table>
<tr><td>Measure</td><td>2025</td><td>2026</td></tr>
<tr><td>Miles of pipe replaced</td><td>7.5</td><td>12.0</td></tr>
<tr><td>Leaks reported</td><td>318</td><td>211</td></tr>
<tr><td>Samples tested</td><td>1,040</td><td>4,380</td></tr>
<tr><td>Average monthly bill</td><td>$41.20</td><td>$41.20</td></tr>
</table>
<figure><figcaption>Table 1. The district's year at a glance.</figcaption></figure>
<p>Figure 1. The north reservoir after the new pump was installed.</p>
<h2>Looking ahead</h2>
<p>Next year the district will finish the west side mains and open the river trail beside
  the treatment plant. Residents can follow the work on the district website.</p>
<p>1 Results for every sample are posted on the first Monday of each month.</p>
<footer><p>harborvalleywater.example</p></footer>
<footer><p>Page 3</p></footer>
```

Each block becomes one element by its label: page headers and footers `<header>` and `<footer>`, headings `<h2>`, text `<p>`, a list `<ul>`, a caption a `<figure>` with its `<figcaption>`, a table a `<table>`. A block's lines are joined into one paragraph, and a word broken by a hyphen at a line's end is joined again. The bullets are dropped from list items, where the list's own markers stand for them. The same page as plain text, markdown, JSON (with every line's box and confidence), hOCR, ALTO, PAGE XML or a searchable PDF is one option away.

## <img src="assets/chip-07.svg" height="22" alt=""> The numbers

| | report page | its photo | page of tables |
|---|---|---|---|
| words in the source | 255 | 255 | 173 |
| words read | 258 | 257 | 173 |
| words read right | **253 (99.2%)** | **251 (98.4%)** | **173 (100%)** |
| of the words read, right | 98.1% | 97.7% | 100% |
| lines | 46 | 47 | 84 |
| blocks | 22 | 23 | 10 |
| mean line confidence | 0.9977 | 0.9985 | 0.9952 |
| turned, levelled | 0°, 0° | 180°, 2.50° | 0°, 0° |

Words are counted as runs of characters between spaces, as a multiset, order aside, and strictly: a word with anything stuck to it is wrong. On the report page the one miss is the footnote mark, read as a plain 1 into the word before it ("sooner.1" for "sooner." and its mark), which costs two words; on the photo the same, and two words of its own: "alley" for "Valley", where the header's line was split at the "V", and "Anew" for "A new". The extra words are the list's four bullets, marks with no word in the source. A line's confidence is the mean of its characters' probabilities.

Time, in milliseconds, each stage by the engine's own clock and the whole call from Python:

| stage | report, one core | report, six | photo, one core | photo, six | tables, one core | tables, six |
|---|---|---|---|---|---|---|
| scale, orient, turn, level | 11.9 | 9.0 | 108.8 | 103.7 | 11.2 | 9.0 |
| detect | 54.0 | 52.4 | 56.8 | 56.6 | 54.1 | 52.5 |
| decode the maps | 0.3 | 0.4 | 0.4 | 0.5 | 0.3 | 0.3 |
| recognize | 101.2 | 17.8 | 106.3 | 18.8 | 82.7 | 14.8 |
| **the page** | **168.9** | **80.9** | **274.2** | **180.2** | **151.1** | **79.4** |

Each row is a median of its own, so the rows do not add up to the page exactly; what follows recognition (the order model, 22 MMAC a page, the tables' grids and the output) is inside that rounding. One page alone uses all six workers for its lines, which are split among them, so recognition runs 5.7 times as fast on six as on one; detection runs on one worker's thread either way (section 3), so the report page reads 2.1 times as fast on six and the page of tables 1.9 times. Recognition is the most work: 46 lines, about three-fifths of the report page's time on one core. The page of tables has more lines (84) but shorter ones, so it reads faster. On the photo, reading the widest lines both ways before the turn is most of the orientation step's 109 ms.

## <img src="assets/chip-08.svg" height="22" alt=""> What it gets wrong

| fault | where | where it comes from | what fixes it |
|---|---|---|---|
| the subtitle written as a heading of its own, or as a paragraph | report page; on the photo, a paragraph | `order` labels the subtitle's line a heading (0.77) or, on the photo, text (0.51); there is no label for a subtitle | in training, more titles with subtitles |
| a figure's caption written as a paragraph | report page and photo | `order` labels the caption's line text (0.56); the figure itself is a picture with no line in it | in training, more figures with captions |
| a table's caption written as a paragraph | page of tables | `order` labels both captions text (0.79, 0.86), though each is kept out of its table | in training, the same |
| each list item a list of its own | report page and photo; on the photo, the first item's second line a list of its own | each item is its own list block, and the writer makes a `<ul>` of each | in the engine: the writer joins adjacent list blocks into one `<ul>` |
| the footers in the wrong order | page of tables | `order` puts the two footer lines in one block and its chain reads the right one first | in training, more pages with two footers on one line |
| a line split at a letter | photo: the header, at its "V" | `det` breaks the line's core band where the photo's noise and blur thin the letter | in training, photographed pages |
| two words read as one | photo: "Anew" for "A new" | `rec-latin` loses the narrow space under the photo's blur | in training, more blurred and noisy lines |
| twelve picture regions where the page has one picture | photo | `det`'s picture map takes the paper's edges and the light falling off them for pictures | in training, photographed pages, their edges and backgrounds; the lines inside are still found and read |
| a footnote mark read as a plain 1 | all | plain text has no superscript, and `rec-latin` reads the mark as 1 | a later change: mark raised characters in what OCR reads, as a PDF's text layer already does, and write them as `<sup>` |

One of the nine can be fixed in the engine with no new training: joining the lists. Seven are training: the labels of the subtitle and the captions, the footers' order, and what the photo's noise does to its lines and pictures. The last, the superscript, is a later change to the recognizer and the writer. The words themselves are almost all right, and so are the tables; what is left is the page's structure.

## <img src="assets/chip-09.svg" height="22" alt=""> Three pages, and 2,937

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig-bench-dark.svg">
  <img src="assets/fig-bench-light.svg" alt="OmniParseBench 1.8 and olmOCR-Bench: fullerene-1.1-3M with the 7-gram on the CPU (headline 63.74, text 40.80, tables 63.00, layout 87.43) and on a GPU (63.98, 41.09, 63.26, 87.60); on olmOCR-Bench 52.7 against Tesseract 5.5's 34.2." width="100%">
</picture>

Three invented pages show what the engine does; they do not measure how well. That is OmniParseBench 1.8, read end to end on all its 2,937 pages and graded by its own grader: `fullerene-1.1-3M` in the setting its model card gives (with the 7-gram) scores a headline of 63.74 on the CPU (text 40.80, tables 63.00, layout 87.43) and 63.98 on a GPU, and on one core of the 3970X reads 4.19 pages a second of the benchmark's mix, greedy. Text is where it leaves the most points: OmniParseBench's pages include scripts the Latin set has no recognizer for, handwriting, old scans and formulas it does not write as LaTeX, none of which these clean printed pages have.

## <img src="assets/chip-10.svg" height="22" alt=""> Run it yourself

```bash
# the set, from Hugging Face
pip install huggingface_hub
huggingface-cli download CarbonResearchLabs/fullerene-1.1-3M --local-dir models/fullerene-1.1-3M

# the engine's Python module (the README's Build section), then numpy and Pillow
# the pages, the output and the numbers
python docs/demo/run.py models/fullerene-1.1-3M
# the pictures, dark and light
python docs/demo/render.py

# or one page from the command line
carbon-ocr ocr docs/demo/out/page.png --set models/fullerene-1.1-3M --format html
```

`run.py` prints the pages with headless Chrome (set `CHROME` if it is not at the Windows default), makes the photo with a fixed seed, runs the engine on one worker and on six, and writes `page.json`, `photo.json` and `tables.json` (the engine's pages: every line's box, text and confidence, the blocks, the cells, the text and the HTML) and `metrics.json` (the numbers above). Those four files, as this run wrote them, are in [demo/out/](demo/out/). `render.py` draws the pictures from them, in the Carbon theme, at their size into `docs/assets/` and, with `--big DIR`, at twice it. On another machine the words and the structure come out the same; the times follow its cores and clock.
