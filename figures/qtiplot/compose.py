"""Place native QtiPlot panel PDFs over the physical-size type and axes layout."""

import argparse
import json
from pathlib import Path
import fitz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    stage = opts.stage
    out = opts.output
    out.mkdir(exist_ok=True, parents=True)
    for name, style in json.loads((stage / "layout.json").read_text()).items():
        with fitz.open(stage / (name + "-layout.pdf")) as page_doc:
            page = page_doc[0]
            for panel, left, top, w, h in style["panels"]:
                with fitz.open(stage / (panel + ".pdf")) as layer:
                    assert layer.page_count == 1 and layer[0].get_drawings(), panel
                    box = fitz.Rect(left, top, left + w, top + h)
                    page.show_pdf_page(box, layer, 0, keep_proportion=False)
                page.draw_rect(
                    box,
                    color=style["frame_rgb"],
                    width=style["frame_width"],
                    overlay=True,
                )
            pdfname = name.lower()
            page_doc.set_metadata(
                {
                    "title": name,
                    "creator": "QtiPlot 0.9.8.9 with print-size panel composition",
                }
            )
            page_doc.save(out / (pdfname + ".pdf"), garbage=4, deflate=True)


if __name__ == "__main__":
    main()
