"""
Convert presentation.html → presentation.pptx by screenshotting each slide
with Playwright, then assembling full-bleed images into a 16:9 PPTX.

Usage:
    uv run --with playwright --with python-pptx python scripts/html_to_pptx.py
"""

import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

REPO = Path(__file__).parent.parent
HTML_PATH = REPO / "presentation.html"
OUT_DIR = REPO / "tmp" / "slides_png"
OUT_PPTX = REPO / "presentation.pptx"

WIDTH_PX = 1920
HEIGHT_PX = 1080


def screenshot_slides() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    url = HTML_PATH.as_uri()
    shots: list[Path] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH_PX, "height": HEIGHT_PX})
        page.goto(url)
        page.wait_for_load_state("networkidle")

        # Detect slide IDs dynamically from the DOM — no hardcoded count.
        slide_ids: list[str] = page.evaluate("""
            () => Array.from(document.querySelectorAll('.slide'))
                       .map(s => s.id)
                       .filter(id => id)
        """)
        print(f"  detected {len(slide_ids)} slides: {slide_ids}")

        for idx, slide_id in enumerate(slide_ids):
            # 1. Show the target slide without CSS transitions so the canvas
            #    elements are visible (Chart.js needs non-zero dimensions).
            page.evaluate(f"""
                () => {{
                    document.querySelectorAll('.slide').forEach(s => {{
                        s.classList.remove('active', 'was-active');
                        s.style.transition = 'none';
                    }});
                    const target = document.getElementById('{slide_id}');
                    if (target) target.classList.add('active');
                }}
            """)

            # 2. Now build any lazily-initialised chart/DOM content.
            #    Wrapped in try-catch: some buildSlideN() functions reference
            #    elements that no longer exist in the HTML (orphaned chart code).
            page.evaluate(f"""
                () => {{
                    try {{
                        if (typeof buildCharts === 'function') buildCharts({idx});
                    }} catch (e) {{
                        console.warn('buildCharts({idx}) skipped:', e.message);
                    }}
                }}
            """)

            # 3. The SHAP slide has bars that start at width:0% and animate via
            #    triggerAnimations — which our bypass skips. Detect by presence
            #    of #shap-bars children and set widths from data-target.
            if slide_id == 's7':
                page.evaluate("""
                    () => {
                        document.querySelectorAll('#shap-bars .shap-bar').forEach(bar => {
                            bar.style.transition = 'none';
                            bar.style.width = bar.dataset.target || '0%';
                        });
                    }
                """)

            # give Chart.js time to render on the next animation frame
            time.sleep(0.5)

            out_file = OUT_DIR / f"slide_{idx + 1:02d}_{slide_id}.png"
            page.screenshot(path=str(out_file), full_page=False)
            print(f"  captured {out_file.name}")
            shots.append(out_file)

        browser.close()

    return shots


def build_pptx(shots: list[Path]) -> None:
    prs = Presentation()

    # 16:9 at 1920×1080 equivalent (EMU units)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]  # completely blank

    for shot in shots:
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.add_picture(
            str(shot),
            left=0,
            top=0,
            width=prs.slide_width,
            height=prs.slide_height,
        )
        print(f"  added {shot.name}")

    prs.save(str(OUT_PPTX))
    print(f"\nSaved: {OUT_PPTX}")


if __name__ == "__main__":
    print("=== Screenshotting slides ===")
    shots = screenshot_slides()
    print(f"\n=== Building PPTX ({len(shots)} slides) ===")
    build_pptx(shots)
