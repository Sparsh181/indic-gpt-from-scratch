#!/usr/bin/env python3
"""
compile_report_pdf.py

Compiles report/PHASE3_REPORT.md into:
1. report/PHASE3_REPORT.html (with custom CSS and MathJax)
2. report/PHASE3_FINAL_REPORT.pdf (via Google Chrome Headless with clean academic formatting)
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "report"

MD_FILE = REPORT_DIR / "PHASE3_REPORT.md"
HTML_FILE = REPORT_DIR / "PHASE3_REPORT.html"
CSS_FILE = REPORT_DIR / "report_style.css"
PDF_FILE = REPORT_DIR / "PHASE3_REPORT.pdf"


def main():
    print("=" * 60)
    print("Compiling Phase 3 Consolidated Final Report to PDF")
    print("=" * 60)

    if not MD_FILE.exists():
        print(f"Error: {MD_FILE} not found!")
        sys.exit(1)

    # 1. Run Pandoc to generate HTML with MathJax and CSS
    cmd_pandoc = [
        "pandoc",
        str(MD_FILE.name),
        "-s",
        "--mathjax",
        "--css", str(CSS_FILE.name),
        "-o", str(HTML_FILE.name),
        "--metadata", "title=Phase 3 Consolidated Final Scientific Report"
    ]
    print(f"Running Pandoc: {' '.join(cmd_pandoc)}")
    res_pandoc = subprocess.run(cmd_pandoc, cwd=str(REPORT_DIR), capture_output=True, text=True)
    if res_pandoc.returncode != 0:
        print("Pandoc Error:", res_pandoc.stderr)
        sys.exit(1)
    print(f"[OK] Generated {HTML_FILE}")

    # 2. Inject MathJax typesetting completion wait script
    with open(HTML_FILE, "r", encoding="utf-8") as f:
        html_content = f.read()

    # MathJax configuration for SVG rendering
    mathjax_config = """
<script>
window.MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  },
  svg: {
    fontCache: 'global'
  }
};
</script>
<script type="text/javascript" id="MathJax-script" async
  src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js">
</script>
"""
    if "MathJax-script" not in html_content:
        html_content = html_content.replace("</head>", f"{mathjax_config}\n</head>")
        with open(HTML_FILE, "w", encoding="utf-8") as f:
            f.write(html_content)

    # 3. Render HTML to PDF via Headless Chrome
    cmd_chrome = [
        "google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=5000",
        f"--print-to-pdf={PDF_FILE.name}",
        str(HTML_FILE.name)
    ]
    print(f"Running Google Chrome: {' '.join(cmd_chrome)}")
    res_chrome = subprocess.run(cmd_chrome, cwd=str(REPORT_DIR), capture_output=True, text=True)
    if res_chrome.returncode != 0:
        print("Chrome Error:", res_chrome.stderr)
        sys.exit(1)

    if PDF_FILE.exists():
        size_mb = PDF_FILE.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Compiled PDF Report -> {PDF_FILE} ({size_mb:.2f} MB)")
        # Clean up intermediate HTML build artifact
        HTML_FILE.unlink(missing_ok=True)
    else:
        print("Failed to generate PDF!")
        sys.exit(1)


if __name__ == "__main__":
    main()
