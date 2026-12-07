"""Download every paper in literature/manifest.json as PDF and HTML, and extract plain text from both.

  literature/pdf/<key>.pdf     arXiv PDF
  literature/html/<key>.html   arXiv HTML (arxiv.org/html/<id>), falling back to ar5iv (ar5iv.labs.arxiv.org)
  literature/text/<key>.pdf.txt   pdftotext -layout
  literature/text/<key>.html.txt  visible text of the HTML (MathML alttext kept, so equations are searchable)

Downloaded files are untrusted data: they are only parsed as text, never executed.
Usage: .venv/bin/python scripts/fetch_literature.py [--force]
"""
import json, pathlib, subprocess, sys, time, urllib.request, html as htmlmod
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIT = ROOT / "literature"
UA = {"User-Agent": "Mozilla/5.0 (literature-verification script)"}


class TextExtractor(HTMLParser):
    """Visible text plus the alttext of <math> elements (LaTeX source of equations)."""
    SKIP = {"script", "style", "head", "nav", "footer"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.in_math = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag == "math":
            self.in_math += 1
            alt = dict(attrs).get("alttext")
            if alt:
                self.out.append(f" ${alt}$ ")
        if tag in ("p", "div", "tr", "br", "li", "h1", "h2", "h3", "h4", "table", "figcaption"):
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "math" and self.in_math:
            self.in_math -= 1

    def handle_data(self, data):
        if not self.skip and not self.in_math:   # MathML presentation text is replaced by alttext
            self.out.append(data)


def get(url, dest):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
        final = r.geturl()
    dest.write_bytes(data)
    return final, data


def main(force=False):
    man = json.loads((LIT / "manifest.json").read_text())["papers"]
    for sub in ("pdf", "html", "text"):
        (LIT / sub).mkdir(parents=True, exist_ok=True)
    report = {}
    for key, info in man.items():
        aid = info["arxiv"]
        pdf, htm = LIT / "pdf" / f"{key}.pdf", LIT / "html" / f"{key}.html"
        st = {}
        if force or not pdf.exists():
            get(f"https://arxiv.org/pdf/{aid}", pdf); time.sleep(3)
        st["pdf"] = pdf.read_bytes()[:5] == b"%PDF-"
        if force or not htm.exists() or htm.stat().st_size < 20000:
            src = None
            for url in (f"https://arxiv.org/html/{aid}", f"https://ar5iv.labs.arxiv.org/html/{aid}"):
                try:
                    final, data = get(url, htm); time.sleep(3)
                    # ar5iv redirects to the abs page when it has no rendering
                    if b"ltx_document" in data or b"ltx_page_main" in data:
                        src = final; break
                except Exception as ex:
                    print(f"  {key}: {url} -> {ex}")
            st["html_source"] = src
            if src is None and htm.exists():
                htm.unlink()
        else:
            st["html_source"] = "cached"
        subprocess.run(["pdftotext", "-layout", str(pdf), str(LIT / "text" / f"{key}.pdf.txt")], check=False)
        if htm.exists():
            p = TextExtractor(); p.feed(htm.read_text(errors="replace"))
            (LIT / "text" / f"{key}.html.txt").write_text(htmlmod.unescape("".join(p.out)))
        st["html"] = htm.exists()
        report[key] = st
        print(f"{key:22s} arXiv:{aid:18s} pdf={'ok' if st['pdf'] else 'FAIL'}  html={st['html_source']}")
    (LIT / "fetch_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(force="--force" in sys.argv)
