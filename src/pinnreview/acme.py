"""Build the submission for Archives of Computational Methods in Engineering (Springer) from paper/manuscript_acme.md.

    python -m pinnreview.acme            # -> paper/build/manuscript_acme.docx
    python -m pinnreview.acme --pdf      # also export PDF with Microsoft Word and page previews (paper/build/pages_acme)

Same markup and the same computed values as pinnreview.manuscript, laid out for a Springer single-column Word
submission (journal guidelines, checked 2026-12-01): separate title page with author information, ORCID and author
contributions; abstract of 150-250 words; decimal headings with at most three levels; figures and tables numbered
with Arabic numerals; numbered reference list in Springer basic style with DOI links; 'Statements and Declarations'
after the references. Front matter (YAML) gives ``authors`` as a list of {name, affiliations, orcid, email,
corresponding} and ``keywords`` as a list.
"""

import argparse
import json
import re

import pandas as pd

import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from jinja2 import Environment, StrictUndefined

from pinnreview.bibliography import Bibliography
from pinnreview.manuscript import (BUILD, PAPER, SNAP, Writer, _clean_metadata, ci_pct, export_pdf, parse, pct,
                                   sci, values)
from pinnreview.paths import FIGURES, ROOT, TABLES

TEXT_IN = 6.3  # A4/Letter with 1-inch margins
SOURCE = PAPER / "manuscript_acme.md"
EXTRA = SNAP / "acme_extra_v1.json"  # python -m pinnreview.acme_extra


def resolve_refs_arabic(blocks):
    """Number sections (1, 1.1, 1.1.1), figures and tables (Arabic); @sec:x -> 'Sect. 2.1', @fig:x -> 'Fig. 3',
    @tbl:x -> 'Table 4' (Springer style). Returns (blocks, section numbers in order)."""
    names, counters, nfig, ntab, numbers = {}, [0, 0, 0], 0, 0, []
    for b in blocks:
        if b[0] == "h" and b[1] in (1, 2, 3):
            lvl = b[1] - 1
            counters[lvl] += 1
            counters[lvl + 1:] = [0] * (2 - lvl)
            num = ".".join(str(c) for c in counters[: lvl + 1])
            numbers.append(num)
            if b[3]:
                names[b[3]] = f"Sect. {num}"
        elif b[0] == "fig":
            nfig += 1
            if b[3]:
                names[b[3]] = f"Fig. {nfig}"
        elif b[0] == "tbl":
            ntab += 1
            if b[3]:
                names[b[3]] = f"Table {ntab}"

    def sub(m):
        if m.group(1) not in names:
            raise KeyError(f"unknown cross-reference @{m.group(1)}")
        return names[m.group(1)]

    pat = re.compile(r"@((?:sec|fig|tbl):[\w-]+)")
    out = [tuple(pat.sub(sub, x) if isinstance(x, str) else
                 ([[pat.sub(sub, c) for c in row] for row in x] if isinstance(x, list) else x) for x in b)
           for b in blocks]
    return out, numbers


class AcmeWriter(Writer):
    """Single-column Springer layout on Word's default template; inline markup and tables reuse Writer."""

    def __init__(self, front, bib):
        self.doc = Document()
        self.bib = bib
        self.nfig = self.ntab = 0
        self._numbers = iter(())
        self._styles()
        self._title_page(front)

    # ---- layout
    def _styles(self):
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name, normal.font.size = "Times New Roman", Pt(11)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 2.0  # double-spaced manuscript for review
        for name, size in (("Heading 1", 13), ("Heading 2", 12), ("Heading 3", 11), ("Title", 16)):
            s = st[name]
            s.font.name, s.font.size, s.font.bold = "Times New Roman", Pt(size), True
            s.font.color.rgb = None
            s.element.rPr.rFonts.set(qn("w:asciiTheme"), "")
            s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(12), Pt(6)
        st["Heading 3"].font.italic = True
        title_pPr = st["Title"].element.get_or_add_pPr()
        for border in title_pPr.findall(qn("w:pBdr")):  # Word's default Title has a coloured rule below it
            title_pPr.remove(border)
        sec = self.doc.sections[0]
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
        self._line_numbers(sec)
        self._page_numbers(sec)

    @staticmethod
    def _line_numbers(sec):
        ln = OxmlElement("w:lnNumType")
        for k, v in (("countBy", "1"), ("restart", "continuous"), ("distance", "283")):
            ln.set(qn(f"w:{k}"), v)
        sec._sectPr.insert(0, ln)

    @staticmethod
    def _page_numbers(sec):
        p = sec.footer.paragraphs[0]
        p.alignment = 1
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), tag)
                run._r.append(fc)
            else:
                it = OxmlElement("w:instrText")
                it.text = text
                run._r.append(it)

    def _new(self, style):
        return self.doc.add_paragraph(style=style)

    def _title_page(self, front):
        self.inline(self._new("Title"), front["title"])
        authors = front["authors"]
        p = self._new("Normal")
        for i, a in enumerate(authors):
            sep = "" if i == 0 else (" and " if i == len(authors) - 1 else ", ")
            p.add_run(sep + a["name"])
            sup = ",".join(str(x) for x in a["affiliations"]) + ("∗" if a.get("corresponding") else "")
            p.add_run(sup).font.superscript = True
        for i, aff in enumerate(front["affiliations"], 1):
            q = self._new("Normal")
            q.add_run(str(i)).font.superscript = True
            q.add_run(aff)
            q.paragraph_format.space_after = Pt(0)
        corr = next(a for a in authors if a.get("corresponding"))
        self.paragraph(f"∗Corresponding author: {corr['name']}, {corr['email']}")
        self.paragraph("**ORCID**")
        for a in authors:
            if a.get("orcid"):
                self.paragraph(f"{a['name']}: https://orcid.org/{a['orcid']}", "List Bullet")
        self.paragraph("**E-mail addresses**")
        for a in authors:
            self.paragraph(f"{a['name']}: {a['email']}", "List Bullet")
        for label in ("contributions", "acknowledgements"):
            if front.get(label):
                self.paragraph(f"**{'Author contributions' if label == 'contributions' else 'Acknowledgements'}** "
                               + front[label].strip())
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        self.inline(self._new("Title"), front["title"])
        self.paragraph("**Abstract** " + front["abstract"].strip())
        self.paragraph("**Keywords** " + " · ".join(front["keywords"]))

    # ---- body
    def number_headings(self, numbers):
        self._numbers = iter(numbers)

    def heading(self, level, text):
        if level == 5:  # unnumbered (References, Statements and Declarations)
            self.inline(self.doc.add_paragraph(style="Heading 1"), text)
        else:
            self.inline(self.doc.add_paragraph(style=f"Heading {level}"), f"{next(self._numbers)} {text}")

    def paragraph(self, text, style="Normal"):
        p = self._new(style)
        self.inline(p, text)
        return p

    def bullet(self, text):
        self.paragraph(text, "List Bullet")

    def figure(self, name, caption, wide):
        from PIL import Image

        self.nfig += 1
        path = FIGURES / f"{name}.png"
        native_in = Image.open(path).size[0] / 300
        p = self._new("Normal")
        p.alignment = 1
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(min(max(native_in, 4.2), TEXT_IN)))
        cap = self._new("Normal")
        cap.paragraph_format.line_spacing = 1.0
        cap.add_run(f"Fig. {self.nfig} ").bold = True
        self.inline(cap, caption)

    def table(self, caption, rows, wide):
        self.ntab += 1
        cap = self._new("Normal")
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.line_spacing = 1.0
        cap.add_run(f"Table {self.ntab} ").bold = True
        self.inline(cap, caption)
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        widths = [Inches(w) for w in self.column_widths(rows, TEXT_IN, char_in=0.075)]
        for i, row in enumerate(rows):
            for j, cell_text in enumerate(row):
                cell = t.cell(i, j)
                cell.width = widths[j]
                para = cell.paragraphs[0]
                para.paragraph_format.line_spacing = 1.0
                para.paragraph_format.space_after = Pt(2)
                self.inline(para, cell_text.strip())
                for r in para.runs:
                    r.font.size = Pt(9.5)
                    r.bold = r.bold or i == 0
            t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        self._rules(t, len(rows))
        self._new("Normal").paragraph_format.space_after = Pt(0)

    def references(self):
        for i, (key, text, manual) in enumerate(self.bib.rendered(), 1):
            p = self._new("Normal")
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.add_run(f"{i}.\t")
            self.inline(p, text)
            for r in p.runs:
                r.font.size = Pt(10)

    def cite(self, keys):
        nums = sorted({self.bib.cite(k) for k in keys})
        groups, start = [], nums[0]
        for a, b in zip(nums, nums[1:] + [None]):
            if b != a + 1:
                groups.append(str(start) if start == a else (f"{start}, {a}" if a == start + 1 else f"{start}–{a}"))
                start = b
        return "[" + ", ".join(groups) + "]"


QUALITY_NAMES = {"Q1": "Q1 Classical solver run by the authors", "Q2": "Q2 Cost of method and baselines",
                 "Q3": "Q3 ≥ 3 runs with dispersion", "Q4": "Q4 Public code"}


def extra_values():
    """Values of the extended analyses (pinnreview.acme_extra snapshot) for the ACME text."""
    x = json.loads(EXTRA.read_text(encoding="utf-8"))
    v = {}
    for field, counts in x["profile"].items():
        for k, c in counts.items():
            v[f"pf_{k}"], v[f"pf_{k}_share"] = c, pct(c / x["n_coded"])
    qp = x["quality_by_period"]
    v["qp_early_years"], v["qp_late_years"] = qp["years"]["early"], qp["years"]["late"]
    v["qp_early_n"], v["qp_late_n"] = qp["Q1"]["early"]["n"], qp["Q1"]["late"]["n"]
    v["qp_min_p"] = f"{min(qp[t]['fisher_p'] for t in QUALITY_NAMES):.2f}"
    cell = lambda d: f"{pct(d['share'])} ({d['yes']}/{d['n']}); {ci_pct(d['ci95'])}"
    v["qp_table"] = "\n".join(f"| {QUALITY_NAMES[t]} | {cell(qp[t]['early'])} | {cell(qp[t]['late'])} | "
                              f"{qp[t]['fisher_p']:.2f} |" for t in QUALITY_NAMES)
    for t in QUALITY_NAMES:
        v[f"qp_{t}_early"], v[f"qp_{t}_late"] = pct(qp[t]["early"]["share"]), pct(qp[t]["late"]["share"])
    v["fronts_table"] = "\n".join(f"| {i} | {f['size']:,} | {int(f['median_year'])} | {f['keywords']} |"
                                   for i, f in enumerate(x["fronts_top"], 1))
    rve = x["residual_vs_error"]
    v["rve_lo"], v["rve_hi"] = f"{min(r['rho'] for r in rve.values()):.2f}", f"{max(r['rho'] for r in rve.values()):.2f}"
    v["rve_p_max"] = f"{max(r['p'] for r in rve.values()):.3f}"
    v["rve_n"] = sum(r["n"] for r in rve.values())
    res = x["residuals"]["final_res"]
    cells = pd.read_csv(TABLES / "rq5_cells.csv").set_index(["problem", "method"])["median_rel_l2"]
    for prob, meth in (("P2", "M0"), ("P2", "M5"), ("P4", "M0"), ("P4", "M2")):
        v[f"res_{prob}_{meth}"] = sci(res[meth][prob])
        v[f"err_{prob}_{meth}"] = sci(cells[(prob, meth)])
    v["m1_stuck"], v["m1_runs"] = x["residuals"]["m1_stuck"], x["residuals"]["m1_runs"]
    return v


def build(pdf=False):
    src = SOURCE.read_text(encoding="utf-8")
    env = Environment(undefined=StrictUndefined, keep_trailing_newline=True,
                      comment_start_string="{##", comment_end_string="##}")
    text = env.from_string(src).render(**values(), **extra_values())
    _, front_raw, body = text.split("---\n", 2)
    front = yaml.safe_load(front_raw)
    words = len(front["abstract"].split())
    if not 150 <= words <= 250:
        raise ValueError(f"abstract has {words} words; ACME asks for 150-250")
    bib = Bibliography(style="springer")
    w = AcmeWriter(front, bib)
    blocks, numbers = resolve_refs_arabic(parse(body))
    w.number_headings(numbers)
    for b in blocks:
        kind = b[0]
        if kind == "h":
            w.heading(b[1], b[2])
        elif kind == "p":
            w.paragraph(b[1])
        elif kind == "li":
            w.bullet(b[1])
        elif kind == "fig":
            w.figure(b[1], b[2], b[4])
        elif kind == "tbl":
            w.table(b[1], b[2], b[4])
        elif kind == "refs":
            w.references()
    BUILD.mkdir(parents=True, exist_ok=True)
    out = BUILD / "manuscript_acme.docx"
    w.doc.save(str(out))
    meta = dict(front, authors=", ".join(a["name"] for a in front["authors"]), keywords="; ".join(front["keywords"]))
    _clean_metadata(out, meta, blind=False)
    manual = [k for k, _, m in bib.rendered() if m]
    print(f"{out.relative_to(ROOT)}: {len(bib.order)} references ({len(manual)} typed by hand), abstract {words} words")
    if pdf:
        export_pdf(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", action="store_true")
    build(pdf=parser.parse_args().pdf)


if __name__ == "__main__":
    main()
