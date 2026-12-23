# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.
"""Export the reviewed Orion report with Pandoc, pdfLaTeX and Poppler, off the CI path."""

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]).resolve()
main = (src / "main.tex").read_text()
appendix = (src / "appendix.tex").read_text()
bbl = (src / "main.bbl").read_text()
assets = root / "public/paper/figures"
assets.mkdir(parents=True, exist_ok=True)

# Obtain the same numbering that LaTeX assigns to sections, floats and proofs.
with tempfile.TemporaryDirectory() as work:
    for name in ["main.tex", "appendix.tex", "main.bbl"]:
        shutil.copy(src / name, work)
    Path(work, "figures").symlink_to(src / "figures")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=batchmode", "main.tex"],
            cwd=work,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    aux = Path(work, "main.aux").read_text()
labels = dict(re.findall(r"\\newlabel{([^}]+)}{{([^}]+)}", aux))
bib = re.split(
    r"\\bibitem\[.*?\]%?\s*{([^}]+)}",
    bbl.split(r"\end{thebibliography}")[0],
    flags=re.S,
)
refs = {key: i for i, key in enumerate(bib[1::2], 1)}
assert len(refs) == 46

# Convert all fragments in one Pandoc invocation so math remains native MathML.
parts = []
blocks = []


def fragment(tex, inline=True):
    parts.append((tex.strip(), inline))
    return f"ZZPART{len(parts)-1}ZZ"


def block(value):
    blocks.append(value)
    return f"\n\nZZBLOCK{len(blocks)-1}ZZ\n\n"


def field(tex, name):
    """Extract a balanced TeX argument, including inline formatting."""
    start = tex.index("\\" + name + "{") + len(name) + 2
    depth = 1
    for i in range(start, len(tex)):
        if tex[i - 1] != "\\":
            depth += (tex[i] == "{") - (tex[i] == "}")
        if not depth:
            return tex[start:i]
    raise ValueError(name)


def table(tex):
    body = tex.split(r"\toprule")[1].split(r"\bottomrule")[0]
    body = re.sub(r"\\cmidrule\(lr\){.*?}", "", body)
    body = re.sub(
        r"\\shortstack(?:\[c\])?{(.*?)}(?=\s*(?:&|\\\\))",
        lambda m: m[1].replace("\\\\", " "),
        body,
        flags=re.S,
    )
    rows = []
    header = True
    for row in body.split("\\\\"):
        if r"\midrule" in row:
            header = False
            row = row.replace(r"\midrule", "")
        if not row.strip():
            continue
        cells = []
        for cell in re.split(r"(?<!\\)&", row):
            span = re.fullmatch(r"\\multicolumn{(\d+)}{.}{(.*)}", cell.strip(), re.S)
            tag = "th" if header or span else "td"
            attr = f' colspan="{span[1]}"' if span else ""
            cells.append(f"<{tag}{attr}>{fragment(span[2] if span else cell)}</{tag}>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="scroll-table" tabindex="0"><table>'
        + "".join(rows)
        + "</table></div>"
    )


def plot(tex, caption):
    filename = re.search(r"\\includegraphics\[.*?\]{figures/([^}]+).pdf}", tex)[1]
    target = assets / filename
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-singlefile",
            "-scale-to",
            "2100",
            src / f"figures/{filename}.pdf",
            target,
        ],
        check=True,
    )
    # Intrinsic dimensions keep deep links stable as lazy graphics load.
    data = target.with_suffix(".png").read_bytes()
    w, h = (int.from_bytes(data[i : i + 4], "big") for i in [16, 20])
    text = html.escape(caption, quote=True)
    return (
        f'<a class="plot" href="FIGROOT/{filename}.png"><img loading="lazy" '
        f'width="{w}" height="{h}" src="FIGROOT/{filename}.png" alt="{text}"></a>'
    )


def algorithm(tex):
    lines = tex.split(r"\begin{algorithmic}[1]")[1].split(r"\end{algorithmic}")[0]
    lines = lines.replace(r" \EndIf", "\n\\EndIf")
    result = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        s = re.sub(
            r"\\(While|If|For){(.*?)}(?= |$)",
            lambda m: r"\textbf{" + m[1].lower() + "} " + m[2],
            line.strip(),
        )
        for key in ("State", "Return", "EndIf", "EndFor", "EndWhile", "Else"):
            s = s.replace(
                "\\" + key,
                (
                    ""
                    if key == "State"
                    else r"\textbf{" + key.replace("End", "end ").lower() + "}"
                ),
            )
        result.append(f'<li style="padding-left:{depth}em">{fragment(s)}</li>')
    return '<ol class="algorithm">' + "".join(result) + "</ol>"


def panel(m):
    kind, tex = m[1], m[2]
    key = field(tex, "label")
    title = kind.capitalize() + " " + labels[key]
    subs = re.findall(r"\\begin{subfigure}(.*?)\\end{subfigure}", tex, re.S)
    if kind == "table":
        body = table(tex)
    elif kind == "algorithm":
        body = algorithm(tex)
    elif subs:
        body = '<div class="panels">'
        for letter, sub in zip("abcdef", subs, strict=True):
            body += (
                "<div>"
                + plot(sub, title + " (" + letter + ")")
                + f'<p>({letter}) {fragment(field(sub,"caption"))}</p></div>'
            )
        body += "</div>"
    else:
        body = plot(tex, title)
    cap = fragment(field(tex.split(r"\end{subfigure}")[-1], "caption"))
    caption = f"<figcaption><b>{title}.</b> {cap}</figcaption>"
    return block(
        f'<figure id="{key}">'
        + (body + caption if kind == "figure" else caption + body)
        + "</figure>"
    )


tex = (
    main[main.index(r"\section{Introduction}") : main.index(r"\input{appendix}")]
    + appendix
)
tex = re.sub(r"\\begin{(table|figure|algorithm)}(.*?)\\end{\1}", panel, tex, flags=re.S)
tex = re.sub(
    r"\\begin{(proposition|theorem)}\[(.*?)\]\s*\\label{([^}]+)}",
    lambda m: block(
        f'<h4 id="{m[3]}">{m[1].capitalize()} {labels[m[3]]} · {fragment(m[2])}</h4>'
    ),
    tex,
)
tex = re.sub(
    r"\\end{(?:theorem|proposition)}|\\(?:clearpage|FloatBarrier|appendix|begingroup|endgroup)\b|^\\(?:titlespacing|setlength).*$",
    "",
    tex,
    flags=re.M,
)
tex = re.sub(r"\\paragraph{(.*)}", r"\n\n\\textbf{\1} ", tex)
tex = re.sub(r"\\item\[(.*?)\]", r"\\item \1", tex)
tex = re.sub(r"(\\begin{(?:enumerate|itemize)})\[.*?\]", r"\1", tex)
sections = re.split(r"\\section{(.*)}\s*\\label{([^}]+)}", tex)
assert not sections[0].strip(), sections[0][:120]
abstract = main.split(r"Abstract}\par")[1].split("\n" + r"\par")[0]
out = (
    '<section id="abstract"><h2>Abstract</h2>'
    + fragment(abstract, False)
    + "</section>"
)
for name, key, body in zip(sections[1::3], sections[2::3], sections[3::3]):
    num = labels[key]
    count = 0

    def sub(m):
        global count
        count += 1
        ident = m[2] or f"sub-{num}-{count}"
        return block(f'<h3 id="{ident}">{num}.{count} {fragment(m[1])}</h3>')

    body = re.sub(r"\\subsection{(.*)}(?:\s*\\label{([^}]+)})?", sub, body)
    out += f'<section id="{key}"><h2>{num} · {fragment(name)}</h2>{fragment(body,False)}</section>'
out += '<section id="references"><h2>References</h2><ol>'
for key, entry in zip(bib[1::2], bib[2::2]):
    entry = re.sub(
        r"\\(?:bibfield|bibinfo){.*?}|\\newblock|\\urldef\\tempurl|\\tempurl|\\natexlab{}|\\(?:showISBNx|showISSN){.*?}",
        "",
        entry,
    )
    entry = re.sub(
        r"\\showeprint\[arxiv\]{(.*?)}", r"\\url{https://arxiv.org/abs/\1}", entry
    )
    entry = re.sub(r"\\(?:showURL|showarticletitle|shownote|nolinkurl)\b", "", entry)
    out += f'<li id="ref-{refs[key]}">{fragment(entry)}</li>'
out += "</ol></section>"


def md(tex):
    tex = re.sub(r"\\rm (\w+)", r"\\mathrm{\1}", tex)
    macros = dict(
        sys="Orion",
        msv="Microsoft Vamana",
        parlay="ParlayANN",
        diskann="DiskANN",
        vamana="Vamana",
        dav="DiskANN/Vamana",
        jl="JL",
        rabit="RaBitQ",
        kt="l2-kt",
    )
    tex = tex.replace(r"\pcut", r"p_{\mathrm{cut}}").replace(r"\allowbreak ", "")
    tex = re.sub(
        r"\\(sys|msv|parlay|diskann|vamana|dav|jl|rabit|kt)\b(?:{})?",
        lambda m: macros[m[1]],
        tex,
    )
    tex = re.sub(r"\\dataset{(.*?)}", r"{\1}", tex)
    tex = re.sub(r"\\texorpdfstring{(.*?)}{.*?}", r"\1", tex)
    tex = tex.replace(r"\refapp{", r"Appendix~\ref{").replace(r"\urlstyle{rm}", "")
    tex = re.sub(
        r"\\ref{(.*?)}", lambda m: r"\href{#" + m[1] + "}{" + labels[m[1]] + "}", tex
    )

    def cite(m):
        nums = sorted(refs[k.strip()] for k in m[1].split(","))
        return (
            "["
            + ", ".join(r"\href{#ref-" + str(n) + "}{" + str(n) + "}" for n in nums)
            + "]"
        )

    return re.sub(r"\\cite{([^}]+)}", cite, tex)


source = "\n\nZZNEXTZZ\n\n".join(md(s) or "ZZEMPTYZZ" for s, _ in parts)
result = subprocess.run(
    [
        "pandoc",
        "--fail-if-warnings",
        "-f",
        "latex",
        "-t",
        "html5",
        "--mathml",
        "--wrap=none",
    ],
    input=source,
    text=True,
    stdout=subprocess.PIPE,
    check=True,
).stdout
pieces = result.split("<p>ZZNEXTZZ</p>")
assert len(pieces) == len(parts), (len(pieces), len(parts))


def insert(m):
    i = int(m[1])
    piece = pieces[i].strip().replace("ZZEMPTYZZ", "")
    if parts[i][1]:
        piece = piece.removeprefix("<p>").removesuffix("</p>")
    return piece


out = re.sub(r"ZZPART(\d+)ZZ", insert, out)
out = re.sub(r"<p>ZZBLOCK(\d+)ZZ</p>", lambda m: blocks[int(m[1])], out)
out = re.sub(r"ZZPART(\d+)ZZ", insert, out)
out = re.sub(
    r'<annotation encoding="application/x-tex">.*?</annotation>', "", out, flags=re.S
)
# Native MathML boxes can exceed a phone viewport, even inside a paragraph.
out = re.sub(
    r'<math display="(block|inline)".*?</math>',
    lambda m: f'<span class="formula-{m[1]}">{m[0]}</span>',
    out,
    flags=re.S,
)
assert "ZZ" not in out
(root / "src/content/report.html").write_text(out)
