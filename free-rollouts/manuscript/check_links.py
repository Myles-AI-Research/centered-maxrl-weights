"""Verify every reference target, internal destination and external URI in the PDF."""
from pathlib import Path
from pypdf import PdfReader
import re

root = Path(__file__).resolve().parent
r = PdfReader(root/"paper.pdf")
tex = "".join(f.read_text(encoding="utf8") for f in root.glob("*.tex"))
uris = set(re.findall(r"\\href\{([^}]+)\}", tex))
keys = set(re.findall(r"\\bibitem\[.*?\]\{(.*?)\}", tex))
dest = r.named_destinations
targets, links = set(), set()
if r.metadata.author:
    raise ValueError("Unexpected author")
count = 0
for p in r.pages:
    for a in p.get("/Annots", []):
        obj = a.get_object()
        if obj.get("/Subtype") != "/Link":
            continue
        action = obj["/A"]
        if action["/S"] == "/URI":
            links.add(action["/URI"])
        elif action["/S"] == "/GoTo":
            name = action["/D"]
            if name not in dest or r.get_destination_page_number(dest[name]) < 0:
                raise ValueError(name)
            count += 1
            if name.startswith("cite."):
                targets.add(name[5:])
        else:
            raise ValueError(action)
if not keys or not uris or keys != targets or links != uris:
    raise ValueError((keys ^ targets, links ^ uris))
print(len(r.pages), "pages,", count, "internal links,", len(keys),
      "cited references,", len(links), "distinct external URIs. Author field empty.")

