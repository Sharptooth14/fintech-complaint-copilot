"""Fetch selected CFPB regulation sections from the eCFR API and save them as markdown.

    uv run python scripts/fetch_regulations.py [--date 2026-12-17]

Output: corpus/regulations/<section>.md with YAML-style front matter. The files are
committed (US federal regulations are public domain) so ingestion and the retrieval eval
are reproducible without network access.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import httpx
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "corpus" / "regulations"
API = "https://www.ecfr.gov/api/versioner/v1"

EFT = ["checking_savings", "money_transfer"]
# (part, section, regulation label, products)
SECTIONS: list[tuple[str, str, str, list[str]]] = [
    ("1005", "1005.6", "Regulation E", EFT),
    ("1005", "1005.10", "Regulation E", [*EFT, "consumer_loan"]),
    ("1005", "1005.11", "Regulation E", EFT),
    ("1005", "1005.18", "Regulation E", ["money_transfer"]),
    ("1005", "1005.33", "Regulation E", ["money_transfer"]),
    ("1026", "1026.10", "Regulation Z", ["credit_card"]),
    ("1026", "1026.12", "Regulation Z", ["credit_card"]),
    ("1026", "1026.13", "Regulation Z", ["credit_card"]),
    ("1026", "1026.52", "Regulation Z", ["credit_card"]),
    ("1026", "1026.53", "Regulation Z", ["credit_card"]),
    ("1026", "1026.54", "Regulation Z", ["credit_card"]),
    ("1026", "1026.55", "Regulation Z", ["credit_card"]),
    (
        "1041",
        "1041.8",
        "Payday, Vehicle Title, and Certain High-Cost Installment Loans",
        ["consumer_loan"],
    ),
    (
        "1041",
        "1041.9",
        "Payday, Vehicle Title, and Certain High-Cost Installment Loans",
        ["consumer_loan"],
    ),
    ("1006", "1006.6", "Regulation F", ["debt_collection"]),
    ("1006", "1006.14", "Regulation F", ["debt_collection"]),
    ("1006", "1006.18", "Regulation F", ["debt_collection"]),
    ("1006", "1006.34", "Regulation F", ["debt_collection"]),
    ("1006", "1006.38", "Regulation F", ["debt_collection"]),
    ("1022", "1022.42", "Regulation V", ["credit_reporting"]),
    ("1022", "1022.43", "Regulation V", ["credit_reporting"]),
]

_TOP_MARKER = re.compile(r"^\(([a-z])\)\s*$")


def _text(el: etree._Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def section_to_markdown(xml: bytes) -> tuple[str, str]:
    """Return (title, markdown body). Top-level paragraphs (a), (b), ... with an italic
    caption become ``##`` headings so the chunker can split on them."""
    root = etree.fromstring(xml)
    head = root.find("HEAD")
    title = _text(head) if head is not None else root.get("N", "")
    lines: list[str] = [f"# {title}", ""]
    expected = "a"
    for el in root:
        if el.tag in ("HEAD", "CITA"):
            continue
        if el.tag == "P":
            lead = (el.text or "").strip()
            first_i = el.find("I")
            m = _TOP_MARKER.match(lead)
            if m and m.group(1) == expected and first_i is not None:
                caption = _text(first_i).rstrip(".")
                rest = (first_i.tail or "").lstrip("—-. ")
                rest += "".join(
                    etree.tostring(s, method="text", encoding="unicode")
                    for s in first_i.itersiblings()
                )
                lines += [f"## ({expected}) {caption}", ""]
                rest = re.sub(r"\s+", " ", rest).strip()
                if rest:
                    lines += [rest, ""]
                expected = chr(ord(expected) + 1)
                continue
        text = _text(el)
        if text:
            lines += [text, ""]
    return title, "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="eCFR issue date (default: latest)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=60, headers={"Accept-Encoding": "gzip"}) as client:
        date = args.date
        if date is None:
            titles = client.get(f"{API}/titles.json").json()["titles"]
            date = next(t["up_to_date_as_of"] for t in titles if t["number"] == 12)
        for part, section, reg, products in SECTIONS:
            url = f"{API}/full/{date}/title-12.xml"
            resp = client.get(url, params={"part": part, "section": section})
            resp.raise_for_status()
            title, body = section_to_markdown(resp.content)
            front = "\n".join(
                [
                    "---",
                    f"doc_id: cfr-{section}",
                    f'title: "{title}"',
                    f'regulation: "{reg}"',
                    "source: cfpb_reg",
                    f"products: [{', '.join(products)}]",
                    f"citation: 12 CFR {section}",
                    f"source_url: https://www.ecfr.gov/current/title-12/section-{section}",
                    f"ecfr_date: {date}",
                    "---",
                    "",
                ]
            )
            path = OUT / f"cfr-{section}.md"
            path.write_text(front + body)
            print(f"{section:10} {len(body.split()):6} words  {title[:70]}")


if __name__ == "__main__":
    main()
