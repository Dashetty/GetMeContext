"""Generate the evaluation corpus as real PDFs.

The fixtures are generated rather than downloaded so the repository carries no
third-party content and the text is known exactly — which is what makes the
page-level assertions in ``golden.json`` verifiable.

Sixteen pages across two documents, with deliberate near-miss material (leave
carry-over vs travel per-diem, token expiry vs idempotency window) so that a
retriever has to be right about the *page*, not merely the document. With
``top_k=5`` over sixteen pages, recall is a real measurement.

Run from the project root::

    python -m eval.corpus.build_corpus

Everything written here is fake. "Orbit Labs" and the "Atlas API" do not exist.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

# Page text per document. One list entry per page; each entry may span lines.
CORPUS: dict[str, list[list[str]]] = {
    "orbit-handbook.pdf": [
        [
            "Orbit Labs Employee Handbook",
            "Chapter 1: Joining",
            "New employees start on the first Monday of the month.",
            "The probation period is 90 days for every role.",
            "Equipment is issued on day one by the IT desk.",
        ],
        [
            "Chapter 2: Leave",
            "Employees receive 24 days of annual leave per calendar year.",
            "Unused leave carries over up to 5 days into the next year.",
            "Sick leave is uncapped but needs a medical note beyond 3 days.",
            "Parental leave is 18 weeks at full pay for all parents.",
        ],
        [
            "Chapter 3: Expenses",
            "Submit expense receipts within 30 days of the purchase date.",
            "Receipts older than 30 days require finance director approval.",
            "Managers may approve individual expenses up to 500 USD.",
            "Anything above 500 USD needs two approvers.",
        ],
        [
            "Chapter 4: Travel",
            "Book travel at least 14 days in advance where possible.",
            "The daily per-diem while travelling is 60 USD.",
            "Keep every receipt for travel claims.",
            "Prefer rail over air for journeys under four hours.",
        ],
        [
            "Chapter 5: Remote work",
            "Employees may work remotely 3 days per week.",
            "Core collaboration hours are 10:00 to 15:00 local time.",
            "A one-off home office stipend of 400 USD is available.",
            "Remote work from another country needs tax review.",
        ],
        [
            "Chapter 6: Security",
            "Laptops use full disk encryption and a screen lock of 5 minutes.",
            "Passwords must be at least 16 characters and unique per system.",
            "Report a lost device or suspected incident within 1 hour.",
            "Hardware keys are required for administrative access.",
        ],
        [
            "Chapter 7: Performance",
            "Performance reviews happen twice a year.",
            "Promotion cycles run in March and September.",
            "Goals are recorded in the planning tool each quarter.",
            "Peer feedback is collected before every review.",
        ],
        [
            "Chapter 8: Leaving",
            "The notice period is 30 days for all employees.",
            "Return all equipment within 5 days of the last working day.",
            "Final pay arrives in the next regular payroll cycle.",
            "Access to internal systems ends on the last working day.",
        ],
    ],
    "atlas-api-spec.pdf": [
        [
            "Atlas API Specification",
            "Section 1: Overview",
            "All requests use HTTPS against https://api.atlas.example/v2.",
            "Authenticate with a bearer token in the Authorization header.",
            "Access tokens expire 60 minutes after they are issued.",
        ],
        [
            "Section 2: Rate limits",
            "Each tenant may issue 600 requests per minute.",
            "Exceeding the limit returns HTTP 429 with a Retry-After header.",
            "Clients must back off exponentially and retry at most 5 times.",
            "Sustained abuse results in a 24 hour block on the tenant.",
        ],
        [
            "Section 3: Webhooks",
            "Webhooks are retried 3 times over a 24 hour window.",
            "Every payload is signed with HMAC-SHA256.",
            "The signature travels in the X-Atlas-Signature header.",
            "Verify the signature before trusting any payload.",
        ],
        [
            "Section 4: Pagination",
            "Listing endpoints use cursor pagination, not offsets.",
            "The limit parameter defaults to 50 items.",
            "The largest permitted limit is 200 items.",
            "Pass next_cursor to fetch the following page.",
        ],
        [
            "Section 5: Errors",
            "Errors are returned as application/problem+json.",
            "Validation failures return 422 with a field level detail.",
            "Every response carries a request_id for support.",
            "Never retry a 400 or a 422.",
        ],
        [
            "Section 6: Idempotency",
            "Send an Idempotency-Key header to make writes safe to repeat.",
            "Keys are remembered for a 24 hour window.",
            "Replaying a key returns the original response.",
            "Reusing a key with a different body returns 409.",
        ],
        [
            "Section 7: Versioning",
            "The v2 surface is stable for the life of the major version.",
            "Breaking changes ship only in a new major version.",
            "Each major version is supported for 12 months after its successor.",
            "Deprecations are announced at least 6 months ahead.",
        ],
        [
            "Section 8: SDKs and support",
            "Official SDKs exist for Python, Node, and Go.",
            "The status page reports incidents within 15 minutes.",
            "Support is reachable at support@atlas.example.",
            "Include the request_id when filing a support ticket.",
        ],
    ],
}


def build_pdf(path: Path, pages: list[list[str]]) -> None:
    """Write a minimal, valid PDF with extractable text (Helvetica, 12pt)."""
    objects: list[str | None] = []

    def add(body: str | None) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(None)
    pages_root = add(None)

    page_ids: list[tuple[int, int]] = []
    for lines in pages:
        ops = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in lines:
            escaped = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            ops.append(f"({escaped}) Tj")
            ops.append("T*")
        ops.append("ET")
        content = "\n".join(ops)
        stream_id = add(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
        page_id = add(None)
        page_ids.append((page_id, stream_id))

    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_root} 0 R >>"
    kids = " ".join(f"{page_id} 0 R" for page_id, _ in page_ids)
    objects[pages_root - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"

    for page_id, stream_id in page_ids:
        objects[page_id - 1] = (
            f"<< /Type /Page /Parent {pages_root} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 "
            f"/BaseFont /Helvetica >> >> >> /Contents {stream_id} 0 R >>"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n{body}\nendobj\n".encode()

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()

    path.write_bytes(bytes(out))


def main() -> None:
    for name, pages in CORPUS.items():
        target = HERE / name
        build_pdf(target, pages)
        print(f"wrote {target.relative_to(HERE.parent.parent)} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
