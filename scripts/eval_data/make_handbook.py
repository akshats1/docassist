"""Generate the 20-page evaluation handbook (made-up content, safe to publish).

It is deliberately harder than the 5-page sample manual, like real documents are:
- a running header and footer on every page (the same noise words in every chunk),
- overlapping topics: different inspection deadlines (4 h / 8 h / 24 h), "8D" and "24 hours" in several sections,
- longer pages, so most pages split into more than one chunk.

Needs reportlab, which the app itself does not use:
    pip install reportlab && python scripts/eval_data/make_handbook.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate

OUT = Path(__file__).parent / "handbook.pdf"
HEADER = "Northwind Components · Quality and Operations Handbook QOH-02 · Rev C"
FOOTER = "Page {page} of 20 · Controlled copy: printed copies are uncontrolled"

PAGES = [
    (
        "1. Purpose and scope",
        "This handbook defines how Northwind Components controls the quality of purchased parts and materials, from "
        "the moment a delivery arrives at the receiving dock until the material is released to production. It applies "
        "to all three sites and to every supplier of production material. Service providers such as cleaning or "
        "catering are out of scope. Questions about this handbook go to the Quality Assurance (QA) manager. Where a "
        "customer contract asks for stricter rules than this handbook, the customer contract wins. Each section "
        "names the role responsible for it; when no role is named, the QA manager is responsible.",
    ),
    (
        "2. Roles and responsibilities",
        "The QA manager owns this handbook, approves deviations and signs off supplier disengagement. The Supplier "
        "Quality Engineer (SQE) is the first contact for suppliers, leads corrective action reviews and visits "
        "suppliers with open problems. Receiving inspectors perform the incoming checks described in sections 3 to 6 "
        "and record the results in the quality system. The Material Review Board (MRB) is made up of the QA manager, "
        "the SQE, a production engineer and the responsible buyer. Buyers place orders only with approved suppliers "
        "and pass every quality complaint to the SQE within one working day.",
    ),
    (
        "3. Receiving inspection: electronic components",
        "Electronic components must be inspected within 8 hours of arrival, because many of them are sensitive to "
        "moisture and static. They may only be unpacked at ESD-protected workstations: the inspector wears a grounded "
        "wrist strap, works on a grounded mat, and the room humidity is kept between 30 and 60 percent. Moisture "
        "sensitive devices are checked against the humidity indicator card in the bag; if the card shows that the "
        "limit was exceeded, the parts are baked before use. Reels and trays keep their original labels so that the "
        "lot can be traced. Components with bent leads or damaged packaging are rejected.",
    ),
    (
        "4. Receiving inspection: mechanical parts",
        "Mechanical parts such as brackets, housings and machined shafts are inspected within 24 hours of arrival. "
        "Dimensions are checked against the current drawing with calibrated gauges, and the surface finish is "
        "compared with the approved sample. New part numbers, and parts from a new supplier, need a first article "
        "inspection report before the first lot is released. The acceptance quality limit (AQL) is 1.0 for major "
        "defects and 2.5 for minor defects. Parts that fail only a cosmetic check may be released by the MRB.",
    ),
    (
        "5. Receiving inspection: chemicals and adhesives",
        "Chemicals, adhesives and coatings are inspected within 4 hours of arrival, because some must be moved to "
        "cold storage quickly. The inspector checks that a current Safety Data Sheet (SDS) is on file and that the "
        "container labels match the order. The remaining shelf life must be at least 6 months; deliveries with less "
        "are rejected unless the buyer confirms that the material will be used in time. The storage temperature is "
        "logged twice a day, and containers are used first-in, first-out.",
    ),
    (
        "6. Sampling plans",
        "Sample sizes follow ANSI/ASQ Z1.4 at general inspection level II, normal inspection. Inspection switches to "
        "tightened inspection when 2 of 5 consecutive lots from the same supplier are rejected, and returns to "
        "normal after 5 consecutive lots are accepted under tightened inspection. Reduced inspection, with smaller "
        "samples, is allowed after 10 consecutive accepted lots, but only with the QA manager's approval. The "
        "sampling level in use is printed on every inspection record.",
    ),
    (
        "7. Nonconforming material: identification and quarantine",
        "A lot is rejected when the number of defects is higher than the acceptance number for its sample size. "
        "Rejected lots are moved to the locked quarantine area within 1 hour. Safety-critical parts receive a red "
        "tag; all other nonconforming material receives an orange HOLD tag. The tag records the part number, the lot "
        "number, the reason for rejection and the inspector's name. Nobody may remove material from quarantine "
        "without a written MRB decision.",
    ),
    (
        "8. Material Review Board",
        "The Material Review Board meets every Tuesday to decide what happens to quarantined material. Safety-critical "
        "items are reviewed within 24 hours in an extra meeting instead of waiting for Tuesday. Possible decisions are "
        "return to supplier, rework, scrap, or use-as-is. A use-as-is decision for a safety-critical part also needs "
        "the customer's written approval. Every decision is recorded in the quality system within 2 working days, "
        "together with the cost of the nonconformance.",
    ),
    (
        "9. Supplier notification and returns",
        "The SQE notifies the supplier within 48 hours of a rejection, with photos and the inspection record. The "
        "supplier must issue a return material authorization (RMA) within 5 working days; without an RMA the parts "
        "are scrapped at the supplier's cost. Returned parts travel at the supplier's expense, and the buyer requests "
        "a credit note within 30 days of the return.",
    ),
    (
        "10. Corrective action (CAPA): containment and root cause",
        "A corrective and preventive action (CAPA) is opened for every rejected lot and for every customer complaint "
        "that is linked to a purchased part. The supplier must put containment in place within 2 working days: stock "
        "at the supplier, in transit and at Northwind is sorted or blocked. The supplier then sends a full 8D report, "
        "with the root cause and the permanent fix, within 30 days.",
    ),
    (
        "11. Corrective action: verification and closure",
        "A CAPA is closed only after 3 consecutive lots with the permanent fix pass incoming inspection. An "
        "effectiveness check is done 90 days after closure by reviewing all lots received since. If the same defect "
        "comes back within 12 months, the CAPA is reopened and the supplier's scorecard loses 10 points for that "
        "month.",
    ),
    (
        "12. Calibration of measuring equipment",
        "Gauges and calipers are calibrated every 6 months, torque tools every 3 months, and the coordinate measuring "
        "machine (CMM) once a year by an accredited laboratory. Each instrument carries a label with its next "
        "calibration date, and instruments past that date may not be used. If an instrument is found out of "
        "tolerance, every part measured with it since its last good calibration is reviewed.",
    ),
    (
        "13. Document control",
        "Procedures and work instructions are changed through a change request in the document system. A new "
        "revision becomes valid only when the QA manager approves it. Obsolete paper copies must be removed from the "
        "shop floor and destroyed within 7 days of a new revision. Only the electronic version is controlled.",
    ),
    (
        "14. Training and qualification",
        "New receiving inspectors complete 40 hours of training, including supervised inspections, before they work "
        "alone. Every inspector takes an 8-hour refresher course each year and repeats ESD training annually. "
        "Inspectors who have not inspected a part family for 12 months are re-qualified before they inspect it again. "
        "Training records are kept in the HR system.",
    ),
    (
        "15. Customer complaints",
        "Customer complaints are acknowledged within 24 hours of receipt, even if the investigation has not started. "
        "Containment at Northwind and at the customer's site must be in place within 1 working day. The customer "
        "receives an 8D report within 10 working days. If the root cause lies with a supplier, the SQE opens a "
        "supplier CAPA as described in section 10.",
    ),
    (
        "16. Supplier scorecard",
        "Every supplier receives a monthly scorecard from 0 to 100 points. Quality counts for 50 percent, on-time "
        "delivery for 30 percent and responsiveness for 20 percent. The quality target is fewer than 500 defective "
        "parts per million (PPM). Scorecards are shared with suppliers by the 10th of the following month.",
    ),
    (
        "17. Supplier probation and development",
        "A supplier whose score stays below 70 for two consecutive months is put on probation: it receives a "
        "development plan and extra incoming inspection. If the score stays below 60 for three months, purchasing "
        "and QA start a disengagement review. Suppliers scoring above 90 for 6 months in a row become eligible for "
        "reduced inspection.",
    ),
    (
        "18. Audits",
        "Every supplier is audited on site every 2 years. High-risk suppliers, such as single sources or suppliers of "
        "safety-critical parts, are audited every year. New suppliers are audited before their first order. "
        "Northwind's own quality system is checked by internal audits every quarter.",
    ),
    (
        "19. Records and retention",
        "Inspection records are kept for 7 years and calibration records for 5 years. Training records are kept for "
        "3 years after an employee leaves. All electronic quality records are backed up every night, and a restore is "
        "tested twice a year.",
    ),
    (
        "20. Glossary",
        "AQL: acceptable quality limit. CAPA: corrective and preventive action. CMM: coordinate measuring machine. "
        "ESD: electrostatic discharge. MRB: Material Review Board, the team that decides what happens to "
        "nonconforming material. PPM: parts per million. RMA: return material authorization. SDS: safety data sheet. "
        "8D: an eight-step problem-solving report.",
    ),
]


def main() -> None:
    """Write handbook.pdf: one section per page, with a running header and footer like real documents."""
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=14, leading=18, spaceAfter=10)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=15)

    def decorate(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(56, A4[1] - 40, HEADER)
        canvas.drawString(56, 36, FOOTER.format(page=doc.page))
        canvas.restoreState()

    story = []
    for i, (heading, text) in enumerate(PAGES):
        story += [Paragraph(heading, title), Paragraph(text, body)]
        if i < len(PAGES) - 1:
            from reportlab.platypus import PageBreak

            story.append(PageBreak())
    SimpleDocTemplate(str(OUT), pagesize=A4, topMargin=70, bottomMargin=60).build(
        story, onFirstPage=decorate, onLaterPages=decorate
    )
    print(f"wrote {OUT} ({len(PAGES)} pages)")


if __name__ == "__main__":
    main()
