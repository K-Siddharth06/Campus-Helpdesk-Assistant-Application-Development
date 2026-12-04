"""Generate realistic multi-page college policy PDFs with explicit pages and sections.

Includes intentional conflicting circulars across attendance, exams, and fees
to test RAG citation accuracy, A2A specialist conflict detection, and HITL escalation.
"""

from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "data" / "documents"


def build_styles():
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=15,
        spaceAfter=6,
    )
    meta = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor="#444444",
        spaceAfter=14,
    )
    section = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )
    return {"title": title, "meta": meta, "section": section, "body": body}


def create_pdf(filename: str, doc_title: str, metadata_line: str, pages: list[list[tuple[str, list[str]]]]) -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DOCS_DIR / filename
    styles = build_styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        rightMargin=0.85 * inch,
        leftMargin=0.85 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=doc_title,
    )

    story = [
        Paragraph(doc_title, styles["title"]),
        Paragraph(metadata_line, styles["meta"]),
    ]

    for page_idx, sections in enumerate(pages):
        if page_idx > 0:
            story.append(PageBreak())
        for heading, paragraphs in sections:
            story.append(Paragraph(heading, styles["section"]))
            for text in paragraphs:
                story.append(Paragraph(text, styles["body"]))
            story.append(Spacer(1, 6))

    doc.build(story)
    return output_path


def main() -> None:
    docs = [
        (
            "academic_attendance_handbook_2025.pdf",
            "National Institute of Technology - Academic & Examination Handbook (2025 Edition)",
            "Document ID: ACAD-HB-2025 | Effective Date: 2025-07-01 | Authority: Office of Academic Affairs",
            [
                [
                    (
                        "Section 1.1 General Attendance Requirement",
                        [
                            "All undergraduate and postgraduate students must maintain a minimum of 75% attendance "
                            "in each registered theory and laboratory course during a semester.",
                            "Attendance is computed from the first scheduled instructional day through the last working day "
                            "of the semester as notified in the Academic Calendar. Participation in university-approved "
                            "inter-collegiate sports or technical symposia may be counted as Duty Leave up to a maximum "
                            "of 5 instructional days per semester with prior Faculty Advisor endorsement.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 1.2 Medical Condonation and Shortfall Policy",
                        [
                            "Students whose attendance in a course falls between 65% and 74% solely due to prolonged "
                            "hospitalization, surgery, or contagious medical illness may apply for attendance condonation.",
                            "The condonation application must be submitted within 7 working days of resuming classes, "
                            "accompanied by an original hospital discharge summary and certification from the Campus "
                            "Medical Officer, and requires formal approval from the Dean of Academics. Under this handbook, "
                            "no student with less than 65% attendance shall be eligible for condonation.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 2.1 Examination Eligibility and Hall Ticket Issuance",
                        [
                            "End-semester examination hall tickets are generated electronically 5 days prior to the "
                            "commencement of examinations. Eligibility requires (a) at least 75% attendance or an "
                            "approved Section 1.2 condonation, and (b) zero outstanding tuition, hostel, or library dues.",
                        ],
                    ),
                    (
                        "Section 2.2 Re-evaluation and Supplementary Examinations",
                        [
                            "Students dissatisfied with their end-semester theory marks may apply for answer-script "
                            "re-evaluation within 10 working days of result publication by paying a re-evaluation fee "
                            "of INR 500 per paper.",
                            "Students who fail a course or were absent on approved medical grounds may register for "
                            "the Supplementary Examination conducted in June/July at a registration fee of INR 1,200 per paper.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "circular_2026_attendance_amendment.pdf",
            "Circular No. ACAD/2026/14: Revised Attendance & Condonation Rules",
            "Document ID: ACAD/2026/14 | Effective Date: 2026-08-01 | Authority: Academic Council Standing Committee",
            [
                [
                    (
                        "Section 1.1 Mandatory 80% Threshold for Laboratory and Studio Courses",
                        [
                            "In partial modification of the Academic & Examination Handbook (2025 Edition), the minimum "
                            "attendance requirement for all laboratory-intensive, clinical, and design studio courses "
                            "is increased from 75% to 80% effective Autumn Semester 2026.",
                        ],
                    ),
                    (
                        "Section 1.2 Revised Medical Condonation Floor (70%)",
                        [
                            "For Autumn Semester 2026 onward, medical condonation may only be considered for students "
                            "whose attendance is at least 70% (70% to 79% for laboratory courses; 70% to 74% for theory). "
                            "Students falling below 70% attendance are strictly detained regardless of medical grounds.",
                            "Note: Clarification from the Academic Senate is still pending on whether students admitted "
                            "prior to 2025 remain governed by the earlier 65% medical condonation floor in Section 1.2 "
                            "of the 2025 Handbook. Any borderline case between 65% and 70% must be escalated to Academic "
                            "Affairs staff for individual determination.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "fees_and_scholarships_policy_2026.pdf",
            "Campus Finance & Student Accounts Policy (AY 2026-27)",
            "Document ID: FIN-POL-2026 | Effective Date: 2026-06-15 | Authority: Office of Finance & Accounts",
            [
                [
                    (
                        "Section 3.1 Semester Tuition Deadlines and Late Fee Penalties",
                        [
                            "Semester tuition and academic fees must be remitted on or before August 15 for the Autumn "
                            "semester and January 15 for the Spring semester via the student ERP portal.",
                            "Payments made after the due date attract a mandatory late fee of INR 500 per week (or part "
                            "thereof) for up to 4 weeks. Accounts remaining unpaid beyond 4 weeks incur temporary "
                            "course registration suspension and withholding of examination hall tickets.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 3.2 Tuition Refund and Withdrawal Schedule",
                        [
                            "Students formally withdrawing before the first day of instruction receive a 100% tuition "
                            "refund minus an administrative processing charge of INR 1,000. Withdrawals within 15 "
                            "calendar days of instruction start qualify for a 50% tuition refund. No tuition refund is "
                            "permitted after 15 days.",
                        ],
                    ),
                    (
                        "Section 3.3 Merit and Means Scholarships",
                        [
                            "Institutional merit scholarships cover 50% of tuition fees for students maintaining a "
                            "minimum CGPA of 8.0 with no active disciplinary or academic backlog records. Scholarship "
                            "awards are adjusted directly against the semester fee ledger.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "circular_2026_fee_and_reeval_amendment.pdf",
            "Circular No. FIN/2026/09: Late Fee Relief & Revised Re-evaluation Tariff",
            "Document ID: FIN/2026/09 | Effective Date: 2026-09-15 | Authority: Finance Committee & Controller of Examinations",
            [
                [
                    (
                        "Section 3.1 Conditional Late-Fee Waiver for Scholarship Applicants",
                        [
                            "Due to delays in state and central government scholarship portals, the INR 500/week late "
                            "fee penalty stipulated in Section 3.1 of the Campus Finance Policy (FIN-POL-2026) is "
                            "temporarily waived through November 30, 2026 for students who upload a verified pending "
                            "scholarship acknowledgement receipt to the Accounts Office.",
                            "However, self-financed students without an approved scholarship acknowledgement remain "
                            "subject to the standard INR 500/week late penalty.",
                        ],
                    ),
                    (
                        "Section 2.2 Revised Examination Re-evaluation Fee",
                        [
                            "With immediate effect from October 2026 examinations, the answer-script re-evaluation fee "
                            "is revised to INR 1,000 per paper (superseding the INR 500 per paper tariff mentioned in "
                            "Section 2.2 of the 2025 Academic Handbook). Applications must be accompanied by online "
                            "receipt confirmation. Supplementary examination fees are under separate review.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "library_rules_and_circulation_2026.pdf",
            "Central Library Rules, Circulation & Digital Access Policy (2026)",
            "Document ID: LIB-POL-2026 | Effective Date: 2026-07-01 | Authority: Chief Librarian & Library Committee",
            [
                [
                    (
                        "Section 4.1 Borrowing Limits and Loan Periods",
                        [
                            "Undergraduate students may borrow up to 4 books simultaneously for a loan period of 14 days. "
                            "Postgraduate students and PhD scholars may borrow up to 6 books for a loan period of 21 days.",
                            "Up to two renewals are permitted online if no other user has placed a hold on the title. "
                            "Reference books, bound periodicals, and course-reserve textbooks are strictly for "
                            "in-library consultation or overnight issue between 8:00 PM and 9:00 AM.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 4.2 Overdue Fines, Lost Books, and Remote Digital Access",
                        [
                            "Overdue general-circulation books incur a fine of INR 5 per day per volume. Overnight "
                            "reserve items returned after 9:00 AM incur a fine of INR 25 per hour.",
                            "If a borrowed book is lost or damaged beyond repair, the borrower must replace it with "
                            "the latest print edition of the same title plus pay a cataloging and processing fee of "
                            "INR 250. Remote off-campus access to IEEE Xplore, SpringerLink, and ACM Digital Library "
                            "is available 24/7 via institutional SSO login.",
                        ],
                    ),
                ],
            ],
        ),
    ]

    for filename, title, meta, pages in docs:
        path = create_pdf(filename, title, meta, pages)
        print(f"Created {path} ({len(pages)} page(s))")


if __name__ == "__main__":
    main()
