"""Generate realistic multi-page college policy PDFs for CAMPUSOS.

Includes explicit Version, Publication Date, Effective Date, and Section headings
plus intentional conflicts between Attendance_Policy_2025.pdf and Attendance_Policy_2026.pdf
and fee/re-evaluation amendments.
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
    return {
        "title": ParagraphStyle("DocTitle", parent=styles["Heading1"], fontSize=15, spaceAfter=6),
        "meta": ParagraphStyle("DocMeta", parent=styles["Normal"], fontSize=9, textColor="#444444", spaceAfter=14),
        "section": ParagraphStyle("SectionHeading", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=6),
        "body": ParagraphStyle("BodyTextCustom", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=8),
    }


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
    story = [Paragraph(doc_title, styles["title"]), Paragraph(metadata_line, styles["meta"])]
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
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove legacy sample filenames if present
    legacy_names = [
        "academic_attendance_handbook_2025.pdf",
        "circular_2026_attendance_amendment.pdf",
        "fees_and_scholarships_policy_2026.pdf",
        "circular_2026_fee_and_reeval_amendment.pdf",
        "library_rules_and_circulation_2026.pdf",
    ]
    for old_name in legacy_names:
        old_path = DOCS_DIR / old_name
        if old_path.exists():
            old_path.unlink()

    docs = [
        (
            "Attendance_Policy_2025.pdf",
            "Institute Academic Attendance Policy (2025 Edition)",
            "Version: 2025.1 | Publication Date: 2025-06-15 | Effective Date: 2025-07-01 | Authority: Office of Academic Affairs",
            [
                [
                    (
                        "Section 1.1 Minimum Semester Attendance (75%)",
                        [
                            "All undergraduate and postgraduate students must maintain at least 75% attendance "
                            "in each registered theory and laboratory course to appear in end-semester examinations.",
                            "Approved inter-collegiate sports or technical representation qualifies for Duty Leave up "
                            "to 5 instructional days per semester with Faculty Advisor endorsement.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 1.2 Medical Condonation Band (65% to 74%)",
                        [
                            "Students whose attendance falls between 65% and 74% due to hospitalization or documented "
                            "medical illness may apply for attendance condonation within 7 working days of resuming classes.",
                            "With Dean of Academics approval and Campus Medical Officer certification, students in the "
                            "65%-74% band are permitted to write end-semester examinations. Attendance below 65% is barred.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "Attendance_Policy_2026.pdf",
            "Revised Attendance & Examination Debarment Circular (AY 2026-27)",
            "Version: 2026.1 | Publication Date: 2026-07-20 | Effective Date: 2026-08-01 | Authority: Academic Council Standing Committee",
            [
                [
                    (
                        "Section 1.1 Mandatory 80% Attendance Requirement",
                        [
                            "Effective Autumn Semester 2026, the minimum attendance requirement across all core "
                            "engineering, laboratory, and studio courses is raised to 80%.",
                        ],
                    ),
                    (
                        "Section 1.2 Strict Debarment Below 75% Attendance",
                        [
                            "Under the revised 2026 attendance framework, students with less than 75% attendance "
                            "are strictly debarred from writing end-semester examinations; medical condonation is only "
                            "considered between 75% and 79% for 80%-threshold courses.",
                            "Note: Transitional applicability to cohorts admitted under Attendance_Policy_2025.pdf "
                            "remains under Academic Senate review; borderline cases between 65% and 74% must be "
                            "escalated to Academic Affairs staff for formal determination.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "Examination_Rules_2026.pdf",
            "Controller of Examinations Handbook & Circulars (2026)",
            "Version: 2026.2 | Publication Date: 2026-09-01 | Effective Date: 2026-09-15 | Authority: Controller of Examinations",
            [
                [
                    (
                        "Section 2.1 Examination Eligibility and Hall Ticket Rules",
                        [
                            "Digital hall tickets are released 5 days before examinations to students who satisfy "
                            "attendance eligibility and have zero pending tuition, hostel, or library dues.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 2.2 Re-evaluation Tariff & Supplementary Examinations",
                        [
                            "Students may apply for answer-script re-evaluation within 10 working days of result "
                            "publication. Note: While the baseline handbook lists INR 500 per paper, Office Order "
                            "COE/2026/09 revised the re-evaluation fee to INR 1,000 per paper effective October 2026; "
                            "claims citing the older INR 500 rate require Accounts confirmation.",
                            "Supplementary Examinations are conducted in June/July at INR 1,200 per paper.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "Fees_and_Scholarships_2026.pdf",
            "Campus Finance, Tuition Deadlines & Scholarships Policy (2026)",
            "Version: 2026.1 | Publication Date: 2026-06-10 | Effective Date: 2026-06-15 | Authority: Office of Finance & Accounts",
            [
                [
                    (
                        "Section 3.1 Semester Fee Deadlines and Late Penalty",
                        [
                            "Tuition fees are due August 15 (Autumn) and January 15 (Spring). Late payments incur "
                            "a penalty of INR 500 per week up to 4 weeks, after which course registration is suspended.",
                            "Exception Notice (FIN/2026/09): Students with a verified pending government scholarship "
                            "acknowledgement uploaded to Accounts receive a temporary late-fee waiver through November 30, 2026.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 3.2 Tuition Refund & Merit Scholarships",
                        [
                            "Withdrawals before classes begin receive 100% refund minus INR 1,000 processing charge; "
                            "withdrawals within 15 calendar days qualify for 50% refund; 0% thereafter.",
                            "Merit scholarships cover 50% of tuition for students maintaining CGPA >= 8.0 with no backlogs.",
                        ],
                    ),
                ],
            ],
        ),
        (
            "Library_Circulation_Rules_2026.pdf",
            "Central Library Circulation, Fines & Digital Access Rules (2026)",
            "Version: 2026.1 | Publication Date: 2026-06-25 | Effective Date: 2026-07-01 | Authority: Chief Librarian",
            [
                [
                    (
                        "Section 4.1 Borrowing Privileges and Loan Periods",
                        [
                            "Undergraduate students may borrow up to 4 books simultaneously for 14 days. "
                            "Postgraduate students and PhD scholars may borrow up to 6 books for 21 days.",
                            "Up to 2 online renewals are allowed if no hold is placed. Reference and reserve items "
                            "are issued overnight only between 8:00 PM and 9:00 AM.",
                        ],
                    ),
                ],
                [
                    (
                        "Section 4.2 Overdue Fines, Lost Books & Digital Library",
                        [
                            "Overdue general-circulation books incur a fine of INR 5 per day per volume. "
                            "Overnight reserve items returned after 9:00 AM incur INR 25 per hour.",
                            "Lost books must be replaced with the latest print edition plus a INR 250 processing fee. "
                            "Off-campus access to IEEE Xplore, SpringerLink, and ACM Digital Library is available 24/7 via SSO.",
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
