"""Generate high-contrast yellow-and-black CAMPUSOS end-to-end flow diagrams (SVG + PNG)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


SVG_CONTENT = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="920" viewBox="0 0 1280 920" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arr" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L0,6 L9,3 z" fill="#FFD600"/>
    </marker>
    <marker id="arrRed" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L0,6 L9,3 z" fill="#EF4444"/>
    </marker>
    <style>
      .bg { fill: #0A0A0A; }
      .node { fill: #141414; stroke: #FFD600; stroke-width: 2; rx: 10; }
      .a2a { fill: #1A1405; stroke: #F59E0B; stroke-width: 2.5; rx: 10; }
      .hitl { fill: #261604; stroke: #FB923C; stroke-width: 2.5; rx: 10; }
      .n8n { fill: #052216; stroke: #10B981; stroke-width: 2.5; rx: 10; }
      .rej { fill: #2A0A0A; stroke: #EF4444; stroke-width: 2; rx: 10; }
      .store { fill: #111827; stroke: #60A5FA; stroke-width: 2; rx: 8; }
      .h1 { font-size: 21px; font-weight: 800; fill: #FFD600; }
      .t { font-size: 13.5px; font-weight: 700; fill: #F9FAFB; }
      .s { font-size: 11px; fill: #D4D4D8; }
      .e { stroke: #FFD600; stroke-width: 2; fill: none; marker-end: url(#arr); }
      .eRed { stroke: #EF4444; stroke-width: 2; fill: none; marker-end: url(#arrRed); }
      .lbl { font-size: 10.5px; font-weight: 700; fill: #FDE047; }
    </style>
  </defs>
  <rect class="bg" width="1280" height="920"/>
  <text class="h1" x="640" y="38" text-anchor="middle">Campus Helpdesk Assistant: 11-Step Multi-Agent + A2A + HITL + n8n Flow</text>

  <!-- Step 01-03 -->
  <rect class="node" x="40" y="70" width="230" height="74"/>
  <text class="t" x="155" y="98" text-anchor="middle">01. receive_enquiry</text>
  <text class="s" x="155" y="118" text-anchor="middle">Assign ENQ ID + Audit Ledger</text>
  <text class="s" x="155" y="134" text-anchor="middle">LangGraph thread_id = enquiry_id</text>

  <rect class="node" x="330" y="70" width="240" height="74"/>
  <text class="t" x="450" y="98" text-anchor="middle">02. classify_enquiry</text>
  <text class="s" x="450" y="118" text-anchor="middle">Attendance / Exam / Fees / Library</text>
  <text class="s" x="450" y="134" text-anchor="middle">Academic &amp; Admin / Out of Scope</text>

  <rect class="node" x="630" y="70" width="280" height="74"/>
  <text class="t" x="770" y="98" text-anchor="middle">03. retrieve_evidence (ChromaDB)</text>
  <text class="s" x="770" y="118" text-anchor="middle">Cosine Similarity + Keyword Coverage</text>
  <text class="s" x="770" y="134" text-anchor="middle">Insufficient -&gt; Unanswered Vault</text>

  <rect class="store" x="970" y="70" width="270" height="74"/>
  <text class="t" x="1105" y="98" text-anchor="middle">Persistent Stores</text>
  <text class="s" x="1105" y="118" text-anchor="middle">data/chroma_db + kb_manifest.json</text>
  <text class="s" x="1105" y="134" text-anchor="middle">campusos.db + langgraph_checkpoints.db</text>

  <!-- Step 04-08 -->
  <rect class="node" x="630" y="210" width="280" height="82"/>
  <text class="t" x="770" y="238" text-anchor="middle">04. invoke_enquiry_agent (CrewAI 1)</text>
  <text class="s" x="770" y="258" text-anchor="middle">Student Enquiry Analyst</text>
  <text class="s" x="770" y="275" text-anchor="middle">[Source: File, Page X, Section Y] + Flight Log</text>

  <rect class="a2a" x="40" y="210" width="520" height="82"/>
  <text class="t" x="300" y="238" text-anchor="middle">05-06. contact_a2a_specialist (Separate OS Process :8100)</text>
  <text class="s" x="300" y="258" text-anchor="middle">A2A AgentCard (/.well-known/agent-card.json) + JSON-RPC SendMessageRequest</text>
  <text class="s" x="300" y="275" text-anchor="middle">CrewAI Agent 2: analyze_policy_evidence() -&gt; ConflictClause + a2a_specialist.jsonl</text>

  <rect class="node" x="330" y="360" width="580" height="84"/>
  <text class="t" x="620" y="388" text-anchor="middle">07-08. review_response (CrewAI Agent 3: Quality Reviewer)</text>
  <text class="s" x="620" y="408" text-anchor="middle">Claim Verification (SUPPORTED | PARTIAL | UNSUPPORTED) + A2A Findings Audit</text>
  <text class="s" x="620" y="425" text-anchor="middle">Emits: REQUEST_REVISION (capped by MAX_REVISION_CYCLES) | ESCALATE_TO_HUMAN | APPROVE_FOR_HUMAN_REVIEW</text>

  <rect class="node" x="970" y="280" width="270" height="72"/>
  <text class="t" x="1105" y="308" text-anchor="middle">prepare_revision</text>
  <text class="s" x="1105" y="328" text-anchor="middle">Increment revision_count</text>
  <text class="s" x="1105" y="343" text-anchor="middle">Pass feedback -&gt; Enquiry Analyst</text>

  <!-- Step 09 HITL -->
  <rect class="hitl" x="330" y="510" width="580" height="86"/>
  <text class="t" x="620" y="538" text-anchor="middle">09. human_approval_gate (LangGraph interrupt + SqliteSaver)</text>
  <text class="s" x="620" y="558" text-anchor="middle">06 – Approval Desk resumes via Command(resume=...)</text>
  <text class="s" x="620" y="576" text-anchor="middle">4 Actions: APPROVED | EDITED | REQUEST_REVISION | REJECTED</text>

  <!-- 4 Branches -->
  <rect class="rej" x="40" y="665" width="230" height="76"/>
  <text class="t" x="155" y="694" text-anchor="middle">record_rejection</text>
  <text class="s" x="155" y="714" text-anchor="middle">NOT_SENT_REJECTED</text>
  <text class="s" x="155" y="730" text-anchor="middle">Zero email sent -&gt; END</text>

  <rect class="node" x="330" y="665" width="260" height="76"/>
  <text class="t" x="460" y="694" text-anchor="middle">revalidate_edited_response</text>
  <text class="s" x="460" y="714" text-anchor="middle">Re-verify edited claims &amp; citations</text>
  <text class="s" x="460" y="730" text-anchor="middle">against retrieved passages</text>

  <rect class="node" x="650" y="665" width="260" height="76"/>
  <text class="t" x="780" y="694" text-anchor="middle">finalise_response</text>
  <text class="s" x="780" y="714" text-anchor="middle">Confirm APPROVED / EDITED</text>
  <text class="s" x="780" y="730" text-anchor="middle">Log Immutable Audit Ledger</text>

  <!-- Steps 10-11 -->
  <rect class="n8n" x="330" y="805" width="420" height="82"/>
  <text class="t" x="540" y="833" text-anchor="middle">10. trigger_n8n_and_deliver() (:5678)</text>
  <text class="s" x="540" y="853" text-anchor="middle">SHA-256 Idempotency Guard -&gt; n8n Webhook -&gt; IF Verified</text>
  <text class="s" x="540" y="870" text-anchor="middle">Google Sheets Log + SMTP Email -&gt; execution_id &amp; message_id</text>

  <rect class="n8n" x="810" y="805" width="430" height="82"/>
  <text class="t" x="1025" y="833" text-anchor="middle">11. verify_email_receipt_imap()</text>
  <text class="s" x="1025" y="853" text-anchor="middle">Polls Target Mailbox via IMAP4_SSL (Message-ID / X-CampusOS-Enquiry-ID)</text>
  <text class="s" x="1025" y="870" text-anchor="middle">Records VERIFIED only on confirmed inbox arrival</text>

  <!-- Edges -->
  <path class="e" d="M270,107 L330,107"/>
  <path class="e" d="M570,107 L630,107"/>
  <path class="e" d="M770,144 L770,210"/>
  <path class="e" d="M630,251 L560,251"/>
  <path class="e" d="M300,292 L300,402 L330,402"/>
  <path class="e" d="M620,444 L620,510"/>
  <text class="lbl" x="630" y="484">ESCALATE / APPROVE_FOR_HUMAN_REVIEW</text>

  <path class="e" d="M910,382 L1105,382 L1105,352"/>
  <text class="lbl" x="920" y="373">REQUEST_REVISION</text>
  <path class="e" d="M1105,280 L1105,251 L910,251"/>

  <path class="eRed" d="M330,553 L155,553 L155,665"/>
  <text class="lbl" x="165" y="544">REJECTED</text>

  <path class="e" d="M460,596 L460,665"/>
  <text class="lbl" x="470" y="636">EDITED</text>

  <path class="e" d="M780,596 L780,665"/>
  <text class="lbl" x="790" y="636">APPROVED</text>

  <path class="e" d="M910,553 L1105,553 L1105,352"/>
  <text class="lbl" x="935" y="544">REQUEST_REVISION</text>

  <path class="e" d="M590,703 L650,703"/>
  <path class="e" d="M780,741 L780,775 L540,775 L540,805"/>
  <path class="e" d="M750,846 L810,846"/>
</svg>
"""


def render_png(out_path: Path) -> None:
    w, h = 1280, 920
    img = Image.new("RGB", (w, h), "#0A0A0A")
    draw = ImageDraw.Draw(img)
    font_title = ImageFont.load_default()

    boxes = [
        (40, 70, 270, 144, "#FFD600", "01. receive_enquiry", "Assign ENQ ID + Audit Ledger"),
        (330, 70, 570, 144, "#FFD600", "02. classify_enquiry", "Category + Keywords"),
        (630, 70, 910, 144, "#FFD600", "03. retrieve_evidence", "ChromaDB + Keyword Gate"),
        (970, 70, 1240, 144, "#60A5FA", "Persistent Stores", "campusos.db + checkpoints.db"),
        (630, 210, 910, 292, "#FFD600", "04. invoke_enquiry_agent", "CrewAI Agent 1 + Citations"),
        (40, 210, 560, 292, "#F59E0B", "05-06. A2A Policy Specialist (:8100)", "AgentCard + JSON-RPC + ConflictClause"),
        (330, 360, 910, 444, "#FFD600", "07-08. review_response (CrewAI 3)", "SUPPORTED/PARTIAL/UNSUPPORTED Audit"),
        (970, 280, 1240, 352, "#FFD600", "prepare_revision", "Loop capped by MAX_REVISION_CYCLES"),
        (330, 510, 910, 596, "#FB923C", "09. human_approval_gate (HITL)", "APPROVED | EDITED | REVISION | REJECTED"),
        (40, 665, 270, 741, "#EF4444", "record_rejection", "NOT_SENT_REJECTED -> END"),
        (330, 665, 590, 741, "#FFD600", "revalidate_edited_response", "Re-verify staff edits"),
        (650, 665, 910, 741, "#FFD600", "finalise_response", "Confirm APPROVED/EDITED"),
        (330, 805, 750, 887, "#10B981", "10. trigger_n8n_and_deliver (:5678)", "SHA-256 Idempotency + SMTP"),
        (810, 805, 1240, 887, "#10B981", "11. verify_email_receipt_imap()", "IMAP4_SSL Mailbox Proof"),
    ]
    draw.text((250, 24), "Campus Helpdesk Assistant - 11-Step Multi-Agent + A2A + HITL + n8n Workflow", fill="#FFD600", font=font_title)
    for x1, y1, x2, y2, color, title, sub in boxes:
        draw.rounded_rectangle([x1, y1, x2, y2], radius=10, fill="#141414", outline=color, width=2)
        draw.text((x1 + 12, y1 + 14), title, fill="#F9FAFB", font=font_title)
        draw.text((x1 + 12, y1 + 38), sub, fill="#D4D4D8", font=font_title)

    lines = [
        ((270, 107), (330, 107), "#FFD600"),
        ((570, 107), (630, 107), "#FFD600"),
        ((770, 144), (770, 210), "#FFD600"),
        ((630, 251), (560, 251), "#FFD600"),
        ((300, 292), (300, 402), "#FFD600"),
        ((300, 402), (330, 402), "#FFD600"),
        ((620, 444), (620, 510), "#FFD600"),
        ((330, 553), (155, 553), "#EF4444"),
        ((155, 553), (155, 665), "#EF4444"),
        ((460, 596), (460, 665), "#FFD600"),
        ((780, 596), (780, 665), "#FFD600"),
        ((590, 703), (650, 703), "#FFD600"),
        ((780, 741), (780, 775), "#FFD600"),
        ((780, 775), (540, 775), "#FFD600"),
        ((540, 775), (540, 805), "#FFD600"),
        ((750, 846), (810, 846), "#10B981"),
    ]
    for p1, p2, col in lines:
        draw.line([p1, p2], fill=col, width=3)

    img.save(out_path)


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    svg_path = DOCS / "campusos_workflow_diagram.svg"
    png_path = DOCS / "campusos_workflow_diagram.png"
    svg_path.write_text(SVG_CONTENT, encoding="utf-8")
    render_png(png_path)
    print(f"Generated {svg_path} and {png_path}")


if __name__ == "__main__":
    main()
