"""Create a downloadable PDF summary for one RoadSight AI analysis."""
from io import BytesIO


def create_pdf_batch_report(results, failures, summary_frame):
    """Build a combined PDF summary and per-image annotated report."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak
        from PIL import Image as PILImage
    except ImportError as exc:
        raise RuntimeError("PDF export needs ReportLab. Install it with: python -m pip install reportlab") from exc
    buffer=BytesIO(); doc=SimpleDocTemplate(buffer,pagesize=letter,rightMargin=.5*inch,leftMargin=.5*inch,topMargin=.5*inch,bottomMargin=.5*inch)
    styles=getSampleStyleSheet(); story=[Paragraph("ROAD SIGHT AI · Batch inspection",styles["Title"]),Spacer(1,8)]
    story.append(Paragraph(f"Uploaded: {len(results)+len(failures)} · Analysed: {len(results)} · Failed: {len(failures)}",styles["Normal"]))
    columns=["Image","Status","Potholes","Average confidence (%)","Average box area (%)","Low","Medium","High"]
    rows=[columns]
    for _,row in summary_frame.iterrows(): rows.append([str(row.get(k,""))[:40] for k in columns])
    table=Table(rows,repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#123047")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7)])); story.extend([table,Spacer(1,12)])
    def flowable(array):
        stream=BytesIO(); PILImage.fromarray(array).save(stream,format="JPEG",quality=85); stream.seek(0)
        img=Image(stream,width=3.5*inch,height=2.4*inch,kind="proportional"); img._stream=stream; return img
    for index,item in enumerate(results):
        if index: story.append(PageBreak())
        dets=item["detections"]
        story.extend([Paragraph(item["name"],styles["Heading2"]),Paragraph(f"Potholes detected: {len(dets)}",styles["Normal"]),Spacer(1,6),Table([[flowable(item["original"]),flowable(item["annotated"])]],colWidths=[3.6*inch,3.6*inch]),Spacer(1,8)])
        if dets:
            rows=[["ID","Confidence","Box area %","Visual severity","Edge density %"]]
            rows.extend([[d["Pothole ID"],f"{d['Confidence (%)']:.1f}",f"{d['Box area (%)']:.2f}",d["Visual severity"],f"{d['Edge density (%)']:.2f}"] for d in dets])
            story.append(Table(rows,repeatRows=1,style=TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#123047")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),8)])))
        else: story.append(Paragraph("No potholes detected.",styles["Normal"]))
    if failures:
        story.extend([PageBreak(),Paragraph("Failed images",styles["Heading2"])])
        story.extend(Paragraph(f"{f['name']}: {f['error']}",styles["Normal"]) for f in failures)
    doc.build(story); return buffer.getvalue()


def create_pdf_report(image_rgb, annotated_rgb, image_name, detections):
    """Build an in-memory PDF. ReportLab is an optional runtime dependency."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                        Table, TableStyle)
        from PIL import Image as PILImage
    except ImportError as exc:
        raise RuntimeError("PDF export needs ReportLab. Install it with: python -m pip install reportlab") from exc

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=0.55*inch,
                            leftMargin=0.55*inch, topMargin=0.55*inch,
                            bottomMargin=0.55*inch)
    styles = getSampleStyleSheet()
    story = [Paragraph("ROAD SIGHT AI", styles["Title"]),
             Paragraph("Intelligent Road Damage Detection and Analysis System", styles["Normal"]),
             Spacer(1, 10), Paragraph(f"Image: {image_name}", styles["Heading2"]),
             Paragraph(f"Potholes detected: {len(detections)}", styles["Normal"]), Spacer(1, 8)]

    def image_flowable(array):
        stream = BytesIO()
        PILImage.fromarray(array).save(stream, format="JPEG", quality=88)
        stream.seek(0)
        item = Image(stream, width=3.55*inch, height=2.45*inch, kind="proportional")
        item._stream = stream
        return item

    story.append(Table([[image_flowable(image_rgb), image_flowable(annotated_rgb)]],
                       colWidths=[3.7*inch, 3.7*inch]))
    story += [Spacer(1, 10), Paragraph("Detection summary", styles["Heading2"])]
    rows = [["ID", "Confidence", "Box (x1, y1, x2, y2)", "Area %", "Edge %", "Extent"]]
    for detection in detections:
        rows.append([detection["Pothole ID"], f'{detection["Confidence"]:.1f}%',
                     detection["Bounding box"], f'{detection["Box area (%)"]:.2f}',
                     f'{detection["Edge density (%)"]:.2f}', detection["Visual severity"]])
    table = Table(rows, repeatRows=1, colWidths=[0.4*inch, 0.7*inch, 1.8*inch,
                                                0.65*inch, 0.65*inch, 0.8*inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123047")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5df")),
        ("FONTSIZE", (0, 0), (-1, -1), 7), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f7")]),
    ]))
    story += [table, Spacer(1, 10), Paragraph(
        "Visual extent and edge density are heuristic image-based indicators. "
        "They are not engineering severity ratings or measurements of pothole depth.",
        styles["Italic"])]
    doc.build(story)
    return buffer.getvalue()
