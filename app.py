"""RoadSight AI: local Streamlit pothole inspection dashboard."""
from datetime import datetime
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
try:
    import plotly.express as px
except ImportError:
    px = None
from PIL import Image, UnidentifiedImageError

from detection import MODEL_PATH, compare_inference, detect_potholes, load_model
from report_generator import create_pdf_report, create_pdf_batch_report
from severity import estimate_visual_severity
from vision_utils import analyse_region, detection_heatmap_overlay

st.set_page_config(page_title="RoadSight AI | Inspection", page_icon="🛣️", layout="wide")
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 85% 0%,#132d3c 0,#0b1721 38%,#09121a 100%);color:#e8f0f4}
[data-testid="stHeader"]{background:transparent}[data-testid="stMetric"]{background:#102330;border:1px solid #203b49;padding:16px 18px;border-radius:12px}
.muted{color:#9bb0bd}
</style>""", unsafe_allow_html=True)

for key, default in (("analysis", None), ("inspection_results", []), ("video_result", None)):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("## RoadSight AI")
    page = st.radio("Navigation", ["Overview", "Image Inspection", "Video Inspection", "Heatmap Analysis", "Road Condition Assessment", "Analytics and History", "Reports"], label_visibility="collapsed")
    confidence = st.slider("Minimum confidence", 0.10, 0.90, 0.45, 0.05)
    nms_iou = st.slider("NMS IoU threshold", 0.10, 0.90, 0.70, 0.05, help="Lower values suppress more overlapping boxes. This changes overlap handling, not object classification.")
    inference_size = st.select_slider("Inference image size", options=[640, 960, 1280], value=960)
    inference_method = st.selectbox("Inference method", ["High-resolution", "Standard", "Tiled"])
    tile_overlap = st.slider("Tile overlap (fraction)", 0.10, 0.30, 0.18, 0.01, format="%.2f")
    compare_methods = st.checkbox("Compare standard, high-resolution, and tiled counts", value=False)
    st.caption(f"Trained model: {MODEL_PATH.name}")

analysis = st.session_state.get("analysis")

def history_record(item):
    dets = item["detections"]
    confidences = item["confidence_scores"]
    areas = [d["Box area (%)"] for d in dets]
    return {
        "name": item["filename"], "count": item["count"], "confidences": confidences,
        "mean_confidence": float(np.mean(confidences)) if confidences else None,
        "min_confidence": min(confidences) if confidences else None,
        "max_confidence": max(confidences) if confidences else None,
        "average_box_area": float(np.mean(areas)) if areas else None,
        "summed_box_area": float(sum(areas)),
        "severity_counts": item["severity_counts"],
        "overall_severity": item["overall_severity"],
        "severity": ", ".join(k for k, v in item["severity_counts"].items() if v) if dets else "No detections",
        "detections": dets, "analysed_at": item["analysed_at"],
    }

history = [history_record(item) for item in st.session_state.inspection_results]

def select_inspection():
    """Select one persisted image result for analysis pages; default to newest."""
    results = st.session_state.inspection_results
    if not results:
        return None
    labels = [f"{item['filename']} · {item.get('analysed_at', 'inspection')} · {item['count']} potholes" for item in results]
    selected = st.selectbox("Inspection result", range(len(results)), format_func=lambda i: labels[i], key="selected_inspection_index")
    return results[selected]

def analyse_image(image_rgb, name, threshold, image_fingerprint=None, model=None, update_analysis=True, image_size=960, method="High-resolution", tile_overlap=0.18, compare=False, nms_iou=0.70):
    """Create a fresh, self-contained result for exactly one uploaded image."""
    if image_rgb is None or image_rgb.size == 0 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Uploaded image is empty or is not a valid RGB image")
    model = model or load_model()
    result, annotated = detect_potholes(model, image_rgb, threshold, image_size, method, tile_overlap, nms_iou)
    comparison = compare_inference(model, image_rgb, threshold, image_size, tile_overlap, nms_iou) if compare else None
    h, w = image_rgb.shape[:2]
    detections, analyses = [], []
    if result.boxes is not None:
        for idx, box in enumerate(result.boxes, 1):
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            x1, x2 = max(0, min(w, x1)), max(0, min(w, x2)); y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
            crop = image_rgb[y1:y2, x1:x2]
            # Ignore malformed/degenerate boxes: there is no valid region to
            # analyze or display. Valid crops still surface real CV failures.
            if crop.size == 0:
                continue
            region = analyse_region(crop)
            area = max(0, x2-x1) * max(0, y2-y1) / (w*h) * 100
            conf = float(box.conf[0].cpu()) * 100
            edge_density = float(region.get("edge_density", 0.0))
            contour_area = float(region.get("contour_area", 0.0))
            contour_bbox_area = float(region.get("contour_bbox_area", 0.0))
            affected_percent = float(region.get("affected_percent", 0.0))
            detections.append({"Pothole ID": idx, "Confidence": conf, "Confidence (%)": conf, "Review warning": "Low confidence — review image" if conf / 100 < threshold + 0.10 else "", "Bounding box": f"({x1}, {y1}, {x2}, {y2})", "X1":x1,"Y1":y1,"X2":x2,"Y2":y2,"Box area (%)":area,"Edge density (%)":edge_density,"Visual severity":estimate_visual_severity(area, edge_density),"Contour area (px²)":contour_area,"Contour box area (px²)":contour_bbox_area,"Affected crop (%)":affected_percent})
            analyses.append(region)
    # Store copied arrays and fresh lists so a later run cannot mutate or
    # accidentally display results from a previous upload.
    severity_counts = {level: sum(d["Visual severity"] == level for d in detections) for level in ("Low", "Medium", "High")}
    overall_severity = next((level for level in ("High", "Medium", "Low") if severity_counts[level]), "No detections")
    confidence_values = [d["Confidence (%)"] for d in detections]
    raw_predictions = []
    if result.boxes is not None:
        raw_predictions = [{"xyxy": [float(v) for v in box.xyxy[0].cpu().tolist()], "confidence": float(box.conf[0].cpu()), "class_id": int(box.cls[0].cpu())} for box in result.boxes]
    image_result = {"name":name,"filename":name,"fingerprint":image_fingerprint or hashlib.sha256(image_rgb.tobytes()).hexdigest(),"original":image_rgb.copy(),"annotated":annotated.copy(),"detections":list(detections),"raw_yolo_predictions":raw_predictions,"raw_yolo_count":len(raw_predictions),"count":len(detections),"bounding_boxes":[(d["X1"],d["Y1"],d["X2"],d["Y2"]) for d in detections],"confidence_scores":confidence_values,"analyses":list(analyses),"severity_counts":severity_counts,"overall_severity":overall_severity,"severity_metrics":{"mean_confidence":float(np.mean(confidence_values)) if confidence_values else None,"mean_box_area":float(np.mean([d["Box area (%)"] for d in detections])) if detections else None,"summed_box_area":float(sum(d["Box area (%)"] for d in detections))},"confidence_threshold":threshold,"nms_iou":nms_iou,"method":method,"comparison":comparison,"analysed_at":datetime.now().astimezone().isoformat(timespec="milliseconds")}
    if update_analysis:
        st.session_state.analysis = image_result
        st.session_state.inspection_results.insert(0, image_result)
        st.session_state.selected_inspection_index = 0
    return image_result

def heatmap_legend():
    """Create the blue/green to yellow/red scale shown with heatmaps."""
    values = np.tile(np.arange(256, dtype=np.uint8), (24, 1))
    return cv2.cvtColor(cv2.applyColorMap(values, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

def condition_score(dets):
    # Transparent image heuristic: box coverage (45%), number (25%), extent (20%), low confidence penalty (10%).
    count=len(dets)
    if not count: return 100.0
    coverage=min(1.0,sum(d["Box area (%)"] for d in dets)/20)
    count_factor=min(1.0,count/8)
    extent=np.mean([{"Low":0.25,"Medium":0.6,"High":1.0}[d["Visual severity"]] for d in dets])
    confidence=np.mean([d["Confidence"] for d in dets])/100
    burden=0.45*coverage+0.25*count_factor+0.20*extent+0.10*(1-confidence)
    return round(100*(1-burden),1)

st.title("ROAD SIGHT AI")
st.caption("YOLO11n pothole inspection · image-based visual analysis")
if page == "Overview":
    total=sum(x["count"] for x in history); confs=[v for x in history for v in x["confidences"]]
    a,b,c=st.columns(3); a.metric("Session detections",total); b.metric("Images inspected",len(history)); c.metric("Mean confidence",f"{np.mean(confs):.1f}%" if confs else "—")
    st.info("Choose an inspection workflow from the sidebar. Model evaluation statistics are not shown here because the app does not load a verified evaluation record.")
elif page == "Image Inspection":
    st.header("Image Inspection")
    uploads=st.file_uploader("Upload road images",type=["jpg","jpeg","png"],accept_multiple_files=True)
    upload_fingerprint=hashlib.sha256("".join(f"{f.name}:{hashlib.sha256(f.getvalue()).hexdigest()}" for f in uploads).encode()).hexdigest() if uploads else None
    if st.session_state.get("batch_fingerprint") != upload_fingerprint:
        st.session_state.batch_fingerprint=upload_fingerprint
    if uploads:
        if len(uploads)==1:
            try: st.image(np.asarray(Image.open(BytesIO(uploads[0].getvalue())).convert("RGB")),caption=uploads[0].name,width="stretch")
            except (UnidentifiedImageError,OSError,ValueError): st.warning(f"{uploads[0].name} is not a readable image.")
            if st.button("Detect potholes",type="secondary"):
                try:
                    with st.spinner("Detecting and analysing regions…"):
                        rgb=np.asarray(Image.open(BytesIO(uploads[0].getvalue())).convert("RGB"))
                        analyse_image(rgb,uploads[0].name,confidence,hashlib.sha256(uploads[0].getvalue()).hexdigest(),image_size=inference_size,method=inference_method,tile_overlap=tile_overlap,compare=compare_methods,nms_iou=nms_iou)
                except Exception as exc: st.error(f"Could not analyse image: {exc}")
        if st.button("Analyse All Images",type="primary"):
            st.session_state.batch_result=None
            try:
                model=load_model()
                progress=st.progress(0); status=st.empty(); results=[]; failures=[]
                for index,upload in enumerate(uploads,1):
                    status.write(f"Analysing {index}/{len(uploads)}: **{upload.name}**")
                    try:
                        raw=upload.getvalue(); rgb=np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
                        result=analyse_image(rgb,upload.name,confidence,hashlib.sha256(raw).hexdigest(),model=model,update_analysis=False,image_size=inference_size,method=inference_method,tile_overlap=tile_overlap,compare=compare_methods,nms_iou=nms_iou)
                        results.append(result)
                    except Exception as exc: failures.append({"name":upload.name,"error":str(exc)})
                    progress.progress(index/len(uploads))
                st.session_state.batch_result={"results":results,"failures":failures,"fingerprint":upload_fingerprint,"threshold":confidence}
                if results:
                    st.session_state.inspection_results = list(reversed(results)) + st.session_state.inspection_results
                    st.session_state.analysis = results[-1]
                    st.session_state.selected_inspection_index = 0
                status.empty()
            except Exception as exc: st.error(f"Batch setup failed: {exc}")
    batch=st.session_state.get("batch_result")
    if batch and batch.get("fingerprint")==upload_fingerprint:
        results=batch["results"]; failures=batch["failures"]
        detections=[d for item in results for d in item["detections"]]
        areas=[d["Box area (%)"] for d in detections]; confs=[d["Confidence (%)"] for d in detections]
        sev={level:sum(d["Visual severity"]==level for d in detections) for level in ("Low","Medium","High")}
        st.subheader("Batch summary")
        metrics=st.columns(6)
        for col,label,value in zip(metrics,["Uploaded","Successful","Failed","Potholes","Mean confidence","Mean box area"],[len(uploads),len(results),len(failures),len(detections),f"{np.mean(confs):.1f}%" if confs else "—",f"{np.mean(areas):.2f}%" if areas else "—"]): col.metric(label,value)
        st.caption(f"Severity counts across detections: {sev['Low']} Low · {sev['Medium']} Medium · {sev['High']} High")
        for result_index,item in enumerate(results):
            dets=item["detections"]; confs_i=[d["Confidence (%)"] for d in dets]; areas_i=[d["Box area (%)"] for d in dets]
            overall=next((level for level in ("High","Medium","Low") if any(d["Visual severity"]==level for d in dets)),"No detections")
            with st.expander(f"{item['name']} · {len(dets)} potholes · {overall}"):
                left,right=st.columns(2); left.image(item["original"],caption="Original",width="stretch"); right.image(item["annotated"],caption="YOLO annotated",width="stretch")
                a,b,c,d=st.columns(4); a.metric("Potholes",len(dets)); b.metric("Average confidence",f"{np.mean(confs_i):.1f}%" if confs_i else "—"); c.metric("Average box area",f"{np.mean(areas_i):.2f}%" if areas_i else "—"); d.metric("Visual severity",overall)
                st.caption(f"YOLO predictions retained for comparison: {item.get('raw_yolo_count', len(dets))}. Active confidence cutoff: {item.get('confidence_threshold', confidence):.2f}; NMS IoU: {item.get('nms_iou', nms_iou):.2f}.")
                if any(det.get("Review warning") for det in dets): st.warning("Some predictions are close to the selected confidence cutoff. Review the image before treating them as confirmed potholes.")
                if dets:
                    st.write("Individual confidence scores:",", ".join(f"{v:.1f}%" for v in confs_i))
                    st.dataframe(pd.DataFrame(dets),hide_index=True,width="stretch")
                    for det,region in zip(dets,item["analyses"]):
                        with st.expander(f"Region {det['Pothole ID']} · {det['Visual severity']} · CV region analysis"):
                            cols=st.columns(5)
                            for col,key,label in zip(cols,["gray","clahe","blurred","edges","contours"],["Grayscale","CLAHE","Blur","Edges","Contours"]): col.image(region[key],caption=label,width="stretch")
                            st.caption(f"Contour area {region['contour_area']:.0f}px² · contour box area {region['contour_bbox_area']:.0f}px² · affected crop {region['affected_percent']:.2f}%")
                else: st.info("No potholes were detected in this image.")
                ok,enc=cv2.imencode(".png",item["annotated"][:,:,::-1])
                if ok: st.download_button("Download annotated image",enc.tobytes(),f"{Path(item['name']).stem}_annotated.png","image/png",key=f"batch_img_{result_index}_{item['fingerprint']}")
        for failure in failures: st.error(f"{failure['name']}: {failure['error']}")
        summary=[]
        for item in results:
            ds=item["detections"]; cc=[d["Confidence (%)"] for d in ds]; aa=[d["Box area (%)"] for d in ds]
            summary.append({"Image":item["name"],"Status":"Success","Potholes":len(ds),"Average confidence (%)":float(np.mean(cc)) if cc else None,"Average box area (%)":float(np.mean(aa)) if aa else None,"Low":sum(d["Visual severity"]=="Low" for d in ds),"Medium":sum(d["Visual severity"]=="Medium" for d in ds),"High":sum(d["Visual severity"]=="High" for d in ds),"Visual severity":next((level for level in ("High","Medium","Low") if any(d["Visual severity"]==level for d in ds)),"No detections")})
        summary.extend({"Image":f["name"],"Status":f"Failed: {f['error']}","Potholes":None,"Average confidence (%)":None,"Average box area (%)":None,"Low":None,"Medium":None,"High":None,"Visual severity":None} for f in failures)
        frame=pd.DataFrame(summary)
        st.subheader("Comparison analytics")
        if px is not None and results:
            charts=st.columns(2)
            charts[0].plotly_chart(px.bar(frame[frame.Status=="Success"],x="Image",y="Potholes",title="Potholes detected per image"),width="stretch")
            charts[1].plotly_chart(px.bar(frame[frame.Status=="Success"],x="Image",y="Average confidence (%)",title="Average confidence per image"),width="stretch")
            severity_frame=frame[frame.Status=="Success"].melt(id_vars=["Image"],value_vars=["Low","Medium","High"],var_name="Visual severity",value_name="Detection count")
            charts[0].plotly_chart(px.bar(severity_frame,x="Image",y="Detection count",color="Visual severity",barmode="stack",category_orders={"Visual severity":["Low","Medium","High"]},title="Visual severity per image"),width="stretch")
            charts[1].plotly_chart(px.bar(frame[frame.Status=="Success"],x="Image",y="Average box area (%)",title="Average bounding-box area per image"),width="stretch")
        st.dataframe(frame,hide_index=True,width="stretch")
        compared=[item for item in results if item.get("comparison")]
        if compared:
            st.subheader("Inference method comparison")
            comparison_rows=[{"Image":item["name"],"Method":method,"Detections":count} for item in compared for method,count in item["comparison"].items()]
            compare_frame=pd.DataFrame(comparison_rows)
            if px is not None:
                st.plotly_chart(px.bar(compare_frame,x="Image",y="Detections",color="Method",barmode="group",title="Detection counts by inference method"),width="stretch")
            st.dataframe(compare_frame,hide_index=True,width="stretch")
            st.caption("More detections do not automatically mean better accuracy; assess against labeled images.")
        st.download_button("Download all batch results as CSV",frame.to_csv(index=False).encode(),"roadsight_batch_results.csv","text/csv")
        if results:
            try:
                report=create_pdf_batch_report(results,failures,frame)
                st.download_button("Download combined PDF report",report,"roadsight_batch_report.pdf","application/pdf")
            except RuntimeError as exc: st.warning(str(exc))
            archive=BytesIO()
            with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as zf:
                for item in results:
                    ok,enc=cv2.imencode(".png",item["annotated"][:,:,::-1])
                    if ok: zf.writestr(f"{Path(item['name']).stem}_annotated.png",enc.tobytes())
            st.download_button("Download ZIP of annotated images",archive.getvalue(),"roadsight_annotated_images.zip","application/zip")
    analysis=st.session_state.analysis
    if analysis:
        dets=analysis["detections"]; l,r=st.columns(2); l.image(analysis["original"],caption="Original",width="stretch"); r.image(analysis["annotated"],caption="YOLO detections",width="stretch")
        if analysis.get("comparison"):
            st.caption("Inference detection counts (more detections do not by themselves establish better accuracy).")
            st.dataframe(pd.DataFrame([{"Method":k,"Detections":v} for k,v in analysis["comparison"].items()]),hide_index=True,width="stretch")
        st.metric("Potholes detected",len(dets))
        st.caption(f"YOLO predictions retained for comparison: {analysis.get('raw_yolo_count', len(dets))}. Active confidence cutoff: {analysis.get('confidence_threshold', confidence):.2f}; NMS IoU: {analysis.get('nms_iou', nms_iou):.2f}.")
        if any(det.get("Review warning") for det in dets): st.warning("Some predictions are close to the selected confidence cutoff. Review the image before treating them as confirmed potholes.")
        with st.expander("Original YOLO predictions (before region analysis)"):
            st.dataframe(pd.DataFrame(analysis.get("raw_yolo_predictions", [])), hide_index=True, width="stretch")
        if dets:
            confs=[d["Confidence"] for d in dets]; areas=[d["Box area (%)"] for d in dets]
            sev={level:sum(d["Visual severity"]==level for d in dets) for level in ("Low","Medium","High")}
            m1,m2,m3=st.columns(3); m1.metric("Mean confidence",f"{np.mean(confs):.1f}%"); m2.metric("Confidence range",f"{min(confs):.1f}%–{max(confs):.1f}%"); m3.metric("Average box area",f"{np.mean(areas):.2f}%")
            overall=next((level for level in ("High","Medium","Low") if sev[level]),"No detections")
            st.caption(f"Per-pothole severity: {sev['Low']} Low · {sev['Medium']} Medium · {sev['High']} High. Overall image severity (highest per-pothole category): {overall}. Sum of bounding-box areas: {sum(areas):.2f}% of image area; boxes may overlap, so this is not damaged-road coverage.")
            st.dataframe(pd.DataFrame(dets),width="stretch",hide_index=True)
            for det,region in zip(dets,analysis["analyses"]):
                with st.expander(f"Region {det['Pothole ID']} · {det['Visual severity']} visual extent"):
                    left,right=st.columns(2); crop=analysis["original"][det["Y1"]:det["Y2"],det["X1"]:det["X2"]]; left.image(crop,caption="Original YOLO crop",width="stretch"); right.image(region["contours"],caption="Canny + morphological contours",width="stretch")
                    st.caption(f"Contour area: {region['contour_area']:.0f} px² · sum of contour bounding boxes: {region['contour_bbox_area']:.0f} px² · affected percentage = contour area ÷ crop pixel area: {region['affected_percent']:.2f}%. Approximate image-processing analysis; contours are not accurate pothole segmentation.")
                    cols=st.columns(5)
                    for col,key,label in zip(cols,["gray","clahe","blurred","edges","contours"],["Grayscale","CLAHE","Gaussian blur","Canny edges","Morphology + contours"]): col.image(region[key],caption=label,width="stretch")
            st.download_button("Download CSV",pd.DataFrame(dets).to_csv(index=False).encode(),f"{Path(analysis['name']).stem}_roadsight.csv","text/csv")
            ok,encoded=cv2.imencode(".png",analysis["annotated"][:,:,::-1]);
            if ok: st.download_button("Download annotated image",encoded.tobytes(),"roadsight_annotated.png","image/png")
elif page == "Video Inspection":
    st.header("Video Inspection")
    st.caption("Detection events count frame-level boxes. Unique tracked objects count ByteTrack IDs observed at least once; IDs may change after long occlusion or scene cuts.")
    video=st.file_uploader("Upload MP4, MOV or AVI",type=["mp4","mov","avi"])
    interval=st.slider("Process every Nth frame",1,10,2)
    if video and st.button("Process video",type="primary"):
        temp_path=None
        try:
            with tempfile.NamedTemporaryFile(suffix=Path(video.name).suffix,delete=False) as tmp: tmp.write(video.getbuffer()); temp_path=tmp.name
            cap=cv2.VideoCapture(temp_path); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS) or 25; width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not cap.isOpened() or total<=0: raise ValueError("Could not open this video")
            output=tempfile.NamedTemporaryFile(suffix=".mp4",delete=False); outpath=output.name; output.close()
            writer=cv2.VideoWriter(outpath,cv2.VideoWriter_fourcc(*"mp4v"),max(1,fps/interval),(width,height))
            model=load_model(); progress=st.progress(0); frame_idx=0; processed=0; events=0; confs=[]; ids=set()
            while True:
                ok,frame=cap.read()
                if not ok: break
                if frame_idx%interval==0:
                    res=model.track(source=frame,persist=True,tracker="bytetrack.yaml",conf=confidence,iou=nms_iou,imgsz=640,verbose=False)[0]
                    annotated=res.plot()
                    if res.boxes is not None:
                        events+=len(res.boxes); confs.extend(res.boxes.conf.cpu().numpy().tolist())
                        if res.boxes.id is not None: ids.update(int(v) for v in res.boxes.id.cpu().numpy())
                    writer.write(annotated); processed+=1; progress.progress(min(1.0,frame_idx/max(total-1,1)))
                frame_idx+=1
            cap.release(); writer.release(); progress.progress(1.0)
            st.session_state.video_result={"path":outpath,"frames":processed,"events":events,"ids":len(ids),"confidences":confs,"fps":fps,"interval":interval}
        except Exception as exc: st.error(f"Video processing failed: {exc}")
        finally:
            if temp_path:
                try: Path(temp_path).unlink(missing_ok=True)
                except OSError: pass
    vr=st.session_state.video_result
    if vr:
        a,b,c=st.columns(3); a.metric("Frames processed",vr["frames"]); b.metric("Detection events",vr["events"]); c.metric("Unique tracked IDs",vr["ids"])
        st.metric("Mean detection confidence",f"{np.mean(vr['confidences'])*100:.1f}%" if vr["confidences"] else "—")
        if vr["confidences"]:
            st.caption(f"Frame-level confidence range: {min(vr['confidences'])*100:.1f}%–{max(vr['confidences'])*100:.1f}% across {len(vr['confidences'])} detection events.")
        st.video(vr["path"]); st.download_button("Download annotated video",Path(vr["path"]).read_bytes(),"roadsight_annotated.mp4","video/mp4")
elif page == "Heatmap Analysis":
    st.header("Pothole Distribution Analysis")
    analysis = select_inspection()
    if analysis:
        dets = analysis["detections"]
        st.metric("Detected regions",len(dets))
        if dets:
            overlay,_=detection_heatmap_overlay(analysis["original"],dets)
            st.image(overlay,caption="YOLO detection regions · relative spatial concentration",width="stretch"); st.image(heatmap_legend(),caption="Lower concentration: blue/green · Higher concentration: yellow/red",width="stretch")
            ok,buf=cv2.imencode(".png",overlay[:,:,::-1]);
            if ok: st.download_button("Download heatmap image",buf.tobytes(),"roadsight_heatmap.png","image/png")
            st.caption("This heatmap shows detections within this image. It is not a geographical road map.")
        else:
            st.info(f"No potholes detected in {analysis['filename']}.")
            st.image(analysis["original"],caption="Inspected image",width="stretch")
    else: st.info("Run an image inspection first.")
elif page == "Road Condition Assessment":
    st.header("Road Condition Assessment")
    analysis = select_inspection()
    if analysis:
        dets=analysis["detections"]; score=condition_score(dets); category="Good" if score>=80 else "Fair" if score>=60 else "Poor" if score>=40 else "Critical"
        if not dets: st.info(f"Inspection of {analysis['filename']} completed; YOLO found no potholes in this image.")
        a,b,c=st.columns(3); a.metric("Condition score",f"{score}/100"); b.metric("Category",category); c.metric("Detected potholes",len(dets))
        priorities=sorted(dets,key=lambda d:d["Box area (%)"]*(d["Confidence"]/100),reverse=True)
        st.subheader("High-priority regions"); st.dataframe(pd.DataFrame(priorities[:3])[ ["Pothole ID","Confidence (%)","Box area (%)","Visual severity"]] if priorities else pd.DataFrame(columns=["Pothole ID","Confidence (%)","Box area (%)","Visual severity"]),hide_index=True)
        st.write("Suggested maintenance priority:","Schedule prompt field review" if score<40 else "Prioritise for maintenance review" if score<65 else "Monitor and include in routine inspection")
        st.caption("Experimental image-based heuristic: burden = 45% normalized box coverage + 25% normalized count + 20% visual extent + 10% confidence penalty; score = 100 × (1 − burden). Not a certified road-safety assessment or engineering measurement. No depth or physical dimensions are inferred.")
    else: st.info("Run an image inspection first.")
elif page == "Analytics and History":
    st.header("Analytics and History")
    analysis = select_inspection() if st.session_state.inspection_results else None
    if px is None:
        st.error("Interactive charts require Plotly. Install the project dependencies with: ./venv/bin/pip install -r requirements.txt")
        st.stop()
    if history:
        hist_df=pd.DataFrame(history)
        st.subheader("Compare inspected images")
        chosen=st.multiselect("Images to compare",options=list(range(len(history))),default=list(range(len(history))),format_func=lambda i:f"{history[i]['name']} · {history[i]['analysed_at']}")
        selected=[history[i] for i in chosen]
        if selected:
            compare=pd.DataFrame(selected)
            st.plotly_chart(px.bar(compare,x="name",y="count",hover_data=["analysed_at"],labels={"name":"Image","count":"Potholes detected"},title="Potholes detected per image"),width="stretch")
            conf_rows=[{"Image":item["name"],"Confidence (%)":v,"Detection":j+1} for item in selected for j,v in enumerate(item["confidences"])]
            if conf_rows:
                conf_df=pd.DataFrame(conf_rows); st.subheader("Detection confidence")
                if len(conf_rows)>=10:
                    st.plotly_chart(px.histogram(conf_df,x="Confidence (%)",nbins=min(10,max(3,int(np.sqrt(len(conf_rows))))),labels={"Confidence (%)":"Confidence (%)"},title="Confidence distribution across detections"),width="stretch")
                else:
                    st.plotly_chart(px.scatter(conf_df,x="Confidence (%)",y="Image",color="Image",hover_data=["Detection"],labels={"Confidence (%)":"Confidence (%)"},title="Individual detection confidence values"),width="stretch")
                st.caption("Each point or histogram sample is one actual detection. Confidence is YOLO confidence expressed as a percentage.")
                st.dataframe(conf_df,hide_index=True,width="stretch")
                st.caption(f"Detection-level confidence: mean {np.mean([r['Confidence (%)'] for r in conf_rows]):.1f}%, minimum {min(r['Confidence (%)'] for r in conf_rows):.1f}%, maximum {max(r['Confidence (%)'] for r in conf_rows):.1f}%.")
            else: st.info("No potholes were detected in the selected images; confidence statistics are unavailable.")
            valid_conf=compare[compare["mean_confidence"].notna()]
            valid_area=compare[compare["average_box_area"].notna()]
            left,right=st.columns(2)
            if not valid_conf.empty: left.plotly_chart(px.bar(valid_conf,x="name",y="mean_confidence",hover_data=["count"],labels={"name":"Image","mean_confidence":"Average confidence (%)"},title="Average confidence per image"),width="stretch")
            else: left.info("Average confidence is unavailable: selected images contain no detections.")
            if not valid_area.empty: right.plotly_chart(px.bar(valid_area,x="name",y="average_box_area",hover_data=["count"],labels={"name":"Image","average_box_area":"Average box area (%)"},title="Average bounding-box area per image"),width="stretch")
            else: right.info("Average box area is unavailable: selected images contain no detections.")
            sev_rows=[]
            for item in selected:
                for level in ("Low","Medium","High"): sev_rows.append({"Image":item["name"],"Severity":level,"Potholes":item["severity_counts"][level]})
            st.plotly_chart(px.bar(pd.DataFrame(sev_rows),x="Image",y="Potholes",color="Severity",barmode="stack",category_orders={"Severity":["Low","Medium","High"]},labels={"Potholes":"Detected potholes"},title="Per-image severity counts"),width="stretch")
        else: st.info("Select one or more images to compare.")
        st.subheader("Severity distribution")
        scope=st.radio("Severity scope",["Current image", "Entire session"],horizontal=True)
        scope_dets=[]
        if scope=="Current image": scope_dets=analysis["detections"] if analysis else []
        else: scope_dets=[d for item in history for d in item["detections"]]
        if scope_dets:
            counts={level:sum(d["Visual severity"]==level for d in scope_dets) for level in ("Low","Medium","High")}
            severity_df=pd.DataFrame([{"Severity":k,"Potholes":v,"Percent":100*v/len(scope_dets)} for k,v in counts.items()])
            st.plotly_chart(px.pie(severity_df,names="Severity",values="Potholes",hole=.55,category_orders={"Severity":["Low","Medium","High"]},hover_data=["Percent"],labels={"Potholes":"Potholes","Percent":"Distribution (%)"},title=f"{scope}: severity per detected pothole"),width="stretch")
            st.caption(f"Severity counts are per detected pothole ({len(scope_dets)} total). The road-condition score is a separate per-image heuristic; this chart does not represent it.")
        else: st.info("No potholes in this severity scope.")
        st.subheader("Bounding-box area")
        area_dets=[d for item in selected for d in item["detections"]]
        if area_dets:
            areas=[d["Box area (%)"] for d in area_dets]
            st.caption(f"Per detection, box area = (box width × box height ÷ image width × image height) × 100. Total summed box area: {sum(areas):.2f}%; average per box: {np.mean(areas):.2f}%. Boxes can overlap, so the sum is not damaged-road coverage.")
            area_frame=pd.DataFrame([{"Image":item["name"],"Detection":d["Pothole ID"],"Image · detection":f"{item['name']} · {d['Pothole ID']}","Box area (%)":d["Box area (%)"],"Visual severity":d["Visual severity"],"Confidence (%)":d["Confidence (%)"],"Bounding box":d["Bounding box"]} for item in selected for d in item["detections"]])
            st.plotly_chart(px.bar(area_frame,x="Image · detection",y="Box area (%)",color="Visual severity",hover_data=["Confidence (%)","Bounding box"],labels={"Image · detection":"Image and detection","Box area (%)":"Bounding-box area (%)"},title="Bounding-box area per detection"),width="stretch")
        else: st.info("No bounding-box areas are available for the selected images.")
        st.subheader("Inspection history")
        shown=hist_df[["name","count","mean_confidence","min_confidence","max_confidence","average_box_area","overall_severity","severity_counts","analysed_at"]].copy()
        shown=shown.rename(columns={"name":"Image filename","count":"Detections","mean_confidence":"Average confidence (%)","min_confidence":"Minimum confidence (%)","max_confidence":"Maximum confidence (%)","average_box_area":"Average box area (%)","overall_severity":"Overall image severity (highest pothole)","analysed_at":"Inspected at"})
        shown["Low / Medium / High"] = shown["severity_counts"].apply(lambda x:f"{x['Low']} / {x['Medium']} / {x['High']}")
        st.dataframe(shown.drop(columns="severity_counts"),width="stretch",hide_index=True)
        st.caption("Each row is one inspection event in this Streamlit session. Zero-detection images have no confidence or area averages.")
    else: st.info("No inspection history yet.")
elif page == "Reports":
    st.header("Reports")
    analysis = select_inspection()
    if analysis:
        dets=analysis["detections"]
        st.download_button("Download CSV report",pd.DataFrame(dets).to_csv(index=False).encode(),f"{Path(analysis['name']).stem}_report.csv","text/csv")
        try: pdf=create_pdf_report(analysis["original"],analysis["annotated"],analysis["name"],dets); st.download_button("Download PDF report",pdf,f"{Path(analysis['name']).stem}_report.pdf","application/pdf")
        except RuntimeError as exc: st.warning(str(exc))
        st.caption("Reports use the selected inspection result from this session.")
    else: st.info("Inspect an image first to generate reports.")
