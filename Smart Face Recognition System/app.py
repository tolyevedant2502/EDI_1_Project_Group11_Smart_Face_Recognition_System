"""Streamlit dashboard for the EDI Group 11 face recognition system."""
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
from html import escape
from pathlib import Path
import csv
import io
import importlib.util
import hmac

import streamlit as st
import database
from pipeline import analyze, annotated, decode_image, log_attempt
from registeration import register_participant

st.set_page_config(page_title="Smart Face Recognition System", page_icon="🔒", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--bg:#080f18;--card:#0d1722;--border:#22303c;--muted:#a4afc0;--purple:#c6bafa;--green:#72cb6e;}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 50% 0%,#101c2a 0%,#080f18 45%);}
[data-testid="stHeader"]{background:transparent!important;}
.block-container{padding:1.5rem 1.1rem 1.7rem;max-width:1700px;}
[data-testid="stSidebar"]{background:#07111b!important;border-right:1px solid #24303c;min-width:224px!important;}
[data-testid="stSidebarContent"]{padding:1rem .35rem}
[data-testid="stSidebar"] [role="radiogroup"]{gap:5px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:9px 10px;border-radius:6px;cursor:pointer;min-height:43px}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#17263d}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(100deg,#5344b4,#4038a1);font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
[data-testid="stSidebar"] [role="radiogroup"] p{font-size:.99rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlockBorderWrapper"]>div{border-radius:8px!important;}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#24303c!important;background:#0d1620;}
h1,h2,h3,h4{letter-spacing:-.02em;}
div[data-testid="stMarkdownContainer"] p{margin-bottom:.2rem;}
.head{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:0 0 12px;border-bottom:1px solid #273541;margin-bottom:15px}
.head h1{font-size:clamp(20px,2.2vw,31px);margin:0;font-weight:800;line-height:1.1;color:#f0f3fb}
.head .sub{font-size:14px;margin-top:6px;color:#b4bfd0}
.privacy{color:#76cc70;text-align:right;white-space:nowrap;font-size:14px;font-weight:700;}
.privacy small{display:block;color:#b0bbce;font-weight:400;}
.section{color:#c3b8f4;font-size:14px;font-weight:800;letter-spacing:.025em;margin-bottom:10px;text-transform:uppercase}
.status{border:1px solid #43546b;background:#101e2b;border-radius:7px;padding:17px;}
.status.good{border-color:#549a51;background:#101f20}.status.bad{border-color:#843c45;background:#24171d}.status.warn{border-color:#977e39;background:#252318}
.status .big{font-size:24px;font-weight:800;line-height:1.2}.good .big,.good-text{color:#72cb6e}.bad .big,.bad-text{color:#f17c86}.warn .big,.warn-text{color:#e7bf62}
.status p,.muted{color:#a9b6ca;font-size:13px;margin:5px 0!important}
.result-name{font-size:19px;font-weight:650;margin-top:12px;}
.result-id{font-size:14px;font-weight:700;color:#72cb6e;}
.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px;}
.metric{background:#0a131d;border:1px solid #253241;border-radius:6px;padding:10px;}
.metric small{font-size:12px;color:#aab5c4;}.metric strong{display:block;font-size:21px;color:#85ce7c;margin-top:4px;}
.kv{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;padding:6px 0;border-bottom:1px solid #202d39;font-size:13px}
.kv:last-child{border-bottom:0}.kv span:first-child{color:#c3ccd9}.kv b{text-align:right;font-weight:600;overflow-wrap:anywhere;}
.explain{font-size:13px;line-height:1.5;padding:12px;border:1px solid #283742;border-radius:6px;margin-top:13px;color:#b9c8d8;background:#111f2a;overflow-wrap:anywhere}
.spoof-wrap{display:flex;align-items:center;gap:14px;min-height:98px;padding:8px 0;}.shield{font-size:43px;color:#8195ac;}
.hint{font-size:12px;color:#98a9bf;line-height:1.4;}
[data-testid="stButton"] button{border-radius:6px;border-color:#40516b;color:#f2f4ff;background:#192941;font-weight:600;}
[data-testid="stButton"] button[kind="primary"]{background:linear-gradient(100deg,#4d40ad,#4032a0);border-color:#5e52bd;}
.st-key-qa-register button{background:linear-gradient(90deg,#5140b7,#4339a2)!important}
.st-key-qa-recognize button{background:linear-gradient(90deg,#204b92,#273c8c)!important}
.st-key-qa-profiles button{background:linear-gradient(90deg,#196a8e,#145077)!important}
.st-key-qa-delete button{background:linear-gradient(90deg,#a02836,#731f2e)!important}
[data-testid="stCameraInput"]{border-radius:8px;overflow:hidden}
[data-testid="stCameraInput"] video{max-height:340px;object-fit:contain}
[data-testid="stImage"] img{border-radius:6px}
[data-testid="stDataFrame"]{border:1px solid #263444;border-radius:6px}
#MainMenu,footer{visibility:hidden}
@media(max-width:850px){.head{align-items:flex-start;flex-direction:column}.privacy{text-align:left}.block-container{padding:.8rem}}
</style>
""",unsafe_allow_html=True)

# For an internet deployment, require privately shared credentials.
# Local loopback use remains password-free unless explicitly configured.
access_password=os.getenv("APP_ACCESS_PASSWORD","")
admin_password=os.getenv("APP_ADMIN_PASSWORD","")
require_login=os.getenv("REQUIRE_LOGIN","0")=="1"
if require_login and (not access_password or not admin_password):
    st.error("Hosted deployment is not configured. Set APP_ACCESS_PASSWORD and APP_ADMIN_PASSWORD in host secrets.")
    st.stop()
if access_password and not st.session_state.get("authenticated"):
    st.title("Smart Face Recognition System")
    st.caption("Private EDI-1 project. Enter your group access password.")
    with st.form("access_login"):
        entered=st.text_input("Access password",type="password")
        if st.form_submit_button("Sign in"):
            if hmac.compare_digest(entered,access_password):
                st.session_state.authenticated=True
                st.rerun()
            else: st.error("Incorrect password.")
    st.stop()
is_admin=not admin_password or bool(st.session_state.get("admin_authenticated"))

PAGES=["Home","Register Face","Recognize Face","Image Quality","Anti-Spoofing","Recognition History","Manage Profiles","Settings","About Project"]
ICONS=["⌂","♙","◎","▧","⛨","◷","♟","⚙","ⓘ"]
def go(page):
    st.session_state["navigation"]=page

for key,val in {"navigation":"Recognize Face","match":.50,"uncertain":.35,"margin":.05,"model_checks":{},"capture_nonce":0}.items():
    if key not in st.session_state: st.session_state[key]=val

try:
    database.init_db()
    db_ok=True
except Exception as exc:
    db_ok=False
    st.error(f"Database unavailable: {exc}")

def esc(value):
    return escape(str(value)) if value is not None else "—"

def section(name):
    st.markdown(f'<div class="section">{esc(name)}</div>',unsafe_allow_html=True)

def kv(label,value,tone=""):
    return f'<div class="kv"><span>{esc(label)}</span><b class="{tone}">{esc(value)}</b></div>'

def fmt(value,digits=2,suffix=""):
    return "—" if value is None else f"{value:.{digits}f}{suffix}"

def line(label,value,tone=""):
    st.markdown(kv(label,value,tone),unsafe_allow_html=True)

def render_head():
    st.markdown('<div class="head"><div><h1>SMART AND PRIVACY-AWARE FACE RECOGNITION SYSTEM</h1><div class="sub">with Image Quality Assessment and Anti-Spoofing</div></div><div class="privacy">⛨ Local Processing<small>SQLite database</small></div></div>',unsafe_allow_html=True)
render_head()

with st.sidebar:
    st.markdown("**NAVIGATION**")
    page=st.radio("Navigation",PAGES,key="navigation",label_visibility="collapsed",format_func=lambda name: ICONS[PAGES.index(name)]+"   "+name)
    if admin_password and not is_admin:
        with st.expander("Administrator access"):
            with st.form("admin_login"):
                entered=st.text_input("Admin password",type="password")
                if st.form_submit_button("Unlock"):
                    if hmac.compare_digest(entered,admin_password):
                        st.session_state.admin_authenticated=True
                        st.rerun()
                    else: st.error("Incorrect password.")
    if access_password and st.button("Sign out",key="logout"):
        for key in list(st.session_state.keys()): del st.session_state[key]
        st.rerun()
    st.markdown("---")
    section("System status")
    line("Database","Connected" if db_ok else "Unavailable","good-text" if db_ok else "bad-text")
    for name, module in [("Face detection","cv2"),("ArcFace","insightface"),("Anti-spoofing","deepface")]:
        ready=st.session_state.model_checks.get(name)
        text=ready if ready else ("Installed · not verified" if importlib.util.find_spec(module) else "Not installed")
        line(name,text,"good-text" if ready=="Ready" else "")
    st.caption("EDI-1 · Group 11 · Consent-based demonstration")

def capture(key):
    consent=st.checkbox("I consent to this image being processed for this session.",key=key+"_consent")
    raw=None
    if consent:
        source=st.radio("Image source",["Camera","Upload"],horizontal=True,key=key+"_source",label_visibility="collapsed")
        token=st.session_state.capture_nonce
        file=st.camera_input("Capture image",key=f"{key}_cam_{token}",label_visibility="collapsed") if source=="Camera" else st.file_uploader("Choose JPG or PNG",type=["jpg","jpeg","png"],key=f"{key}_file_{token}")
        if file is not None: raw=file.getvalue()
    else:
        st.markdown('<div style="text-align:center;min-height:170px;border:1px dashed #405064;border-radius:7px;padding:50px 12px 25px;background:#08111c"><div style="font-size:32px;color:#a7b4c8">◎</div><strong>Camera / image capture</strong><div class="hint">Consent is required before capture.</div></div>',unsafe_allow_html=True)
    return consent,raw

def result_quality(result):
    with st.container(border=True):
        section("Image quality assessment")
        quality=result.get("quality") if result else None
        details=quality.details if quality else {}
        status="Good" if quality and quality.usable else ("Recapture" if quality else "Awaiting capture")
        fields=[("Overall quality",status,"good-text" if quality and quality.usable else "warn-text" if quality else ""),
                ("Brightness",fmt(details.get("brightness"),1," / 255"),""),
                ("Sharpness / blur",fmt(details.get("sharpness"),1),""),
                ("Noise estimate",fmt(details.get("noise_proxy"),1),""),
                ("Contrast (std. dev.)",fmt(details.get("contrast"),1),""),
                ("Face size",fmt(details.get("face_frame_percent"),1,"%"),"")]
        st.markdown("".join(kv(*field) for field in fields),unsafe_allow_html=True)
        if quality and quality.issues: st.caption(" ".join(quality.issues))

def spoof_card(result):
    with st.container(border=True):
        section("Anti-spoofing result")
        spoof=result.get("spoof") if result else None
        tone="good-text" if spoof=="REAL FACE" else "bad-text" if spoof else ""
        st.markdown(f'<div class="spoof-wrap"><div class="shield">⛨</div><div><strong class="{tone}" style="font-size:19px">{esc(spoof or "NOT CHECKED")}</strong><div class="muted">{("FasNet classification score: "+fmt(result.get("spoof_score"),3)) if spoof else "Awaiting a valid capture."}</div></div></div>',unsafe_allow_html=True)
        st.caption("Presentation-attack classifier; not a guarantee of liveness.")

def recognition_card(result):
    with st.container(border=True):
        section("Recognition result")
        r=result or {}
        status=r.get("status","AWAITING CAPTURE")
        tone="good" if status=="MATCHED" else "bad" if status in ("UNMATCHED","SPOOF DETECTED","ERROR") else "warn" if status in ("RECAPTURE","UNCERTAIN") else ""
        profile=(r.get("profile") or {}) if is_admin else {}
        symbol="✓" if tone=="good" else "×" if tone=="bad" else "!" if tone=="warn" else "◎"
        detail="High similarity under configured rules" if status=="MATCHED" else "No identity confirmed" if result else "Capture an image to start."
        st.markdown(f'<div class="status {tone}"><div class="big">{symbol} {esc(status)}</div><p>{esc(detail)}</p><div class="result-id">{esc(profile.get("participant_id"))}</div><div class="result-name">{esc(profile.get("name") or ("Identity matched" if status=="MATCHED" and not is_admin else "No participant identified"))}</div><p>Similarity score: {fmt(r.get("score"))}</p></div><div class="metric-grid"><div class="metric"><small>Cosine similarity</small><strong>{fmt(r.get("score"))}</strong></div><div class="metric"><small>Processing time</small><strong>{fmt(r.get("seconds"),2," s")}</strong></div></div>',unsafe_allow_html=True)

def xai(result):
    with st.container(border=True):
        section("Explainable AI")
        r=result or {}; quality=r.get("quality"); d=quality.details if quality else {}
        fields=[("Image quality","Good" if quality and quality.usable else "Recapture" if quality else "—"),
                ("Brightness",fmt(d.get("brightness"),1)),("Blur detection",fmt(d.get("sharpness"),1)),
                ("Face visibility",str(r.get("face_count"))+" detected" if r.get("face_count") is not None else "—"),
                ("Face size",fmt(d.get("face_frame_percent"),1,"%")),
                ("Face detection confidence",fmt(r.get("confidence")*100,1,"%") if r.get("confidence") is not None else "—"),
                ("Best candidate",(r.get("candidate") or {}).get("participant_id","—") if is_admin else "Restricted"),
                ("Similarity score",fmt(r.get("score"))),("Second score",fmt(r.get("second_score"))),
                ("Threshold (match)",fmt(st.session_state.match)),("Threshold (uncertain)",fmt(st.session_state.uncertain)),
                ("Result",r.get("status","Awaiting capture"))]
        st.markdown("".join(kv(k,v) for k,v in fields)+f'<div class="explain">{esc(r.get("explanation","Capture an image. Actual model and quality evidence will appear here."))}</div>',unsafe_allow_html=True)

def quick_actions():
    with st.container(border=True):
        section("Quick actions")
        st.button("♙  Register New Participant",key="qa-register",on_click=go,args=("Register Face",),width="stretch")
        st.button("◎  Start Recognition",key="qa-recognize",on_click=go,args=("Recognize Face",),width="stretch")
        st.button("♟  View All Profiles",key="qa-profiles",on_click=go,args=("Manage Profiles",),width="stretch")
        st.button("×  Delete Profile / Withdraw Consent",key="qa-delete",on_click=go,args=("Manage Profiles",),width="stretch")

def history_table(limit=7):
    if not is_admin:
        st.info("Recognition attempts are saved automatically. History is available to the administrator."); return []
    rows=database.history(limit) if db_ok else []
    formatted=[{"Time (UTC)":r["time"].replace("T"," ")[:19],"Participant ID":r["participant_id"] or "—","Name":r["name"] or "—","Result":r["result"],"Similarity":fmt(r["similarity"]),"Image quality":r["quality"],"Anti-spoofing":r["anti_spoofing"]} for r in rows]
    if formatted:
        st.dataframe(formatted,width="stretch",hide_index=True)
    else:
        st.markdown('<div class="hint" style="border:1px solid #263444;padding:15px;border-radius:6px">No recognition attempts yet. Completed checks will be recorded here automatically.</div>',unsafe_allow_html=True)
    return formatted

def do_check(raw, mode):
    try:
        frame=decode_image(raw)
        with st.spinner("Processing image…"):
            result=analyze(frame,mode,st.session_state.match,st.session_state.uncertain,st.session_state.margin)
            if mode=="recognize" and db_ok:
                try: log_attempt(result)
                except Exception as exc: st.error(f"Recognition history could not be stored: {exc}")
        for model, passed in [("Face detection",result.get("face_count") is not None),("Anti-spoofing",result.get("spoof") is not None),("ArcFace",result.get("confidence") is not None)]:
            if passed: st.session_state.model_checks[model]="Ready"
        preview=annotated(frame,result)
        return result,preview
    except Exception as exc:
        st.error(str(exc)); return None,None

def reset(key):
    st.session_state.pop(key+"_result",None); st.session_state.pop(key+"_preview",None)
    st.session_state.capture_nonce+=1

if page in ("Manage Profiles","Settings","Recognition History") and not is_admin:
    st.info("Administrator access required. Unlock from the sidebar.")
    st.stop()

if page=="Recognize Face":
    section("Live recognition")
    main,right=st.columns([2.22,1.0],gap="small")
    with main:
        left,center=st.columns([1.14,1],gap="small")
        with left:
            with st.container(border=True):
                section("Live camera")
                consent,raw=capture("recognition")
                if st.button("📷  Analyze Capture",type="primary",width="stretch",disabled=not(raw and consent and db_ok),key="recognize"):
                    result,preview=do_check(raw,"recognize")
                    st.session_state.recognition_result=result
                    st.session_state.recognition_preview=preview
                if st.session_state.get("recognition_preview") is not None and consent:
                    st.image(st.session_state.recognition_preview,caption="Last processed capture",width="stretch")
                    st.button("Clear capture & result",on_click=reset,args=("recognition",),width="stretch")
        if not consent:
            st.session_state.pop("recognition_result",None);st.session_state.pop("recognition_preview",None)
        result=st.session_state.get("recognition_result")
        with center: recognition_card(result)
        left,center=st.columns([1.14,1],gap="small")
        with left: result_quality(result)
        with center: spoof_card(result)
        with st.container(border=True):
            section("Recognition history (recent)")
            history_table()
    with right:
        xai(result)
        quick_actions()

elif page=="Home":
    section("System overview")
    a,b,c=st.columns(3)
    with a: st.metric("Registered participants",len(database.profiles()) if db_ok and is_admin else "—")
    with b: st.metric("Recent attempts",len(database.history(100)) if db_ok and is_admin else "—")
    with c: st.metric("Database","Connected" if db_ok else "Unavailable")
    st.markdown("The system checks face detection, image quality and presentation attacks before comparing a captured face with consented local profiles.")
    quick_actions()
    section("Recent recognition history")
    history_table()

elif page=="Register Face":
    section("Register a new participant")
    left,right=st.columns([1.15,1])
    with left,st.container(border=True):
        name=st.text_input("Participant name",max_chars=100)
        consent_db=st.checkbox("The participant gives informed consent to store their ArcFace embedding and name locally.")
        consent,raw=capture("registration")
        st.caption("Only one face, clear image, adequate lighting and a passed FasNet check. The app does not save raw photos.")
        if st.button("Register participant",type="primary",disabled=not(name.strip() and consent_db and consent and raw and db_ok),width="stretch"):
            result,preview=do_check(raw,"register")
            st.session_state.registration_preview=preview
            if result:
                try:
                    pid=register_participant(name,result,consent_db,st.session_state.match)
                    st.success(f"Registered successfully: {pid}")
                    result["explanation"]+=f" Registered profile {pid}."
                except Exception as exc:
                    st.error(str(exc))
                result["embedding"]=None
            st.session_state.registration_result=result
        if consent and st.session_state.get("registration_preview") is not None:
            st.image(st.session_state.registration_preview,caption="Last processed capture",width="stretch")
            st.button("Clear capture",on_click=reset,args=("registration",),width="stretch")
    if not consent:
        st.session_state.pop("registration_result",None);st.session_state.pop("registration_preview",None)
    result=st.session_state.get("registration_result")
    with right:
        result_quality(result);spoof_card(result);xai(result)

elif page in ("Image Quality","Anti-Spoofing"):
    mode="quality" if page=="Image Quality" else "spoof"
    section(page)
    a,b=st.columns(2)
    with a,st.container(border=True):
        consent,raw=capture(mode)
        if st.button("Run assessment",type="primary",disabled=not(raw and consent),width="stretch"):
            result,preview=do_check(raw,mode)
            st.session_state[mode+"_result"]=result;st.session_state[mode+"_preview"]=preview
        if consent and st.session_state.get(mode+"_preview") is not None:
            st.image(st.session_state[mode+"_preview"],width="stretch")
            st.button("Clear capture",on_click=reset,args=(mode,),width="stretch")
    if not consent:
        st.session_state.pop(mode+"_result",None);st.session_state.pop(mode+"_preview",None)
    with b:
        result=st.session_state.get(mode+"_result")
        result_quality(result)
        if mode=="spoof": spoof_card(result)
        xai(result)

elif page=="Recognition History":
    section("Recognition history")
    rows=history_table(1000)
    if rows:
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        st.download_button("Export history (CSV)",buffer.getvalue(),"recognition_history.csv","text/csv")
        confirm=st.checkbox("I understand this permanently removes stored recognition attempts.")
        if st.button("Clear history",disabled=not confirm):
            database.clear_history();st.rerun()

elif page=="Manage Profiles":
    section("Manage profiles")
    rows=database.profiles() if db_ok else []
    if rows:
        st.dataframe(rows,width="stretch",hide_index=True)
        mapping={r["participant_id"]:r["name"] for r in rows}
        pid=st.selectbox("Participant to remove",list(mapping),format_func=lambda x: f"{x} — {mapping[x]}")
        st.warning("Withdrawal removes the selected profile, stored vector and its linked matched recognition records.")
        confirm=st.checkbox("Confirm profile deletion and consent withdrawal")
        if st.button("Delete selected profile",disabled=not confirm,type="primary"):
            if database.delete_profile(pid):
                for key in list(st.session_state.keys()):
                    if key.endswith("_result") or key.endswith("_preview"): st.session_state.pop(key,None)
                st.success("Profile deleted.")
                st.rerun()
    else: st.info("No registered participants.")
    st.button("Register a participant",on_click=go,args=("Register Face",))

elif page=="Settings":
    section("Recognition settings")
    st.caption("Default thresholds are from the repository. Adjust only after validation on your project dataset.")
    with st.form("threshold_form"):
        match=st.number_input("Match threshold",min_value=.01,max_value=1.,value=st.session_state.match,step=.01)
        uncertain=st.number_input("Uncertain / no-match threshold",min_value=-1.,max_value=.99,value=st.session_state.uncertain,step=.01)
        margin=st.number_input("Minimum margin between candidates",min_value=0.,max_value=1.,value=st.session_state.margin,step=.01)
        if st.form_submit_button("Save thresholds"):
            if uncertain>=match: st.error("Uncertain threshold must be lower than match threshold.")
            else:
                st.session_state.update(match=match,uncertain=uncertain,margin=margin);st.success("Thresholds updated for this session.")
    section("Model readiness")
    st.caption("First check downloads weights if absent. Model packages and internet access are required.")
    if st.button("Load and verify all models",type="primary"):
        from pipeline import detector
        from arcface_model import load_model
        from anti_spoofing import load_spoofing_model
        for label,loader in [("Face detection",detector),("ArcFace",load_model),("Anti-spoofing",load_spoofing_model)]:
            try:
                with st.spinner(f"Loading {label}…"): loader()
                st.session_state.model_checks[label]="Ready";st.success(f"{label} ready")
            except Exception as exc:
                st.session_state.model_checks[label]="Unavailable";st.error(f"{label}: {exc}")
    st.caption("Database file: "+str(database.DATABASE_PATH))

elif page=="About Project":
    section("About project")
    st.markdown("**EDI-1 Project · Group 11**\n\nSmart and Privacy-Aware Face Recognition System with Image Quality Assessment and Anti-Spoofing.")
    st.markdown("**Modules:** OpenCV Haar detection · image quality assessment · DeepFace FasNet · InsightFace ArcFace · cosine similarity · explainable decision rules · SQLite.")
    st.markdown("[Original GitHub repository](https://github.com/tolyevedant2502/EDI_1_Project_Group11_Smart_Face_Recognition_System)")
    st.info("Educational demonstration. Recognition thresholds and anti-spoofing predictions require independent evaluation before any real-world access-control use.")
    base=Path(__file__).resolve().parent
    papers=sorted((base/"Research Papers").glob("**/*.pdf"))
    if papers:
        section("Research papers")
        for paper in papers:
            st.download_button(f"{paper.parent.name} / {paper.name}",paper.read_bytes(),paper.name,"application/pdf",key=str(paper))
    for presentation in base.glob("*.pptx"):
        st.download_button("Project presentation",presentation.read_bytes(),presentation.name)
