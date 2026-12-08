"""Web page: log in, upload an MRI image, send it to the inference API, show the result.

Login, sign-up and approval use Amazon Cognito (user pool). Settings come from
.streamlit/secrets.toml, section [cognito]: region, client_id, client_secret.
"""

import base64
import hashlib
import hmac
import json
import os

import boto3
import requests
import streamlit as st

# ---- Settings (change names here) ----
API_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{API_URL}/brain-tumor-detection"
APPROVED_GROUP = "approved"
APP_NAME = "Brain Tumor Detection"
DISCLAIMER = "This result may not be final. Please take proper guidance."

st.set_page_config(page_title=APP_NAME, page_icon="🧠", layout="wide")


def logo(size=34, bg="#1d4ed8", fg="#ffffff"):
    """Simple logo mark: rounded square with a pulse line."""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg">'
            f'<rect width="34" height="34" rx="8" fill="{bg}"/>'
            f'<path d="M6 18h6l3-7 4 13 3-6h6" fill="none" stroke="{fg}" stroke-width="2.4" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


CHECK = ('<svg width="18" height="18" viewBox="0 0 20 20" fill="none"><circle cx="10" cy="10" r="10" '
         'fill="rgba(255,255,255,.18)"/><path d="M6 10.5l2.5 2.5L14 7.5" stroke="#fff" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round"/></svg>')

UPLOAD_ICON = ('<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" stroke-width="1.6" '
               'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/>'
               '<circle cx="9" cy="9" r="2"/><path d="M21 15l-5-5L5 21"/></svg>')

st.markdown(
    """
    <style>
      /* ---------- page ---------- */
      .stApp {background: #f3f5f9;}
      header[data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none !important;}
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1120px;}
      h1, h2, h3, h4 {color: #0f172a; letter-spacing: -0.015em;}

      /* ---------- cards ---------- */
      [class*="st-key-card"], [class*="st-key-topbar"] {
        background: #ffffff; border: 1px solid #e6e9ef !important; border-radius: 14px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.06);
      }
      [class*="st-key-card"] {padding: 1.5rem 1.6rem;}
      [class*="st-key-card_upload"], [class*="st-key-card_result"] {min-height: 600px;}
      [class*="st-key-card_auth"] {min-height: 520px;}
      [class*="st-key-topbar"] {padding: .55rem 1.1rem; margin-bottom: .8rem;}
      [class*="st-key-card"] [data-testid="stForm"] {border: none; padding: 0; box-shadow: none; background: transparent;}

      /* ---------- inputs ---------- */
      [data-testid="stTextInputRootElement"] {
        background: #ffffff !important; border: 1px solid #d5dae3 !important; border-radius: 8px !important;
      }
      [data-testid="stTextInputRootElement"]:focus-within {
        border-color: #2563eb !important; box-shadow: 0 0 0 3px rgba(37,99,235,.15);
      }
      [data-testid="stTextInput"] label p {font-weight: 500; color: #334155; font-size: .88rem;}

      /* ---------- buttons ---------- */
      [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
        background: #1d4ed8; border: none; border-radius: 8px; min-height: 44px; font-weight: 600;
      }
      [data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {background: #1e40af;}
      [data-testid="stBaseButton-secondary"] {border-radius: 8px; border-color: #d5dae3; font-weight: 500;}
      [data-testid="stBaseButton-tertiary"] {color: #1d4ed8 !important; font-weight: 500;}
      [data-testid="stBaseButton-tertiary"]:hover {text-decoration: underline;}

      /* ---------- upload box ---------- */
      [data-testid="stFileUploaderDropzone"] {
        background: #f8fafc; border: 1.5px dashed #cbd5e1; border-radius: 10px; padding: 1.3rem;
      }
      [data-testid="stFileUploader"] label {display: none;}
      [data-testid="stImage"] img {height: 320px; width: 100%; object-fit: contain; border-radius: 10px;
                                   background: #0b0f19;}
      .placeholder {height: 320px; border-radius: 10px; background: #f8fafc; border: 1px solid #eef1f5;
                    display: flex; flex-direction: column; align-items: center; justify-content: center;
                    gap: .7rem; color: #94a3b8; font-size: .92rem; text-align: center; margin-bottom: 1rem;}
      [data-testid="stImageCaption"] {color: #64748b;}

      /* ---------- sign-in page ---------- */
      .side {background: linear-gradient(160deg, #1e3a8a 0%, #1d4ed8 100%); border-radius: 16px;
             color: #fff; padding: 2.6rem 2.4rem; min-height: 520px; display: flex; flex-direction: column;}
      .side h1 {color: #fff; font-size: 1.9rem; margin: 1.6rem 0 .5rem; line-height: 1.2;}
      .side p {color: rgba(255,255,255,.82); font-size: 1rem; margin: 0 0 1.8rem;}
      .side .item {display: flex; gap: .7rem; align-items: center; margin: .75rem 0; color: #fff; font-size: .95rem;}
      .side .bottom {margin-top: auto; font-size: .8rem; color: rgba(255,255,255,.65);}
      .form-title {font-size: 1.6rem; font-weight: 700; color: #0f172a; margin: 0;}
      .form-sub {color: #64748b; font-size: .95rem; margin: .3rem 0 1.3rem;}
      @media (max-width: 760px) {.side {display: none;}}

      /* ---------- top bar ---------- */
      .brand {display: flex; align-items: center; gap: .7rem;}
      .brand-name {font-size: 1.05rem; font-weight: 700; color: #0f172a; line-height: 1.1;}
      .brand-sub {font-size: .78rem; color: #64748b;}
      .user {display: flex; align-items: center; justify-content: flex-end; gap: .6rem; color: #334155; font-size: .9rem;}
      .avatar {width: 32px; height: 32px; border-radius: 50%; background: #dbeafe; color: #1d4ed8;
               display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem;}

      /* ---------- result ---------- */
      .card-title {font-size: 1.15rem; font-weight: 600; color: #0f172a; margin: 0;}
      .card-sub {font-size: .85rem; color: #64748b; margin: .15rem 0 1rem;}
      .tiles {display: grid; grid-template-columns: 1fr 1fr; gap: .8rem; margin-top: .4rem;}
      .tile {border: 1px solid #e6e9ef; border-radius: 10px; padding: .8rem 1rem;}
      .tile-label {font-size: .75rem; color: #64748b; text-transform: uppercase; letter-spacing: .05em;}
      .tile-value {font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-top: .15rem;}
      .bad {color: #b91c1c;} .good {color: #15803d;}
      .tile-bad {background: #fef2f2; border-color: #fecaca;}
      .tile-good {background: #f0fdf4; border-color: #bbf7d0;}
      .footer {text-align: center; color: #94a3b8; font-size: .8rem; margin-top: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ================= Cognito helpers =================
def cognito():
    cfg = st.secrets["cognito"]
    return boto3.client("cognito-idp", region_name=cfg["region"]), cfg["client_id"], cfg["client_secret"]


def secret_hash(username, client_id, client_secret):
    digest = hmac.new(client_secret.encode(), (username + client_id).encode(), hashlib.sha256).digest()
    return base64.b64encode(digest).decode()


def token_claims(id_token):
    """Read the user's info from the ID token (it comes straight from Cognito)."""
    payload = id_token.split(".")[1]
    payload += "=" * (-len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


def error_text(e):
    code = e.response["Error"]["Code"]
    return {
        "NotAuthorizedException": "Incorrect email or password.",
        "UserNotFoundException": "No account found with this email.",
        "UsernameExistsException": "An account with this email already exists.",
        "InvalidPasswordException": "Password must have 8+ characters, upper and lower case letters, "
                                    "a number and a symbol.",
        "CodeMismatchException": "Incorrect code. Please check your email.",
        "ExpiredCodeException": "The code has expired. Please request a new one.",
    }.get(code, e.response["Error"].get("Message", code))


def go(page):
    st.session_state["page"] = page
    st.rerun()


def logout():
    for key in ("user", "result", "page", "pending_email"):
        st.session_state.pop(key, None)


# ================= Sign-in / sign-up pages (not logged in) =================
if "user" not in st.session_state:
    page = st.session_state.get("page", "login")
    client, client_id, client_secret = cognito()

    st.write("")
    side, form_col = st.columns([1.05, 1], gap="large")

    with side:
        st.markdown(
            f'<div class="side">{logo(40, "#ffffff", "#1d4ed8")}'
            f"<h1>{APP_NAME}</h1>"
            "<p>MRI segmentation tool for clinical review.</p>"
            f'<div class="item">{CHECK}Detects tumor areas on brain MRI scans</div>'
            f'<div class="item">{CHECK}Marks the detected area on the image</div>'
            f'<div class="item">{CHECK}Access limited to approved users</div>'
            f'<div class="bottom">{DISCLAIMER}</div></div>',
            unsafe_allow_html=True,
        )

    with form_col, st.container(key="card_auth"):
        heads = {
            "login": ("Sign in", "Enter your email and password to continue."),
            "signup": ("Create an account", "New accounts need administrator approval before use."),
            "confirm": ("Verify your email",
                        f"Enter the code we sent to {st.session_state.get('pending_email', 'your email')}."),
        }
        title, sub = heads[page]
        st.markdown(f'<div class="form-title">{title}</div><div class="form-sub">{sub}</div>', unsafe_allow_html=True)

        if "flash" in st.session_state:
            st.success(st.session_state.pop("flash"))

        # ----- Sign in -----
        if page == "login":
            with st.form("login", border=False):
                email = st.text_input("Email", placeholder="name@example.com").strip().lower()
                password = st.text_input("Password", type="password", placeholder="Your password")
                submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if submitted:
                try:
                    resp = client.initiate_auth(
                        ClientId=client_id,
                        AuthFlow="USER_PASSWORD_AUTH",
                        AuthParameters={"USERNAME": email, "PASSWORD": password,
                                        "SECRET_HASH": secret_hash(email, client_id, client_secret)},
                    )
                    if "AuthenticationResult" not in resp:
                        st.error("This account needs extra steps. Please contact the administrator.")
                    else:
                        claims = token_claims(resp["AuthenticationResult"]["IdToken"])
                        st.session_state["user"] = {"email": claims.get("email", email),
                                                    "groups": claims.get("cognito:groups", [])}
                        st.rerun()
                except client.exceptions.UserNotConfirmedException:
                    st.session_state["pending_email"] = email
                    go("confirm")
                except client.exceptions.ClientError as e:
                    st.error(error_text(e))
            if st.button("Don't have an account? Create one", type="tertiary", use_container_width=True):
                go("signup")

        # ----- Create account -----
        elif page == "signup":
            with st.form("signup", border=False):
                email = st.text_input("Email", placeholder="name@example.com").strip().lower()
                password = st.text_input("Password", type="password",
                                         help="8+ characters, upper and lower case, a number and a symbol.")
                password2 = st.text_input("Confirm password", type="password")
                submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if submitted:
                if password != password2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        client.sign_up(
                            ClientId=client_id,
                            SecretHash=secret_hash(email, client_id, client_secret),
                            Username=email,
                            Password=password,
                            UserAttributes=[{"Name": "email", "Value": email}],
                        )
                        st.session_state["pending_email"] = email
                        go("confirm")
                    except client.exceptions.ClientError as e:
                        st.error(error_text(e))
            if st.button("Already have an account? Sign in", type="tertiary", use_container_width=True):
                go("login")

        # ----- Confirm email with the code -----
        elif page == "confirm":
            email = st.session_state.get("pending_email", "")
            with st.form("confirm", border=False):
                code = st.text_input("Verification code", placeholder="6-digit code").strip()
                submitted = st.form_submit_button("Verify", type="primary", use_container_width=True)
            if submitted:
                try:
                    client.confirm_sign_up(ClientId=client_id,
                                           SecretHash=secret_hash(email, client_id, client_secret),
                                           Username=email, ConfirmationCode=code)
                    st.session_state["flash"] = ("Email verified. Your account is now waiting for "
                                                 "administrator approval.")
                    go("login")
                except client.exceptions.ClientError as e:
                    st.error(error_text(e))
            c1, c2 = st.columns(2)
            if c1.button("Send a new code", type="tertiary", use_container_width=True):
                try:
                    client.resend_confirmation_code(ClientId=client_id,
                                                    SecretHash=secret_hash(email, client_id, client_secret),
                                                    Username=email)
                    st.success("A new code was sent.")
                except client.exceptions.ClientError as e:
                    st.error(error_text(e))
            if c2.button("Back to sign in", type="tertiary", use_container_width=True):
                go("login")

    st.stop()

user = st.session_state["user"]

# ================= Top bar (logged in) =================
with st.container(key="topbar"):
    bar_left, bar_user, bar_out = st.columns([6, 3.2, 1], vertical_alignment="center")
    bar_left.markdown(f'<div class="brand">{logo()}<div><div class="brand-name">{APP_NAME}</div>'
                      f'<div class="brand-sub">MRI analysis</div></div></div>', unsafe_allow_html=True)
    bar_user.markdown(f'<div class="user"><span>{user["email"]}</span>'
                      f'<span class="avatar">{user["email"][:1].upper()}</span></div>', unsafe_allow_html=True)
    bar_out.button("Log out", on_click=logout, use_container_width=True)

# ================= Approval check =================
if APPROVED_GROUP not in user["groups"]:
    _, mid, _ = st.columns([1, 2, 1])
    with mid, st.container(key="card_pending"):
        st.markdown('<div class="card-title">Account pending approval</div>'
                    '<div class="card-sub" style="margin-bottom:0">Your account has been created and is '
                    "waiting for administrator approval. After you are approved, log out and sign in "
                    "again.</div>", unsafe_allow_html=True)
    st.stop()

# ================= Main app =================
left, right = st.columns(2, gap="medium")

with left, st.container(key="card_upload"):
    st.markdown('<div class="card-title">MRI scan</div>'
                '<div class="card-sub">Upload a brain MRI image (PNG, JPG or TIF).</div>', unsafe_allow_html=True)
    preview = st.empty()
    uploaded = st.file_uploader("MRI image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded:
        preview.image(uploaded, use_container_width=True)
        analyze = st.button("Analyze scan", type="primary", use_container_width=True)
    else:
        preview.markdown(f'<div class="placeholder">{UPLOAD_ICON}<div>No scan selected</div></div>',
                         unsafe_allow_html=True)
        analyze = False
        st.session_state.pop("result", None)

with right, st.container(key="card_result"):
    st.markdown('<div class="card-title">Analysis result</div>'
                '<div class="card-sub">Model output for the uploaded scan.</div>', unsafe_allow_html=True)
    if analyze:
        with st.spinner("Analyzing scan..."):
            try:
                resp = requests.post(
                    PREDICT_ENDPOINT,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                resp.raise_for_status()
                st.session_state["result"] = resp.json()
            except requests.exceptions.RequestException:
                st.error("The analysis service is not available right now. Please try again.")

    result = st.session_state.get("result")
    if result:
        found = result["tumor_detected"]
        st.image(base64.b64decode(result["image_png_base64"]), use_container_width=True)
        st.markdown(
            '<div class="tiles">'
            f'<div class="tile {"tile-bad" if found else "tile-good"}"><div class="tile-label">Finding</div>'
            f'<div class="tile-value {"bad" if found else "good"}">'
            f'{"Tumor detected" if found else "No tumor detected"}</div></div>'
            f'<div class="tile"><div class="tile-label">Affected area</div>'
            f'<div class="tile-value">{result["tumor_percent"]}%</div></div>'
            "</div>"
            '<div class="card-sub" style="margin-top:.6rem">Detected area is marked with a red box.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="placeholder">{UPLOAD_ICON}<div>Upload a scan and click '
                    "<b>Analyze scan</b><br>to see the result here.</div></div>", unsafe_allow_html=True)

st.markdown(f'<div class="footer">{DISCLAIMER}</div>', unsafe_allow_html=True)
