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

# Simple logo mark: blue rounded square with a pulse line
LOGO = """<svg width="34" height="34" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg">
<rect width="34" height="34" rx="8" fill="#1d4ed8"/>
<path d="M6 18h6l3-7 4 13 3-6h6" fill="none" stroke="#fff" stroke-width="2.4"
stroke-linecap="round" stroke-linejoin="round"/></svg>"""

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
      html, body, .stApp, button, input, textarea {font-family: 'Inter', sans-serif !important;}
      .stApp {background: #f4f6fa;}
      header[data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none !important;}
      .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1080px;}
      h1, h2, h3, h4 {color: #0f172a; letter-spacing: -0.01em;}

      /* white cards: forms and bordered containers */
      [data-testid="stForm"], [class*="st-key-card"] {
        background: #ffffff; border: 1px solid #e5e7eb !important; border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 4px 16px rgba(15,23,42,.05);
      }
      [data-testid="stForm"] {padding: 1.6rem 1.6rem 1.2rem;}

      .brand {display: flex; align-items: center; gap: .7rem;}
      .brand-name {font-size: 1.15rem; font-weight: 700; color: #0f172a;}
      .brand-sub {font-size: .8rem; color: #64748b; margin-top: -2px;}

      .login-head {text-align: center; margin: 3.5rem 0 1.4rem;}
      .login-head .brand {justify-content: center; margin-bottom: 1.2rem;}
      .login-head h2 {font-size: 1.5rem; margin: 0;}
      .login-head p {color: #64748b; margin: .3rem 0 0;}

      .topbar {display: flex; justify-content: space-between; align-items: center;
               background: #fff; border: 1px solid #e5e7eb; border-radius: 12px;
               padding: .8rem 1.1rem; margin-bottom: .3rem;}
      .user {color: #475569; font-size: .9rem; text-align: right; margin: 0;}

      .section-title {font-size: .8rem; font-weight: 600; color: #64748b;
                      text-transform: uppercase; letter-spacing: .06em; margin: 0 0 .6rem;}
      .pill {display: inline-block; padding: .45rem .9rem; border-radius: 999px;
             font-weight: 600; font-size: .95rem;}
      .pill-bad {background: #fee2e2; color: #991b1b;}
      .pill-good {background: #dcfce7; color: #166534;}
      [class*="st-key-card"] {padding: 1.2rem 1.3rem;}
      [data-testid="stImage"] img {max-height: 340px; object-fit: contain; border-radius: 8px;}
      .stat-label {font-size: .8rem; color: #64748b; margin-top: 1rem;}
      .stat-value {font-size: 2rem; font-weight: 700; color: #0f172a; line-height: 1.2; margin-bottom: .6rem;}
      .muted {color: #64748b; font-size: .9rem;}
      .empty {color: #94a3b8; text-align: center; padding: 3rem 1rem; font-size: .95rem;}
      .footer {text-align: center; color: #94a3b8; font-size: .8rem; margin-top: 2rem;}
      .page-note {text-align: center; color: #64748b; font-size: .85rem; margin-top: .8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def brand_html(sub="MRI analysis"):
    return (f'<div class="brand">{LOGO}<div><div class="brand-name">{APP_NAME}</div>'
            f'<div class="brand-sub">{sub}</div></div></div>')


def footer():
    st.markdown(f'<div class="footer">{DISCLAIMER}</div>', unsafe_allow_html=True)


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

    heads = {
        "login": ("Sign in", "Please log in to continue."),
        "signup": ("Create an account", "New accounts need approval before use."),
        "confirm": ("Verify your email", f"Enter the code sent to {st.session_state.get('pending_email', '')}."),
    }
    title, sub = heads[page]
    st.markdown(f'<div class="login-head">{brand_html()}<h2>{title}</h2><p>{sub}</p></div>',
                unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        if "flash" in st.session_state:
            st.success(st.session_state.pop("flash"))

        # ----- Sign in -----
        if page == "login":
            with st.form("login"):
                email = st.text_input("Email").strip().lower()
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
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
            with st.form("signup"):
                email = st.text_input("Email").strip().lower()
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
            if st.button("Already have an account? Log in", type="tertiary", use_container_width=True):
                go("login")

        # ----- Confirm email with the code -----
        elif page == "confirm":
            email = st.session_state.get("pending_email", "")
            with st.form("confirm"):
                code = st.text_input("Verification code").strip()
                submitted = st.form_submit_button("Verify", type="primary", use_container_width=True)
            if submitted:
                try:
                    client.confirm_sign_up(ClientId=client_id,
                                           SecretHash=secret_hash(email, client_id, client_secret),
                                           Username=email, ConfirmationCode=code)
                    st.session_state["flash"] = "Email verified. You can log in now."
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
            if c2.button("Back to log in", type="tertiary", use_container_width=True):
                go("login")

    st.stop()

user = st.session_state["user"]

# ================= Top bar (logged in) =================
bar_left, bar_user, bar_out = st.columns([6, 3, 1.2], vertical_alignment="center")
bar_left.markdown(brand_html(), unsafe_allow_html=True)
bar_user.markdown(f'<p class="user">{user["email"]}</p>', unsafe_allow_html=True)
bar_out.button("Log out", on_click=logout, use_container_width=True)
st.divider()

# ================= Approval check =================
if APPROVED_GROUP not in user["groups"]:
    _, mid, _ = st.columns([1, 2, 1])
    with mid, st.container(border=True, key="card_pending"):
        st.markdown("#### Account pending approval")
        st.markdown('<p class="muted">Your account has been created and is waiting for administrator '
                    "approval. After you are approved, log out and log in again.</p>",
                    unsafe_allow_html=True)
    st.stop()

# ================= Main app =================
left, right = st.columns(2, gap="large")

with left, st.container(border=True, key="card_upload"):
    st.markdown('<p class="section-title">MRI image</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded:
        st.image(uploaded, use_container_width=True)
        analyze = st.button("Analyze", type="primary", use_container_width=True)
    else:
        analyze = False
        st.session_state.pop("result", None)

with right, st.container(border=True, key="card_result"):
    st.markdown('<p class="section-title">Analysis result</p>', unsafe_allow_html=True)
    if analyze:
        with st.spinner("Analyzing image..."):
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
        if result["tumor_detected"]:
            st.markdown('<span class="pill pill-bad">Tumor detected</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill pill-good">No tumor detected</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-label">Tumor area (share of image)</div>'
                    f'<div class="stat-value">{result["tumor_percent"]}%</div>', unsafe_allow_html=True)
        st.image(base64.b64decode(result["image_png_base64"]),
                 caption="Detected area marked in red", use_container_width=True)
    else:
        st.markdown('<div class="empty">Upload an image and click <b>Analyze</b><br>'
                    "to see the result here.</div>", unsafe_allow_html=True)

footer()
