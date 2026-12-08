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

st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
      [data-testid="stToolbar"] {display: none;}
      .block-container {padding-top: 2.5rem; max-width: 1100px;}
      .hero {text-align: center; padding: 2.5rem 1rem 1rem;}
      .hero h1 {font-size: 2.4rem; margin-bottom: .3rem;}
      .hero p {color: #64748b; font-size: 1.05rem;}
      .card {border: 1px solid #e2e8f0; border-radius: .8rem; padding: 1.2rem 1.4rem; background: #fff;}
      .result-bad {background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
                   border-radius: .8rem; padding: 1rem 1.2rem; font-size: 1.2rem; font-weight: 600;}
      .result-good {background: #f0fdf4; border: 1px solid #bbf7d0; color: #166534;
                    border-radius: .8rem; padding: 1rem 1.2rem; font-size: 1.2rem; font-weight: 600;}
      .note {color: #64748b; font-size: .9rem;}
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
        "NotAuthorizedException": "Wrong email or password.",
        "UserNotFoundException": "No account with this email.",
        "UsernameExistsException": "An account with this email already exists.",
        "InvalidPasswordException": "Password is too weak. Use 8+ characters with upper and lower "
                                    "case letters, a number and a symbol.",
        "CodeMismatchException": "Wrong code. Please check your email.",
        "ExpiredCodeException": "The code expired. Click 'Send code again'.",
    }.get(code, e.response["Error"].get("Message", code))


def go(page):
    st.session_state["page"] = page
    st.rerun()


def logout():
    for key in ("user", "result", "page", "pending_email"):
        st.session_state.pop(key, None)


# ================= Login / sign-up pages (not logged in) =================
if "user" not in st.session_state:
    page = st.session_state.get("page", "login")
    client, client_id, client_secret = cognito()

    st.markdown('<div class="hero"><h1>🧠 Brain Tumor Detection</h1>'
                "<p>Upload a brain MRI scan and get an AI-based tumor check in seconds.</p></div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])

    with mid:
        # ----- Log in -----
        if page == "login":
            with st.form("login"):
                st.markdown("#### Log in")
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
                        st.error("This account needs extra steps. Please contact the admin.")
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
                st.markdown("#### Create account")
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
            if st.button("Already a user? Log in", type="tertiary", use_container_width=True):
                go("login")

        # ----- Confirm email with the code -----
        elif page == "confirm":
            email = st.session_state.get("pending_email", "")
            with st.form("confirm"):
                st.markdown("#### Check your email")
                st.caption(f"We sent a code to **{email}**.")
                code = st.text_input("Code").strip()
                submitted = st.form_submit_button("Confirm", type="primary", use_container_width=True)
            if submitted:
                try:
                    client.confirm_sign_up(ClientId=client_id,
                                           SecretHash=secret_hash(email, client_id, client_secret),
                                           Username=email, ConfirmationCode=code)
                    st.session_state["flash"] = "Email confirmed. You can log in now."
                    go("login")
                except client.exceptions.ClientError as e:
                    st.error(error_text(e))
            c1, c2 = st.columns(2)
            if c1.button("Send code again", type="tertiary", use_container_width=True):
                try:
                    client.resend_confirmation_code(ClientId=client_id,
                                                    SecretHash=secret_hash(email, client_id, client_secret),
                                                    Username=email)
                    st.success("New code sent.")
                except client.exceptions.ClientError as e:
                    st.error(error_text(e))
            if c2.button("Back to log in", type="tertiary", use_container_width=True):
                go("login")

        if "flash" in st.session_state:
            st.success(st.session_state.pop("flash"))
        st.markdown('<p class="note" style="text-align:center">New accounts need approval before use.</p>',
                    unsafe_allow_html=True)
    st.stop()

user = st.session_state["user"]

# ================= Sidebar (logged in) =================
with st.sidebar:
    st.markdown("### 👤 Account")
    st.write(user["email"])
    st.button("Log out", on_click=logout, use_container_width=True)
    st.divider()
    st.markdown("### ℹ️ About")
    st.caption("U-Net segmentation model trained on the LGG MRI dataset. "
               "The model marks the tumor area with a red box.")

# ================= Approval check =================
if APPROVED_GROUP not in user["groups"]:
    st.markdown('<div class="hero"><h1>⏳ Waiting for approval</h1>'
                "<p>Your account was created. An admin needs to approve it.<br>"
                "After you are approved, log out and log in again.</p></div>",
                unsafe_allow_html=True)
    st.stop()

# ================= Main app =================
st.markdown("## 🧠 Brain Tumor Detection")
st.markdown('<p class="note">Upload a brain MRI image. This result may not be final. '
            "Please take proper guidance.</p>", unsafe_allow_html=True)

left, right = st.columns(2, gap="large")

with left:
    st.markdown("#### 1. Upload MRI")
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "tif", "tiff"],
                                label_visibility="collapsed")
    if uploaded:
        st.image(uploaded, caption="Your image", use_container_width=True)
        analyze = st.button("Analyze", type="primary", use_container_width=True)
    else:
        analyze = False
        st.session_state.pop("result", None)
        st.info("Supported: PNG, JPG, TIF")

with right:
    st.markdown("#### 2. Result")
    if analyze:
        with st.spinner("Analyzing..."):
            try:
                resp = requests.post(
                    PREDICT_ENDPOINT,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                resp.raise_for_status()
                st.session_state["result"] = resp.json()
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach the inference API: {e}")
                st.stop()

    result = st.session_state.get("result")
    if result:
        if result["tumor_detected"]:
            st.markdown('<div class="result-bad">⚠️ Tumor detected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-good">✅ No tumor detected</div>', unsafe_allow_html=True)
        st.write("")
        st.metric("Tumor area (of image)", f"{result['tumor_percent']}%")
        st.image(base64.b64decode(result["image_png_base64"]),
                 caption="Red box = detected tumor area", use_container_width=True)
    else:
        st.markdown('<div class="card note">The result will appear here after you click '
                    "<b>Analyze</b>.</div>", unsafe_allow_html=True)

st.divider()
with st.expander("How it works"):
    st.write("1. Your image is sent to the inference API.\n"
             "2. The U-Net model marks each pixel as tumor or not.\n"
             "3. Tumor areas get a red box, and the page shows the result.")
