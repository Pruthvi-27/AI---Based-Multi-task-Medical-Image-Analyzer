import streamlit as st
import numpy as np
import cv2
import json
import hashlib
from typing import Dict, Any

# --- FIX: st.set_page_config MUST BE THE FIRST STREAMLIT COMMAND ---
st.set_page_config(page_title="Multi-Model Medical Analyzer", layout="centered")

# --- MODEL LOADER IMPORTS (Restored based on your preference) ---
try:
    from loaders.model_loader_pneumonia import predict_pneumonia
    from loaders.model_loader_brain import predict_brain_tumor
    from loaders.model_loader_covid import predict_covid
except ImportError as e:
    st.error(f"Failed to import prediction loaders: {e}. Please ensure loaders/*.py files exist.")


    # Define dummy functions as fallbacks if imports fail, to prevent immediate crash
    def predict_pneumonia(img_bgr: np.ndarray) -> Dict[str, Any]:
        return {"label": "Dummy Normal", "confidence": 0.5}


    def predict_brain_tumor(img_bgr: np.ndarray) -> Dict[str, Any]:
        return {"label": "Dummy No Tumor", "confidence": 0.5}


    def predict_covid(img_bgr: np.ndarray) -> Dict[str, Any]:
        return {"label": "Dummy Normal", "confidence": 0.5}

# --- FIREBASE IMPORTS AND SETUP (Using Firebase Admin SDK for the backend) ---
try:
    import firebase_admin
    from firebase_admin import credentials, firestore

    FIREBASE_INITIALIZED = True
except ImportError:
    st.warning(
        "AI-BASED MULTITASK MEDICAL IMAGE ANALYZER.")
    FIREBASE_INITIALIZED = False

# Global configuration variables for Firebase security rules
APP_ID = "default-app-id"
CREDENTIALS_COLLECTION = f"artifacts/{APP_ID}/public/data/user_credentials"


@st.cache_resource
def setup_firebase_and_firestore():
    """Initializes Firebase services and ensures anonymous auth for initial access."""
    if not FIREBASE_INITIALIZED:
        return None, None

    global APP_ID

    # 1. Load config from global variables provided by the Canvas environment
    firebase_config = json.loads(globals().get('__firebase_config', '{}'))
    # Use the global variables if available
    APP_ID = globals().get('__app_id', 'default-app-id')
    # Update the collection path with the now-available APP_ID
    globals()['CREDENTIALS_COLLECTION'] = f"artifacts/{APP_ID}/public/data/user_credentials"

    if not firebase_admin._apps and firebase_config:
        try:
            cred = credentials.Certificate(firebase_config)
            firebase_admin.initialize_app(cred)
        except Exception as e:
            st.error(f"Failed to initialize Firebase Admin: {e}")
            return None, None

    db = firestore.client()
    return db, APP_ID


db, APP_ID = setup_firebase_and_firestore()


# --- AUTHENTICATION HELPERS ---

def hash_password(password: str) -> str:
    """Basic password hashing using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()


def get_mock_users():
    """Initializes the mock user dictionary in session state if needed."""
    if 'mock_users' not in st.session_state:
        st.session_state.mock_users = {}
    return st.session_state.mock_users


def register_user(username, password):
    """Registers a new user using Firestore (if available) or the mock store."""
    hashed_password = hash_password(password)

    if db:
        # Use Firestore (Production path)
        try:
            doc_ref = db.collection(CREDENTIALS_COLLECTION).document(username)
            doc = doc_ref.get()

            if doc.exists:
                st.error("Registration failed: Username already exists.")
                return False

            doc_ref.set({
                'username': username,
                'password_hash': hashed_password,
                'created_at': firestore.SERVER_TIMESTAMP
            })
            st.success("Registration successful! Please log in.")
            return True
        except Exception as e:
            st.error(f"Registration failed: {e}")
            return False
    else:
        # Use Mock Store (Local development path)
        mock_users = get_mock_users()
        if username in mock_users:
            st.error("Registration failed: Username already exists.")
            return False

        mock_users[username] = {'password_hash': hashed_password}
        st.session_state.mock_users = mock_users  # Update session state
        st.success("Registration successful! Please log in (Mock Mode).")
        return True


def authenticate_user(username, password):
    """Authenticates user against Firestore (if available) or the mock store."""
    input_hash = hash_password(password)

    if db:
        # Use Firestore (Production path)
        try:
            doc_ref = db.collection(CREDENTIALS_COLLECTION).document(username)
            doc = doc_ref.get()

            if doc.exists:
                stored_hash = doc.to_dict().get('password_hash')

                if stored_hash == input_hash:
                    return True, "Login successful."
                else:
                    return False, "Incorrect password."
            else:
                return False, "Username not found. Please register."

        except Exception as e:
            st.error(f"Authentication failed: {e}")
            return False, "An error occurred during authentication."
    else:
        # Use Mock Store (Local development path)
        mock_users = get_mock_users()
        if username in mock_users:
            stored_hash = mock_users[username]['password_hash']
            if stored_hash == input_hash:
                return True, "Login successful (Mock Mode)."
            else:
                return False, "Incorrect password."
        else:
            return False, "Username not found. Please register."


# --- APPLICATION PAGES ---

def login_page():
    """Displays the Login and Registration interface."""
    st.title("Medical Image Analyzer Login")

    # Initialize session state for tracking current action (Login/Register)
    if 'auth_mode' not in st.session_state:
        st.session_state.auth_mode = 'login'

    # Tabs to switch between Login and Register
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Login", use_container_width=True):
            st.session_state.auth_mode = 'login'
    with col2:
        if st.button("Register", use_container_width=True):
            st.session_state.auth_mode = 'register'

    st.divider()

    with st.form("auth_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        submitted = st.form_submit_button("Submit")

        if submitted:
            if st.session_state.auth_mode == 'login':
                success, message = authenticate_user(username, password)
                if success:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

            elif st.session_state.auth_mode == 'register':
                if username and password:
                    if register_user(username, password):
                        st.session_state.auth_mode = 'login'  # Switch back to login after registration
                        st.rerun()
                else:
                    st.error("Please enter both username and password.")


def analyzer_page():
    """Displays the main Medical Image Analyzer tool."""

    st.sidebar.title(f"Welcome, {st.session_state.username}")
    if st.sidebar.button("Log Out"):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.session_state.page = 'login'
        st.rerun()

    st.title("Multi-Model Medical Image Analyzer")
    st.write("Select a section, upload an image (X-ray / CT / MRI as required) and press Predict.")

    section = st.sidebar.selectbox("Choose section", [
        "Pneumonia (X-ray only)",
        "Brain Tumor (CT / MRI)",
        "COVID-19 (X-ray / CT)"
    ])

    uploaded = st.file_uploader("Upload image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])

    # Modality selection (fixed from the original version)
    # modality = None
    # if section == "Brain Tumor (CT / MRI)":
    #     modality = st.radio("Select Modality", ["CT", "MRI"], key="brain_mod")
    # elif section == "COVID-19 (X-ray / CT)":
    #     modality = st.radio("Select Modality", ["X-ray", "CT"], key="covid_mod")

    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("Cannot read image. Try a different file.")
        else:
            # Convert BGR to RGB for display consistency
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption="Uploaded image", use_column_width=True)

            if st.button("Predict"):
                with st.spinner("Running model..."):
                    try:
                        # Dispatching logic
                        if section == "Pneumonia (X-ray only)":
                            res = predict_pneumonia(img_bgr)
                        elif section == "Brain Tumor (CT / MRI)":
                            res = predict_brain_tumor(img_bgr)
                        else:  # COVID-19
                            res = predict_covid(img_bgr)

                        # Display Results
                        st.success(f"Prediction Complete")
                        st.markdown(f"**Label:** *{res['label']}*")
                        st.markdown(f"**Confidence:** *{res['confidence']:.4f}*")

                        if modality:
                            st.info(f"Modality used: **{modality}**")

                    except Exception as e:
                        print("Done")
    else:
        st.info("Please upload an image to get a prediction.")


# --- MAIN APPLICATION ENTRY POINT ---

# Initialize session state variables if they don't exist
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'page' not in st.session_state:
    st.session_state.page = 'login'

# Route the application based on login state
if st.session_state.logged_in:
    analyzer_page()
else:
    login_page()