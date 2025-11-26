# filename: utility.py
import streamlit as st  
import hmac  
import random
import os


# def check_password():  
#     """Returns `True` if the user had the correct password."""  
#     def password_entered():  
#         """Checks whether a password entered by the user is correct."""  
#         if hmac.compare_digest(st.session_state["password"], os.getenv("password")):  
#             st.session_state["password_correct"] = True  
#             del st.session_state["password"]  # Don't store the password.  
#         else:  
#             st.session_state["password_correct"] = False  
#     # Return True if the passward is validated.  
#     if st.session_state.get("password_correct", False):  
#         return True  
#     # Show input for password.  
#     st.text_input(  
#         "Password", type="password", on_change=password_entered, key="password"  
#     )  
#     if "password_correct" in st.session_state:  
#         st.error("😕 Password incorrect")  
#     return False




import mysql.connector
import bcrypt
import os


def get_custom_css_modifier():
    return """
<style>
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
div[data-testid="stForm"] { border: 0 !important; padding: 0px; }
</style>
"""

# --- Database authentication function ---
def check_password_mysql(username, password):
    """Checks the username and password against the MySQL database."""
    try:
        db = mysql.connector.connect(
            host=os.getenv("DB_HOST"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASS"),
            database=os.getenv("DB_NAME")
        )
        cursor = db.cursor()
        cursor.execute("SELECT password FROM users WHERE username=%s", (username,))
        result = cursor.fetchone()
        cursor.close()
        db.close()

        if result:
            hashed_pw = result[0].encode('utf-8')
            return bcrypt.checkpw(password.encode('utf-8'), hashed_pw)
        return False
    except Exception as e:
        st.error(f"Database error: {e}")
        return False

# --- Main authentication function with UI ---
def check_user_credentials():
    """
    Displays the login UI and manages authentication.
    Returns True if the user is authenticated, False otherwise.
    """
    def authenticate_user():
        """Called when the login button is pressed."""
        if check_password_mysql(st.session_state["username"], st.session_state["password"]):
            st.session_state["authenticated"] = True
            # Optional: Clear password from session state for security
            del st.session_state["password"]
        else:
            st.session_state["authenticated"] = False

    # Check if the user is already authenticated
    if st.session_state.get("authenticated", False):
        return True

    # Display the login UI
    with st.form("login_form"):
        st.write("Please log in to continue")
        username = st.text_input("Username", key="username")
        password = st.text_input("Password", type="password", key="password")
        submit_button = st.form_submit_button("Login", on_click=authenticate_user)

    # Display an error message if authentication failed
    if "authenticated" in st.session_state and not st.session_state["authenticated"]:
        st.error("Invalid username or password.")
    
    return False