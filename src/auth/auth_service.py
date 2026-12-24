"""Authentication service with SQLite storage, PBKDF2 hashing, SMTP OTP emails, and OAuth 2.0."""

from email.message import EmailMessage  # Import EmailMessage for composing multipart OTP emails
import hashlib  # Import hashlib for PBKDF2-HMAC-SHA256 password hashing
import hmac  # Import hmac for constant-time digest and OTP comparisons
import os  # Import os to read SMTP and OAuth environment variables
from pathlib import Path  # Import Path for SQLite database path handling
import re  # Import regex module for email format validation
import secrets  # Import secrets for cryptographically secure salts and OTP codes
import smtplib  # Import smtplib to deliver OTP emails via SMTP / SMTP_SSL
import sqlite3  # Import sqlite3 for local user and OTP token persistence
import time  # Import time for Unix timestamps and OTP expiration checks
from typing import Any, Dict, Optional, Tuple  # Import type annotation helpers
from urllib.parse import urlencode  # Import urlencode to build OAuth authorization query strings

import httpx  # Import httpx for Google and GitHub OAuth 2.0 HTTP requests

from src.config import DATA_DIR  # Import project data directory constant

DEFAULT_AUTH_DB_PATH = DATA_DIR / "smarthire_users.db"  # Default SQLite file path for user accounts and OTP tokens
OTP_TTL_SECONDS = 600  # 10 minutes — OTP validity window in seconds
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")  # Precompiled basic email syntax validator


def _hash_password(password: str, salt: Optional[str] = None) -> str:  # Define PBKDF2 password hashing helper
    """Hash password with PBKDF2-HMAC-SHA256 and a random 16-byte hex salt."""
    salt_val = salt or secrets.token_hex(16)  # Reuse supplied salt or generate a 16-byte random hex salt
    digest = hashlib.pbkdf2_hmac(  # Derive password digest using PBKDF2-HMAC-SHA256
        "sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000  # 120,000 iterations over UTF-8 bytes
    ).hex()  # Encode binary digest bytes as lowercase hex string
    return f"{salt_val}${digest}"  # Store salt and hash separated by '$'


def _verify_password(password: str, stored_hash: str) -> bool:  # Define constant-time password verifier
    """Verify plaintext password against stored `salt$digest` string."""
    if not stored_hash or "$" not in stored_hash:  # Reject empty or malformed stored hash strings
        return False  # Verification fails on invalid hash format
    salt_val, expected_digest = stored_hash.split("$", 1)  # Split stored value into salt and expected hex digest
    computed = _hash_password(password, salt=salt_val).split("$", 1)[1]  # Recompute digest with the stored salt
    return hmac.compare_digest(computed, expected_digest)  # Compare digests in constant time to prevent timing leaks


def get_smtp_config() -> Dict[str, Any]:  # Define reader for SMTP environment configuration
    """Read SMTP settings from environment variables."""
    user = os.getenv("SMARTHIRE_SMTP_USER", "").strip()  # Read SMTP login username
    password = os.getenv("SMARTHIRE_SMTP_PASS", "").strip()  # Read SMTP password or app password
    host = os.getenv("SMARTHIRE_SMTP_HOST", "smtp.gmail.com").strip()  # Read SMTP server host (default Gmail)
    port = int(os.getenv("SMARTHIRE_SMTP_PORT", "465"))  # Parse SMTP server port (default 465 SSL)
    sender = os.getenv("SMARTHIRE_SMTP_FROM", user or "noreply@smarthire.local").strip()  # Determine From address with fallback
    return {  # Return structured SMTP configuration dictionary
        "configured": bool(user and password),  # True only when both username and password are present
        "host": host,  # SMTP hostname
        "port": port,  # SMTP numeric port
        "user": user,  # SMTP auth username
        "password": password,  # SMTP auth password
        "sender": sender,  # Sender email header value
    }  # End of SMTP config dict


def get_oauth_config() -> Dict[str, Any]:  # Define reader for Google/GitHub OAuth environment configuration
    """Read Google and GitHub OAuth 2.0 settings from environment variables."""
    redirect_uri = os.getenv("SMARTHIRE_REDIRECT_URI", "http://localhost:8501").strip()  # Read OAuth callback redirect URI
    g_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()  # Read Google OAuth client ID
    g_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()  # Read Google OAuth client secret
    gh_id = os.getenv("GITHUB_CLIENT_ID", "").strip()  # Read GitHub OAuth client ID
    gh_secret = os.getenv("GITHUB_CLIENT_SECRET", "").strip()  # Read GitHub OAuth client secret
    return {  # Return structured OAuth configuration dictionary
        "redirect_uri": redirect_uri,  # Shared callback URL
        "google_configured": bool(g_id and g_secret),  # True when Google credentials are both set
        "google_client_id": g_id,  # Google client ID
        "google_client_secret": g_secret,  # Google client secret
        "github_configured": bool(gh_id and gh_secret),  # True when GitHub credentials are both set
        "github_client_id": gh_id,  # GitHub client ID
        "github_client_secret": gh_secret,  # GitHub client secret
    }  # End of OAuth config dict


def send_otp_email(to_email: str, full_name: str, code: str, purpose: str) -> Dict[str, Any]:  # Define OTP email sender with local preview fallback
    """
    Send a 6-digit OTP email in real time via SMTP when configured,
    or return a structured local preview payload when SMTP credentials are absent.
    """
    purpose_titles = {  # Map OTP purpose codes to (email_subject, heading_text) tuples
        "verify_email": ("Verify your SmartHire account", "Email Verification Code"),  # Registration verification copy
        "reset_password": ("Reset your SmartHire password", "Password Reset Code"),  # Password reset copy
        "login_otp": ("Your SmartHire one-time sign-in code", "One-Time Login Code"),  # Passwordless login copy
    }  # End of purpose_titles map
    subject, heading = purpose_titles.get(purpose, ("SmartHire Security Code", "Verification Code"))  # Look up titles with default fallback
    body_text = (  # Build plain-text fallback email body
        f"Hi {full_name or 'Intern'},\n\n"  # Greeting line with name fallback
        f"Your SmartHire {heading} is: {code}\n"  # OTP code line
        f"This code expires in 10 minutes.\n\n"  # Expiration notice
        f"— SmartHire Career & Job Matching Engine"  # Signature line
    )  # End of plain-text body
    # Build styled HTML alternative body containing the 6-digit OTP code.
    body_html = f"""
    <div style="font-family:Arial,sans-serif;max-width:520px;margin:auto;padding:24px;border-radius:14px;background:#fdf9fc;border:1px solid #e9d5ff;">
        <h2 style="color:#881337;margin-top:0;">💼 SmartHire — {heading}</h2>
        <p style="color:#1f1024;">Hi <b>{full_name or 'Intern'}</b>,</p>
        <p style="color:#4a254f;">Use the 6-digit verification code below to continue:</p>
        <div style="font-size:28px;font-weight:800;letter-spacing:6px;color:#581c87;background:#ffffff;padding:14px 20px;border-radius:10px;border:1px dashed #881337;text-align:center;">
            {code}
        </div>
        <p style="font-size:12px;color:#6b7280;margin-top:16px;">Expires in 10 minutes. Ignore if you did not request this.</p>
    </div>
    """  # End of HTML email body

    smtp_cfg = get_smtp_config()  # Load SMTP settings from environment
    if not smtp_cfg["configured"]:  # Return local preview payload when SMTP credentials are missing
        return {  # Return non-delivered preview response including OTP for UI display
            "delivered": False,  # Indicate email was not sent over network
            "delivery_mode": "local_preview",  # Signal local inbox preview mode
            "to_email": to_email,  # Intended recipient email
            "subject": subject,  # Email subject line
            "code": code,  # Expose OTP code for local preview UI
            "message": "SMTP credentials not configured — displaying real-time OTP in Local Mail Inbox Preview.",  # User-facing status text
        }  # End of local preview return dict

    msg = EmailMessage()  # Construct new MIME email message object
    msg["Subject"] = subject  # Set Subject header
    msg["From"] = smtp_cfg["sender"]  # Set From header
    msg["To"] = to_email  # Set To header
    msg.set_content(body_text)  # Attach plain-text message body
    msg.add_alternative(body_html, subtype="html")  # Attach HTML alternative representation

    try:  # Attempt live SMTP delivery
        if smtp_cfg["port"] == 465:  # Use implicit TLS/SSL connection for port 465
            with smtplib.SMTP_SSL(smtp_cfg["host"], smtp_cfg["port"], timeout=15) as server:  # Open SSL SMTP session with 15s timeout
                server.login(smtp_cfg["user"], smtp_cfg["password"])  # Authenticate with SMTP server
                server.send_message(msg)  # Transmit composed email message
        else:  # Use plain SMTP upgraded with STARTTLS for other ports (e.g., 587)
            with smtplib.SMTP(smtp_cfg["host"], smtp_cfg["port"], timeout=15) as server:  # Open SMTP session with 15s timeout
                server.starttls()  # Upgrade connection to TLS encryption
                server.login(smtp_cfg["user"], smtp_cfg["password"])  # Authenticate with SMTP server
                server.send_message(msg)  # Transmit composed email message
        return {  # Return success payload after live delivery
            "delivered": True,  # Mark email as delivered
            "delivery_mode": "smtp_live",  # Signal live SMTP delivery mode
            "to_email": to_email,  # Recipient address
            "subject": subject,  # Email subject
            "code": None,  # Omit raw OTP code when sent live
            "message": f"Verification email sent live to {to_email} via {smtp_cfg['host']}.",  # Confirmation status text
        }  # End of SMTP success dict
    except Exception as exc:  # Catch network/auth errors during SMTP send
        return {  # Fall back to error preview payload so flow remains testable
            "delivered": False,  # Mark live delivery as failed
            "delivery_mode": "smtp_error",  # Signal SMTP error fallback mode
            "to_email": to_email,  # Recipient address
            "subject": subject,  # Email subject
            "code": code,  # Expose OTP in fallback preview payload
            "message": f"SMTP send failed ({exc}); fallback OTP shown in preview.",  # Diagnostic status message
        }  # End of SMTP error dict


class AuthService:  # SQLite-backed user account, password, OTP, and OAuth manager
    """SQLite-backed authentication & OTP verification manager."""

    def __init__(self, db_path: Optional[Path] = None) -> None:  # Initialize service, schema, and demo users
        self.db_path = Path(db_path or DEFAULT_AUTH_DB_PATH)  # Store resolved database Path object
        self.db_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists
        self._init_schema()  # Create database tables if missing
        self._seed_demo_user()  # Insert built-in demo accounts if absent

    def _connect(self) -> sqlite3.Connection:  # Helper opening a row-dict-capable SQLite connection
        conn = sqlite3.connect(self.db_path)  # Connect to the SQLite database file
        conn.row_factory = sqlite3.Row  # Enable column-name access on query result rows
        return conn  # Return configured connection

    def _init_schema(self) -> None:  # Create users and otp_tokens tables idempotently
        with self._connect() as conn:  # Open transactional connection
            # Create the users table storing credentials, provider, verification flag, and timestamp.
            conn.execute(  # Execute schema DDL for users table
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT 'email',
                    is_verified INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """  # Close users table DDL string
            )  # End of users table DDL
            # Create the otp_tokens table tracking active, expiring, and consumed one-time codes.
            conn.execute(  # Execute schema DDL for otp_tokens table
                """
                CREATE TABLE IF NOT EXISTS otp_tokens (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    code TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    consumed INTEGER NOT NULL DEFAULT 0
                )
                """  # Close otp_tokens table DDL string
            )  # End of otp_tokens table DDL

    def _seed_demo_user(self) -> None:  # Ensure default demo accounts exist in the users table
        seed_accounts = [  # List of (full_name, email, plaintext_password) tuples to seed
            ("Teja (CS Intern)", "intern@smarthire.edu", "smarthire123"),  # Default student intern demo account
            ("janakiram", "janakiram@smarthire.edu", "smarthire123"),  # Secondary demo account
        ]  # End of seed_accounts list
        with self._connect() as conn:  # Open transactional connection
            for full_name, email, raw_pw in seed_accounts:  # Check each demo account individually
                row = conn.execute(  # Query whether email already exists
                    "SELECT id FROM users WHERE email = ?", (email,)  # Parameterized lookup by email
                ).fetchone()  # Retrieve first matching row or None
                if row is None:  # Insert account only if missing
                    # Insert pre-verified email demo account with PBKDF2-hashed password.
                    conn.execute(  # Execute INSERT for seeded demo account
                        """
                        INSERT INTO users (full_name, email, password_hash, provider, is_verified, created_at)
                        VALUES (?, ?, ?, 'email', 1, ?)
                        """,  # Close demo seed INSERT SQL
                        (full_name, email, _hash_password(raw_pw), time.time()),  # Bind name, email, salted hash, and timestamp
                    )  # End of seed INSERT

    def _issue_otp(self, email: str, purpose: str) -> str:  # Generate and store a fresh 6-digit OTP code
        code = f"{secrets.randbelow(900000) + 100000}"  # Cryptographically random 6-digit code (100000-999999)
        expires_at = time.time() + OTP_TTL_SECONDS  # Compute Unix expiration timestamp
        with self._connect() as conn:  # Open transactional connection
            conn.execute(  # Invalidate any previously unconsumed OTPs for same email and purpose
                "UPDATE otp_tokens SET consumed = 1 WHERE email = ? AND purpose = ? AND consumed = 0",  # SQL invalidation update
                (email, purpose),  # Bind target email and purpose
            )  # End of invalidation UPDATE
            conn.execute(  # Insert the newly issued OTP record
                "INSERT INTO otp_tokens (email, purpose, code, expires_at, consumed) VALUES (?, ?, ?, ?, 0)",  # SQL insert statement
                (email, purpose, code, expires_at),  # Bind token fields
            )  # End of token INSERT
        return code  # Return generated 6-digit OTP string

    def _consume_otp(self, email: str, purpose: str, code: str) -> Tuple[bool, str]:  # Validate and consume an active OTP code
        cleaned_code = (code or "").strip()  # Normalize input OTP string
        if not cleaned_code:  # Reject empty code input
            return False, "Please enter the 6-digit verification code."  # Return validation failure
        now = time.time()  # Capture current timestamp for expiry comparison
        with self._connect() as conn:  # Open transactional connection
            # Fetch the most recent unconsumed OTP token matching email and purpose.
            row = conn.execute(  # Execute lookup for latest active OTP token
                """
                SELECT id, code, expires_at
                FROM otp_tokens
                WHERE email = ? AND purpose = ? AND consumed = 0
                ORDER BY id DESC LIMIT 1
                """,  # Close active OTP SELECT SQL
                (email, purpose),  # Bind lookup parameters
            ).fetchone()  # Fetch latest active token row or None
            if row is None:  # Handle absence of active OTP token
                return False, "No active verification code found. Please request a new code."  # Return missing-code error
            if now > float(row["expires_at"]):  # Reject expired OTP token
                return False, "Verification code has expired. Please request a new code."  # Return expiry error
            if not hmac.compare_digest(str(row["code"]), cleaned_code):  # Compare codes in constant time
                return False, "Invalid verification code. Please check and try again."  # Return mismatch error
            conn.execute("UPDATE otp_tokens SET consumed = 1 WHERE id = ?", (row["id"],))  # Mark verified token as consumed
        return True, "Code verified."  # Return success flag and confirmation message

    def register_user(self, full_name: str, email: str, password: str) -> Dict[str, Any]:  # Register new account and dispatch verification OTP
        """Register a new user (or resend verification for unverified email) and send OTP."""
        clean_name = (full_name or "").strip()  # Trim whitespace from full name
        clean_email = (email or "").strip().lower()  # Normalize email to lowercase trimmed string
        if len(clean_name) < 2:  # Enforce minimum full name length
            return {"ok": False, "message": "Please enter your full name (at least 2 characters)."}  # Return validation error
        if not _EMAIL_RE.match(clean_email):  # Validate email address format with regex
            return {"ok": False, "message": "Please enter a valid email address."}  # Return email error
        if len(password or "") < 6:  # Enforce minimum password length of 6 characters
            return {"ok": False, "message": "Password must be at least 6 characters long."}  # Return password error

        with self._connect() as conn:  # Open transactional connection
            existing = conn.execute(  # Check if email is already registered
                "SELECT id, is_verified FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Retrieve existing row or None
            if existing is not None and int(existing["is_verified"]) == 1:  # Block duplicate registration for verified emails
                return {"ok": False, "message": "An account with this email already exists. Please sign in."}  # Return duplicate error

            pw_hash = _hash_password(password)  # Hash plaintext password with PBKDF2
            if existing is None:  # Insert brand-new unverified user row
                # Create unverified email user record with current timestamp.
                conn.execute(  # Execute INSERT for newly registered unverified user
                    """
                    INSERT INTO users (full_name, email, password_hash, provider, is_verified, created_at)
                    VALUES (?, ?, ?, 'email', 0, ?)
                    """,  # Close user registration INSERT SQL
                    (clean_name, clean_email, pw_hash, time.time()),  # Bind user registration fields
                )  # End of INSERT
            else:  # Refresh name and password for previously unverified signup attempt
                conn.execute(  # Update pending unverified user record
                    "UPDATE users SET full_name = ?, password_hash = ? WHERE id = ?",  # Parameterized update
                    (clean_name, pw_hash, existing["id"]),  # Bind updated name, hash, and row ID
                )  # End of UPDATE

        code = self._issue_otp(clean_email, "verify_email")  # Issue new email verification OTP
        mail_res = send_otp_email(clean_email, clean_name, code, "verify_email")  # Send OTP via SMTP or return preview payload
        return {  # Return registration result with mail delivery info
            "ok": True,  # Mark signup step succeeded
            "email": clean_email,  # Normalized email address
            "full_name": clean_name,  # Trimmed full name
            "mail": mail_res,  # Email delivery/preview payload
            "message": f"Account created! {mail_res['message']}",  # Combined user-facing message
        }  # End of register_user return dict

    def verify_email_otp(self, email: str, code: str) -> Dict[str, Any]:  # Verify registration OTP and activate account
        """Verify email OTP and activate the user account."""
        clean_email = (email or "").strip().lower()  # Normalize email address
        ok, msg = self._consume_otp(clean_email, "verify_email", code)  # Validate and consume verification OTP
        if not ok:  # Abort if OTP check failed
            return {"ok": False, "message": msg}  # Propagate OTP failure reason

        with self._connect() as conn:  # Open transactional connection
            conn.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (clean_email,))  # Activate account verification flag
            user = conn.execute(  # Fetch public user fields for session creation
                "SELECT full_name, email, provider FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Retrieve user row or None

        if user is None:  # Guard against missing user record
            return {"ok": False, "message": "Account not found."}  # Return not-found error
        return {  # Return authenticated user payload
            "ok": True,  # Indicate verification succeeded
            "user": dict(user),  # Convert sqlite3.Row to plain dict
            "message": "Email verified successfully! Signing you in...",  # Confirmation text
        }  # End of verify_email_otp return dict

    def login_with_password(self, email: str, password: str) -> Dict[str, Any]:  # Authenticate using email or full name and password
        """Authenticate a user by username (full_name) or email and password."""
        clean_identifier = (email or "").strip().lower()  # Normalize username/email identifier
        if not clean_identifier or not (password or ""):  # Reject blank identifier or password
            return {"ok": False, "needs_verification": False, "message": "Incorrect username or password."}  # Return generic auth failure

        with self._connect() as conn:  # Open transactional connection
            # Look up candidate accounts matching either email or full_name case-insensitively.
            candidates = conn.execute(  # Execute query matching email or full_name
                """
                SELECT full_name, email, password_hash, provider, is_verified
                FROM users
                WHERE LOWER(email) = ? OR LOWER(full_name) = ?
                """,  # Close login candidate SELECT SQL
                (clean_identifier, clean_identifier),  # Bind normalized identifier to both filters
            ).fetchall()  # Fetch all matching candidate rows

        matched_user = None  # Track first candidate whose password hash matches
        for row in candidates:  # Test password against every candidate row
            if _verify_password(password, str(row["password_hash"])):  # Verify password in constant time
                matched_user = row  # Save matching account row
                break  # Stop searching after first valid match

        if matched_user is None:  # Handle invalid username or password
            return {"ok": False, "needs_verification": False, "message": "Incorrect username or password."}  # Return generic failure

        if int(matched_user["is_verified"]) == 0:  # Block sign-in until email OTP verification completes
            return {  # Signal UI to prompt for OTP verification
                "ok": False,  # Login denied for unverified account
                "needs_verification": True,  # Trigger verification flow
                "email": str(matched_user["email"]),  # Return canonical account email
                "message": "Your email is not verified yet. Please verify your OTP code first.",  # User prompt message
            }  # End of unverified return dict

        return {  # Return authenticated session user payload
            "ok": True,  # Login succeeded
            "user": {  # Public user profile fields
                "full_name": matched_user["full_name"],  # User display name
                "email": matched_user["email"],  # User email address
                "provider": matched_user["provider"],  # Auth provider name
            },  # End of user dict
            "message": "Login successful.",  # Confirmation message
        }  # End of login_with_password return dict

    def request_password_reset(self, email: str) -> Dict[str, Any]:  # Issue password reset OTP for an existing email
        """Send a 6-digit password reset OTP to an existing user email."""
        clean_email = (email or "").strip().lower()  # Normalize email address
        if not _EMAIL_RE.match(clean_email):  # Validate email syntax
            return {"ok": False, "message": "Please enter a valid email address."}  # Return format error

        with self._connect() as conn:  # Open transactional connection
            user = conn.execute(  # Check whether an account with this email exists
                "SELECT full_name, email FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Fetch user row or None

        if user is None:  # Abort if email is not registered
            return {"ok": False, "message": "No account found with that email address."}  # Return not-found message

        code = self._issue_otp(clean_email, "reset_password")  # Generate fresh password reset OTP
        mail_res = send_otp_email(clean_email, str(user["full_name"]), code, "reset_password")  # Deliver OTP via SMTP or local preview
        return {  # Return dispatch result dictionary
            "ok": True,  # Reset code issued successfully
            "email": clean_email,  # Normalized recipient email
            "mail": mail_res,  # Email delivery/preview payload
            "message": mail_res["message"],  # User-facing delivery status message
        }  # End of request_password_reset return dict

    def reset_password_with_otp(self, email: str, code: str, new_password: str) -> Dict[str, Any]:  # Verify reset OTP and replace password
        """Verify reset OTP and update the user's password."""
        clean_email = (email or "").strip().lower()  # Normalize email address
        if len(new_password or "") < 6:  # Enforce minimum new password length
            return {"ok": False, "message": "New password must be at least 6 characters long."}  # Return length error

        ok, msg = self._consume_otp(clean_email, "reset_password", code)  # Validate and consume reset OTP
        if not ok:  # Abort if OTP verification failed
            return {"ok": False, "message": msg}  # Return OTP error message

        with self._connect() as conn:  # Open transactional connection
            conn.execute(  # Update password hash and ensure account is marked verified
                "UPDATE users SET password_hash = ?, is_verified = 1 WHERE email = ?",  # Parameterized update
                (_hash_password(new_password), clean_email),  # Bind new PBKDF2 hash and email
            )  # End of password UPDATE
        return {"ok": True, "message": "Password reset successfully! You can now sign in."}  # Return confirmation payload

    def request_login_otp(self, email: str) -> Dict[str, Any]:  # Issue passwordless login OTP (creating user if new)
        """Send a one-time email login OTP (creates lightweight user record if new)."""
        clean_email = (email or "").strip().lower()  # Normalize email address
        if not _EMAIL_RE.match(clean_email):  # Validate email syntax
            return {"ok": False, "message": "Please enter a valid email address."}  # Return format error

        with self._connect() as conn:  # Open transactional connection
            user = conn.execute(  # Look up existing account by email
                "SELECT full_name, email FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Fetch user row or None
            if user is None:  # Auto-create lightweight account for first-time OTP users
                inferred_name = clean_email.split("@")[0].replace(".", " ").title()  # Derive readable display name from email local-part
                # Insert unverified email_otp user with random password hash.
                conn.execute(  # Execute INSERT for new email_otp user record
                    """
                    INSERT INTO users (full_name, email, password_hash, provider, is_verified, created_at)
                    VALUES (?, ?, ?, 'email_otp', 0, ?)
                    """,  # Close email_otp INSERT SQL
                    (inferred_name, clean_email, _hash_password(secrets.token_hex(16)), time.time()),  # Bind new user record fields
                )  # End of INSERT
                full_name = inferred_name  # Use inferred name for OTP email greeting
            else:  # Reuse existing account's stored full name
                full_name = str(user["full_name"])  # Convert name to string

        code = self._issue_otp(clean_email, "login_otp")  # Issue fresh one-time login OTP
        mail_res = send_otp_email(clean_email, full_name, code, "login_otp")  # Send OTP via SMTP or local preview
        return {"ok": True, "email": clean_email, "mail": mail_res, "message": mail_res["message"]}  # Return dispatch result

    def login_with_otp(self, email: str, code: str) -> Dict[str, Any]:  # Authenticate user via one-time email OTP
        """Verify one-time login OTP and return authenticated user."""
        clean_email = (email or "").strip().lower()  # Normalize email address
        ok, msg = self._consume_otp(clean_email, "login_otp", code)  # Validate and consume login OTP
        if not ok:  # Abort if OTP verification failed
            return {"ok": False, "message": msg}  # Return OTP error message

        with self._connect() as conn:  # Open transactional connection
            conn.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (clean_email,))  # Mark user email verified upon successful OTP login
            user = conn.execute(  # Fetch public profile fields
                "SELECT full_name, email, provider FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Retrieve user row
        return {"ok": True, "user": dict(user), "message": "Signed in via Email OTP!"}  # Return authenticated user payload

    def upsert_oauth_user(self, provider: str, full_name: str, email: str) -> Dict[str, Any]:  # Insert or update a verified OAuth account
        """Create or update a verified OAuth user (Google / GitHub)."""
        clean_email = (email or "").strip().lower()  # Normalize OAuth email address
        clean_name = (full_name or clean_email.split("@")[0]).strip()  # Clean display name or derive from email
        with self._connect() as conn:  # Open transactional connection
            existing = conn.execute(  # Check if user already exists by email
                "SELECT id FROM users WHERE email = ?", (clean_email,)  # Parameterized lookup
            ).fetchone()  # Retrieve existing row or None
            if existing is None:  # Create new verified OAuth user record
                # Insert verified OAuth account with a random non-guessable password hash.
                conn.execute(  # Execute INSERT for new verified OAuth user
                    """
                    INSERT INTO users (full_name, email, password_hash, provider, is_verified, created_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,  # Close OAuth user INSERT SQL
                    (clean_name, clean_email, _hash_password(secrets.token_hex(16)), provider, time.time()),  # Bind OAuth user fields
                )  # End of INSERT
            else:  # Update existing account's name, provider, and verification status
                conn.execute(  # Persist updated OAuth metadata
                    "UPDATE users SET full_name = ?, provider = ?, is_verified = 1 WHERE id = ?",  # Parameterized update
                    (clean_name, provider, existing["id"]),  # Bind updated name, provider, and row ID
                )  # End of UPDATE
        return {"full_name": clean_name, "email": clean_email, "provider": provider}  # Return normalized user summary


def build_google_auth_url(state: str) -> Optional[str]:  # Construct Google OAuth 2.0 authorization URL
    cfg = get_oauth_config()  # Load OAuth environment configuration
    if not cfg["google_configured"]:  # Return None when Google credentials are absent
        return None  # Signal Google OAuth is unavailable
    params = {  # Query parameters required by Google OAuth 2.0 endpoint
        "client_id": cfg["google_client_id"],  # Registered Google client ID
        "redirect_uri": cfg["redirect_uri"],  # Configured callback URL
        "response_type": "code",  # Authorization code grant flow
        "scope": "openid email profile",  # Request ID token, email, and profile info
        "state": f"google:{state}",  # Namespace CSRF state token with provider prefix
        "access_type": "offline",  # Request offline access capability
        "prompt": "select_account",  # Force Google account chooser prompt
    }  # End of Google params dict
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"  # Return full encoded authorization URL


def build_github_auth_url(state: str) -> Optional[str]:  # Construct GitHub OAuth 2.0 authorization URL
    cfg = get_oauth_config()  # Load OAuth environment configuration
    if not cfg["github_configured"]:  # Return None when GitHub credentials are absent
        return None  # Signal GitHub OAuth is unavailable
    params = {  # Query parameters required by GitHub OAuth authorize endpoint
        "client_id": cfg["github_client_id"],  # Registered GitHub client ID
        "redirect_uri": cfg["redirect_uri"],  # Configured callback URL
        "scope": "read:user user:email",  # Request user profile and email read access
        "state": f"github:{state}",  # Namespace CSRF state token with provider prefix
    }  # End of GitHub params dict
    return f"https://github.com/login/oauth/authorize?{urlencode(params)}"  # Return full encoded authorization URL


def exchange_oauth_code(provider: str, code: str) -> Dict[str, Any]:  # Exchange OAuth authorization code for profile details
    """Exchange Google or GitHub OAuth 2.0 authorization code for user profile."""
    cfg = get_oauth_config()  # Load OAuth credentials and redirect URI
    try:  # Wrap external HTTP calls to return structured errors
        if provider == "google":  # Handle Google OAuth 2.0 token and userinfo exchange
            token_resp = httpx.post(  # Exchange authorization code for Google access token
                "https://oauth2.googleapis.com/token",  # Google token endpoint
                data={  # Form-encoded OAuth token request payload
                    "code": code,  # Authorization code from callback
                    "client_id": cfg["google_client_id"],  # Google client ID
                    "client_secret": cfg["google_client_secret"],  # Google client secret
                    "redirect_uri": cfg["redirect_uri"],  # Matching redirect URI
                    "grant_type": "authorization_code",  # Standard code exchange grant
                },  # End of form data
                timeout=15.0,  # 15-second HTTP timeout
            )  # End of token POST call
            token_resp.raise_for_status()  # Raise on non-2xx HTTP responses
            access_token = token_resp.json()["access_token"]  # Extract bearer access token from JSON response
            user_resp = httpx.get(  # Fetch Google user profile using bearer token
                "https://www.googleapis.com/oauth2/v2/userinfo",  # Google userinfo endpoint
                headers={"Authorization": f"Bearer {access_token}"},  # Attach bearer auth header
                timeout=15.0,  # 15-second HTTP timeout
            )  # End of userinfo GET call
            user_resp.raise_for_status()  # Raise on non-2xx HTTP responses
            profile = user_resp.json()  # Parse user profile JSON
            return {  # Return normalized Google user payload
                "ok": True,  # Exchange succeeded
                "provider": "google",  # Provider identifier
                "full_name": profile.get("name") or profile.get("email", "Google User"),  # Display name with fallbacks
                "email": profile["email"],  # Verified Google email address
            }  # End of Google profile return dict

        if provider == "github":  # Handle GitHub OAuth 2.0 token and profile exchange
            token_resp = httpx.post(  # Exchange authorization code for GitHub access token
                "https://github.com/login/oauth/access_token",  # GitHub token endpoint
                headers={"Accept": "application/json"},  # Request JSON instead of URL-encoded response
                data={  # Form-encoded token exchange payload
                    "client_id": cfg["github_client_id"],  # GitHub client ID
                    "client_secret": cfg["github_client_secret"],  # GitHub client secret
                    "code": code,  # Authorization code from callback
                    "redirect_uri": cfg["redirect_uri"],  # Matching redirect URI
                },  # End of form data
                timeout=15.0,  # 15-second HTTP timeout
            )  # End of GitHub token POST
            token_resp.raise_for_status()  # Raise on non-2xx HTTP responses
            access_token = token_resp.json()["access_token"]  # Extract access token string
            headers = {  # Shared GitHub REST API request headers
                "Authorization": f"Bearer {access_token}",  # Attach bearer access token
                "Accept": "application/vnd.github+json",  # Request GitHub v3 JSON format
            }  # End of headers dict
            user_resp = httpx.get("https://api.github.com/user", headers=headers, timeout=15.0)  # Fetch GitHub user profile
            user_resp.raise_for_status()  # Raise on non-2xx HTTP responses
            profile = user_resp.json()  # Parse GitHub profile JSON
            email = profile.get("email")  # Read public email if exposed on profile
            if not email:  # Query private emails endpoint when public email is hidden
                emails_resp = httpx.get("https://api.github.com/user/emails", headers=headers, timeout=15.0)  # Fetch user's GitHub email list
                if emails_resp.status_code == 200:  # Only inspect response when request succeeded
                    for item in emails_resp.json():  # Search returned email entries
                        if item.get("primary") and item.get("verified"):  # Prefer primary verified email
                            email = item.get("email")  # Capture email address
                            break  # Stop after finding primary verified email
            if not email:  # Fall back to GitHub noreply address if no verified email available
                email = f"{profile.get('login', 'github_user')}@users.noreply.github.com"  # Construct noreply email fallback
            return {  # Return normalized GitHub user payload
                "ok": True,  # Exchange succeeded
                "provider": "github",  # Provider identifier
                "full_name": profile.get("name") or profile.get("login", "GitHub Intern"),  # Display name with login fallback
                "email": email,  # Resolved email address
            }  # End of GitHub profile return dict
    except Exception as exc:  # Catch HTTP, network, or JSON key errors
        return {"ok": False, "message": f"OAuth exchange failed for {provider}: {exc}"}  # Return structured failure message

    return {"ok": False, "message": f"Unsupported OAuth provider: {provider}"}  # Return error for unknown provider names
