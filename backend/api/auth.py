"""
Authentication and Authorization Module

Provides JWT-based authentication and role-based access control.
"""

import logging
import os
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

import jwt
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field, validator

logger = logging.getLogger(__name__)


class UserRole(str, Enum):
    """User roles for RBAC."""
    ADMIN = "admin"
    INVESTIGATOR = "investigator"
    ADJUSTER = "adjuster"
    VIEWER = "viewer"


# JWT Configuration
SECRET_KEY = os.getenv("JWT_SECRET_KEY")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
REFRESH_TOKEN_EXPIRE_DAYS = 7


# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class User(BaseModel):
    """
    User model for authentication.

    Attributes:
        user_id: Unique user identifier
        email: User email address
        username: Username
        full_name: Full name
        role: User role
        is_active: Whether user is active
        created_at: Account creation timestamp
    """
    user_id: str
    email: EmailStr
    username: str
    full_name: str
    role: UserRole
    is_active: bool = True
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @validator('role', pre=True)
    def parse_role(cls, v):
        """Parse role from string if needed."""
        if isinstance(v, str):
            try:
                return UserRole(v)
            except ValueError:
                return UserRole.VIEWER
        return v


class UserCreate(BaseModel):
    """Schema for creating a new user."""
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    full_name: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=8)
    role: UserRole = UserRole.VIEWER


class UserLogin(BaseModel):
    """Schema for user login."""
    username: str
    password: str


class Token(BaseModel):
    """JWT token response."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class TokenPayload(BaseModel):
    """JWT token payload."""
    sub: str  # user_id
    exp: datetime
    role: UserRole
    permissions: List[str] = []


class PasswordChange(BaseModel):
    """Schema for password change."""
    old_password: str
    new_password: str = Field(..., min_length=8)


# Role permissions mapping
ROLE_PERMISSIONS: Dict[UserRole, List[str]] = {
    UserRole.ADMIN: [
        "create_user", "delete_user", "update_user",
        "view_all_claims", "create_claim", "update_claim", "delete_claim",
        "view_investigation_reports", "generate_reports",
        "manage_system", "view_analytics"
    ],
    UserRole.INVESTIGATOR: [
        "view_all_claims", "view_claim_details",
        "view_investigation_reports", "generate_reports",
        "update_claim_status"
    ],
    UserRole.ADJUSTER: [
        "view_assigned_claims", "view_claim_details",
        "create_claim", "update_claim",
        "view_investigation_reports"
    ],
    UserRole.VIEWER: [
        "view_assigned_claims", "view_claim_details"
    ],
}


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a password against its hash.

    Args:
        plain_password: Plain text password
        hashed_password: Hashed password

    Returns:
        True if password matches
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    Hash a password.

    Args:
        password: Plain text password

    Returns:
        Hashed password
    """
    return pwd_context.hash(password)


def create_access_token(
    user_id: str,
    role: UserRole,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """
    Create a JWT access token.

    Args:
        user_id: User identifier
        role: User role
        expires_delta: Optional custom expiration time

    Returns:
        Encoded JWT token
    """
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    payload = {
        "sub": user_id,
        "exp": expire,
        "role": role.value,
        "permissions": ROLE_PERMISSIONS.get(role, []),
    }

    encoded = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return encoded


def create_refresh_token(user_id: str) -> str:
    """
    Create a refresh token.

    Args:
        user_id: User identifier

    Returns:
        Encoded JWT refresh token
    """
    expire = datetime.utcnow() + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    payload = {
        "sub": user_id,
        "exp": expire,
        "type": "refresh",
    }

    encoded = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return encoded


def decode_token(token: str) -> Optional[TokenPayload]:
    """
    Decode and validate a JWT token.

    Args:
        token: JWT token string

    Returns:
        TokenPayload if valid, None otherwise
    """
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])

        # Check if refresh token
        if payload.get("type") == "refresh":
            return None

        return TokenPayload(
            sub=payload["sub"],
            exp=datetime.fromtimestamp(payload["exp"]),
            role=UserRole(payload["role"]),
            permissions=payload.get("permissions", []),
        )

    except jwt.ExpiredSignatureError:
        logger.warning("Token has expired")
        return None
    except jwt.InvalidTokenError as e:
        logger.warning(f"Invalid token: {e}")
        return None


def has_permission(user: User, permission: str) -> bool:
    """
    Check if a user has a specific permission.

    Args:
        user: User object
        permission: Permission string

    Returns:
        True if user has the permission
    """
    user_permissions = ROLE_PERMISSIONS.get(user.role, [])
    return permission in user_permissions


def require_role(*roles: UserRole):
    """
    Decorator factory to require specific roles.

    Args:
        *roles: Required roles (user must have at least one)

    Returns:
        Decorator function
    """
    def decorator(func):
        def wrapper(*args, current_user: User, **kwargs):
            if current_user.role not in roles:
                raise PermissionError(f"Insufficient permissions. Required roles: {[r.value for r in roles]}")
            return func(*args, current_user=current_user, **kwargs)
        return wrapper
    return decorator


def require_permission(permission: str):
    """
    Decorator factory to require a specific permission.

    Args:
        permission: Required permission

    Returns:
        Decorator function
    """
    def decorator(func):
        def wrapper(*args, current_user: User, **kwargs):
            if not has_permission(current_user, permission):
                raise PermissionError(f"Insufficient permissions. Required: {permission}")
            return func(*args, current_user=current_user, **kwargs)
        return wrapper
    return decorator


class InMemoryUserStore:
    """
    In-memory user store for demonstration.

    In production, this should be replaced with a database.
    """

    def __init__(self):
        self.users: Dict[str, Dict[str, Any]] = {}

        # Optional bootstrap admin account for local development
        bootstrap_admin_password = os.getenv("BOOTSTRAP_ADMIN_PASSWORD")
        if bootstrap_admin_password:
            admin_password_hash = get_password_hash(bootstrap_admin_password)
            self.users["admin"] = {
                "user_id": "admin",
                "email": os.getenv("BOOTSTRAP_ADMIN_EMAIL", "admin@example.com"),
                "username": "admin",
                "full_name": "System Administrator",
                "password_hash": admin_password_hash,
                "role": UserRole.ADMIN,
                "is_active": True,
                "created_at": datetime.utcnow(),
            }
            logger.warning("Bootstrapped admin account from environment variable")

    def get_user(self, username: str) -> Optional[User]:
        """Get a user by username."""
        user_data = self.users.get(username)
        if not user_data:
            return None

        return User(**user_data)

    def get_user_by_id(self, user_id: str) -> Optional[User]:
        """Get a user by ID."""
        for user_data in self.users.values():
            if user_data["user_id"] == user_id:
                return User(**user_data)
        return None

    def has_admin(self) -> bool:
        """Return whether the store contains an active administrator."""
        return any(
            user_data.get("role") == UserRole.ADMIN
            and user_data.get("is_active", True)
            for user_data in self.users.values()
        )

    def create_user(self, user_data: UserCreate, password_hash: str) -> User:
        """Create a new user."""
        user_id = f"user_{len(self.users) + 1}"

        new_user = User(
            user_id=user_id,
            email=user_data.email,
            username=user_data.username,
            full_name=user_data.full_name,
            role=user_data.role,
            is_active=True,
        )

        self.users[user_data.username] = {
            "user_id": new_user.user_id,
            "email": new_user.email,
            "username": new_user.username,
            "full_name": new_user.full_name,
            "password_hash": password_hash,
            "role": new_user.role,
            "is_active": new_user.is_active,
            "created_at": new_user.created_at,
        }

        logger.info(f"Created user: {user_data.username}")
        return new_user

    def authenticate(self, username: str, password: str) -> Optional[User]:
        """
        Authenticate a user with username and password.

        Args:
            username: Username
            password: Plain text password

        Returns:
            User object if authentication successful, None otherwise
        """
        user_data = self.users.get(username)
        if not user_data:
            return None

        if not verify_password(password, user_data["password_hash"]):
            return None

        if not user_data.get("is_active", True):
            return None

        return User(**user_data)

    def update_password(self, user_id: str, old_password: str, new_password: str) -> bool:
        """Update a user's password."""
        for user_data in self.users.values():
            if user_data["user_id"] == user_id:
                if not verify_password(old_password, user_data["password_hash"]):
                    return False

                user_data["password_hash"] = get_password_hash(new_password)
                logger.info(f"Password updated for user: {user_id}")
                return True

        return False


# Global user store instance
user_store = InMemoryUserStore()


def require_initial_admin(store: InMemoryUserStore = user_store) -> None:
    """Fail startup when the application has no recoverable admin account."""
    if not store.has_admin():
        raise RuntimeError(
            "No active admin account is configured. "
            "Set BOOTSTRAP_ADMIN_PASSWORD before starting the API."
        )

if not SECRET_KEY:
    SECRET_KEY = os.urandom(32).hex()
    logger.warning("JWT_SECRET_KEY not set. Using ephemeral key; tokens will reset on restart.")
