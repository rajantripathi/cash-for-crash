"""
Authentication routes for the Ghost Network API.

Provides endpoints for user authentication, token management,
and user administration.
"""

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from backend.api.auth import (
    User,
    UserCreate,
    UserLogin,
    Token,
    TokenPayload,
    PasswordChange,
    user_store,
    create_access_token,
    create_refresh_token,
    decode_token,
    get_password_hash,
    UserRole,
    SECRET_KEY,
    ALGORITHM,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["authentication"])
security = HTTPBearer()


# Dependency to get current user from token
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User:
    """
    Get the current authenticated user from JWT token.

    Args:
        credentials: HTTP Bearer credentials

    Returns:
        Authenticated user

    Raises:
        HTTPException: If authentication fails
    """
    token = credentials.credentials

    # Decode token
    payload = decode_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Get user from store
    user = user_store.get_user_by_id(payload.sub)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    return user


# Optional authentication (returns None if not authenticated)
async def get_optional_user(
    credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False)),
) -> User | None:
    """Get current user if authenticated, None otherwise."""
    if credentials is None:
        return None

    token = credentials.credentials
    payload = decode_token(token)

    if not payload:
        return None

    return user_store.get_user_by_id(payload.sub)


@router.post("/register", response_model=User, status_code=status.HTTP_201_CREATED)
async def register(user_data: UserCreate):
    """
    Register a new user account.

    Args:
        user_data: User creation data

    Returns:
        Created user

    Raises:
        HTTPException: If username already exists
    """
    # Check if user exists
    existing = user_store.get_user(user_data.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists",
        )

    # Hash password
    password_hash = get_password_hash(user_data.password)

    # Public registrations cannot self-assign elevated roles
    sanitized_user = user_data.model_copy(update={"role": UserRole.VIEWER})

    # Create user
    user = user_store.create_user(sanitized_user, password_hash)

    logger.info(f"New user registered: {user.username}")
    return user


@router.post("/login", response_model=Token)
async def login(login_data: UserLogin):
    """
    Authenticate a user and return JWT tokens.

    Args:
        login_data: Login credentials

    Returns:
        Access and refresh tokens

    Raises:
        HTTPException: If authentication fails
    """
    # Authenticate
    user = user_store.authenticate(login_data.username, login_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Create tokens
    access_token = create_access_token(user.user_id, user.role)
    refresh_token = create_refresh_token(user.user_id)

    logger.info(f"User logged in: {user.username}")

    return Token(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=30 * 60,  # 30 minutes
    )


@router.post("/refresh", response_model=Token)
async def refresh_token(refresh_token: str):
    """
    Refresh an access token using a refresh token.

    Args:
        refresh_token: Refresh token

    Returns:
        New access and refresh tokens

    Raises:
        HTTPException: If refresh token is invalid
    """
    # Decode refresh token
    try:
        import jwt
        payload = jwt.decode(refresh_token, SECRET_KEY, algorithms=[ALGORITHM])

        if payload.get("type") != "refresh":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token",
            )

        # Get user
        user = user_store.get_user_by_id(payload["sub"])
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found or inactive",
            )

        # Create new tokens
        access_token = create_access_token(user.user_id, user.role)
        new_refresh_token = create_refresh_token(user.user_id)

        return Token(
            access_token=access_token,
            refresh_token=new_refresh_token,
            token_type="bearer",
            expires_in=30 * 60,
        )

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
        )


@router.get("/me", response_model=User)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """
    Get information about the currently authenticated user.

    Args:
        current_user: Authenticated user

    Returns:
        Current user information
    """
    return current_user


@router.post("/change-password")
async def change_password(
    password_data: PasswordChange,
    current_user: User = Depends(get_current_user),
):
    """
    Change the current user's password.

    Args:
        password_data: Old and new passwords
        current_user: Authenticated user

    Returns:
        Success message
    """
    success = user_store.update_password(
        current_user.user_id,
        password_data.old_password,
        password_data.new_password,
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect old password",
        )

    logger.info(f"Password changed for user: {current_user.username}")
    return {"message": "Password changed successfully"}


# Admin-only endpoints

@router.get("/users", response_model=List[User])
async def list_users(current_user: User = Depends(get_current_user)):
    """
    List all users (admin only).

    Args:
        current_user: Authenticated user

    Returns:
        List of all users

    Raises:
        HTTPException: If user is not an admin
    """
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    users = [User(**user_data) for user_data in user_store.users.values()]
    return users


@router.post("/users", response_model=User, status_code=status.HTTP_201_CREATED)
async def create_user(
    user_data: UserCreate,
    current_user: User = Depends(get_current_user),
):
    """
    Create a new user (admin only).

    Args:
        user_data: User creation data
        current_user: Authenticated user

    Returns:
        Created user

    Raises:
        HTTPException: If user is not an admin or username exists
    """
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    # Check if user exists
    existing = user_store.get_user(user_data.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists",
        )

    # Hash password
    password_hash = get_password_hash(user_data.password)

    # Public registrations cannot self-assign elevated roles
    sanitized_user = user_data.model_copy(update={"role": UserRole.VIEWER})

    # Create user
    user = user_store.create_user(sanitized_user, password_hash)
    logger.info(f"Admin {current_user.username} created user: {user.username}")

    return user


@router.delete("/users/{username}")
async def delete_user(
    username: str,
    current_user: User = Depends(get_current_user),
):
    """
    Delete a user (admin only).

    Args:
        username: Username to delete
        current_user: Authenticated user

    Returns:
        Success message

    Raises:
        HTTPException: If user is not an admin or trying to delete self
    """
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    if username == current_user.username:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own account",
        )

    if username not in user_store.users:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    del user_store.users[username]
    logger.info(f"Admin {current_user.username} deleted user: {username}")

    return {"message": f"User {username} deleted successfully"}


# Export get_current_user and get_optional_user for use in other routes
__all__ = [
    "get_current_user",
    "get_optional_user",
    "router",
]
