from sqlmodel import SQLModel, Field
from typing import Annotated, Optional

class BaseUser(SQLModel):
    UserName: str
    Age: Optional[int] = Field(default=None)

class User(BaseUser, table= True):
    password: str
    ID: int | None = Field(default=None, primary_key=True)

class UserCreate(BaseUser):
    password: str

class UserPublic(BaseUser):
    ID: int

class UserUpdate(UserCreate):
    UserName: Optional[str] = None
    password: Optional[str] = None
    Age: Optional[int] = None