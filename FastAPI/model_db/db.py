from sqlmodel import create_engine, Session, SQLModel
from typing import Annotated
from fastapi import Depends

DATABASE_URL = "sqlite:///./database.db"
engine = create_engine(url=DATABASE_URL,
                       connect_args={"check_same_thread": False})

def create_db_and_tables():
    from UserModel import User
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session

SessionDep = Annotated[Session, Depends(get_session)]