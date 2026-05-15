from fastapi import APIRouter, HTTPException, Depends
from BigProject.FastAPI.model_db.db import SessionDep
from BigProject.FastAPI.model_db.UserModel import UserPublic, User, UserCreate, UserUpdate
from sqlmodel import select
from pwdlib import PasswordHash
from fastapi.security import OAuth2PasswordRequestForm
from typing import Annotated
from BigProject.FastAPI.Authentication.Token import Token
from BigProject.FastAPI.Authentication.createAT import create_access_token, ACCESS_TOKEN_EXPIRE_MINUTES
from datetime import timedelta
from BigProject.LangGraph.Builder import builder
from BigProject.FastAPI.model_db.Request import Request
from BigProject.FastAPI.Authentication.createAT import get_current_user
from BigProject.LangGraph.State import InputState

hashpassword = PasswordHash.recommended()

router_user = APIRouter(tags=['USER'], prefix='/user')

""" Get User by name """
@router_user.get('/{user_name}', response_model= list[UserPublic])
async def getUser(user_name: str, session: SessionDep):
    results = session.exec(
        select(User).where(User.UserName.like(f'%{user_name}%')).order_by(User.id)
    ).all()

    if len(results) == 0:
        raise HTTPException(status_code=404, detail=f"Not Found user with name: {user_name}")

    return results

""" Register """
@router_user.post('/SignUp')
async def SignUp(user: UserCreate, session: SessionDep):
    check_name = session.exec(
        select(User).where(User.UserName==user.UserName)
    ).first()

    if check_name is not None:
        raise HTTPException(status_code=409,
                            detail="Username or password are already exists")


    user.password =  hashpassword.hash(user.password)
    new_user = User.model_validate(user)
    session.add(new_user)
    session.commit()
    session.refresh(new_user)

    return 'Register is complete'


""" Log in """
@router_user.post("/Login", response_model=Token)
async def LogIn(user: Annotated[OAuth2PasswordRequestForm, Depends()], session: SessionDep):
    potential_user = session.exec(
        select(User).where(user.username==User.UserName)
    ).first()

    if not potential_user:
        raise HTTPException(status_code=401,
                            detail="Incorrect username or password")

    check_password = hashpassword.verify(password= user.password, hash= potential_user.password)

    if not check_password:
        raise HTTPException(status_code=401,
                            detail="Incorrect username or password")

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return Token(access_token=access_token, token_type="bearer")


""" Request """
graph = builder.compile()

@router_user.get("/request")
async def Request(
    request_data: Request,
    current_user: Annotated[User, Depends(get_current_user)]
):
    langgraphInput = {
        "user_input": request_data.query,
        "WebMode": request_data.WebMode,
        "LLMMode": request_data.LLMMode
    }

    langgraphInput = InputState(**langgraphInput)

    result = await graph.ainvoke(langgraphInput)

    return result.user_output