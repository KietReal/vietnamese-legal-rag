from fastapi import FastAPI
from contextlib import asynccontextmanager
from BigProject.FastAPI.model_db.db import create_db_and_tables
from BigProject.FastAPI.Router.UserRouter import router_user

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    yield

app = FastAPI(lifespan=lifespan)
app.include_router(router_user)