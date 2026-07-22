print("A")

from fastapi import FastAPI
print("B")

from app.config import *
print("C")

from app.core import inference
print("D")

from app.core.database import close_connection, get_collection
print("E")

from app.routes import analytics, export, health, history, predict
print("F")

app = FastAPI()
print("G")