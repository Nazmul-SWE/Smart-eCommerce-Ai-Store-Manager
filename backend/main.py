"""Module C: the FastAPI service for search and the store assistant."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from chatbot import AssistantUnavailable, StoreAssistant
from recommender import NO_MATCH_MESSAGE, Recommender
from schemas import (ChatRequest, ChatResponse, HealthResponse, Product,
                     RecommendRequest, RecommendResponse)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the data and build the search index
    app.state.recommender = Recommender()
    app.state.assistant = StoreAssistant(app.state.recommender)
    yield


app = FastAPI(title="Smart eCommerce Store Manager", lifespan=lifespan)

# Only the dashboard's own address may call this API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    return {
        "status": "ok",
        "data_loaded": not request.app.state.recommender.products.empty,
        "llm_configured": request.app.state.assistant.client is not None,
    }


@app.get("/api/products", response_model=list[Product])
def list_products(request: Request, category: str | None = None, q: str | None = None):
    products = request.app.state.recommender.products

    if category:
        products = products[products["category"].str.lower() == category.lower()]
    if q:
        text = (products["name"] + " " + products["category"] + " "
                + products["color"] + " " + products["tags"])
        products = products[text.str.contains(q.strip(), case=False, regex=False)]

    return products.to_dict("records")


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest, request: Request):
    recommender = request.app.state.recommender
    filters = {"top_k": body.top_k, "max_price": body.max_price,
               "category": body.category}

    if body.query:
        results = recommender.search(body.query, **filters)
    else:
        try:
            results = recommender.similar(body.product_id.upper(), **filters)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown product_id.")

    return {"results": results, "message": None if results else NO_MATCH_MESSAGE}


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    history = [message.model_dump() for message in body.history]
    try:
        return request.app.state.assistant.ask(body.message, history)
    except AssistantUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error))