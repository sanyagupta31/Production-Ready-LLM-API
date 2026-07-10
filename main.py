from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from ml_engine import llm_engine
from schemas import GenerationRequest, GenerationResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting model engine...")
    llm_engine.load_model()
    yield
    print("shutting down model engine...")


app = FastAPI(title="TinyLlama API", lifespan=lifespan)


@app.get("/")
def read_root():
    return {"status": "online", "model": "TinyLlama-1.1B"}


@app.post("/generate", response_model=GenerationResponse)
def generate_text(request: GenerationRequest):
    try:
        result=llm_engine.generate(
            prompt=request.prompt,
            max_new_tokens=request.max_tokens
        )
        return GenerationResponse(result=result, token_usage=len(result.split()))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
