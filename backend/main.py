import fitz
import pymupdf4llm
import uvicorn
from fastapi import FastAPI, status, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.requests import Request
import requests

app = FastAPI()


class Login(BaseModel):
    username: str
    password: str


users = [{"username": "admin", "password": "1234"}]


def get_authenticated_user(request: Request):
    username = request.cookies.get("username")
    if username and any(u["username"] == username for u in users):
        return username
    return None


@app.post("/login")
def login(user: Login):
    ok = any(u["username"] == user.username and u["password"] == user.password for u in users)
    if not ok:
        return JSONResponse(content={"detail": "Unauthorized"}, status_code=status.HTTP_401_UNAUTHORIZED)
    res = JSONResponse({"message": f"Welcome {user.username}"})
    res.set_cookie("username", user.username, httponly=True)
    return res


@app.post("/upload")
async def upload(request: Request, file: UploadFile = File(...), chunk_size : int = 1024):
    username = get_authenticated_user(request)
    if not username:
        raise HTTPException(status_code=401, detail="로그인이 필요합니다.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 가능합니다.")

    pdf_bytes = await file.read()

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        full_text = pymupdf4llm.to_markdown(doc)
        doc.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF 변환 실패: {e}")

    # RAG 서버로 데이터 전송
    rag_url = "http://rag_server:7777/upload"
    try:
        res = requests.post(rag_url, json={"full_text": full_text, "chunk_size": chunk_size}, timeout=60)
        return res.json()
    except Exception as e:
        return {"ok": True, "rag_error": str(e), "text_preview": full_text[:100]}


@app.post("/query")
def query(query: str):
    rag_url = "http://rag_server:7777/answer"
    try:
        response = requests.post(rag_url, params={"query": query, "results_num": 5}, timeout=60)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)