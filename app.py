from fastapi import FastAPI, File, UploadFile, HTTPException
from pipeline import process_image

app = FastAPI(title="Invoice Processing API")


@app.get("/")
def home():
    return {"status": "running", "service": "Invoice OCR API"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):

    # Validate file type
    if not file.filename.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Only image files allowed")

    try:
        content = await file.read()

        if not content:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        result = process_image(content)

        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])

        return {
            "filename": file.filename,
            "result": result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))