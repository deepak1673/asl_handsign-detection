from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model("Handsign_detection/lol.keras")
labels = ["A", "B", "C", "R", "4"]

class LandmarkData(BaseModel):
    landmarks: list[float]

@app.post("/predict")
async def predict(data: LandmarkData):
    landmarks = np.array(data.landmarks).reshape(1, -1)
    prediction = model.predict(landmarks)
    label_index = int(np.argmax(prediction))
    return {
        "prediction": labels[label_index],
        "confidences": prediction.tolist()[0]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
