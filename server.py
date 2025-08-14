import grpc
from concurrent import futures
import time
import model_service_pb2
import model_service_pb2_grpc

import tensorflow as tf
import numpy as np
from PIL import Image
import io

_ONE_DAY_IN_SECONDS = 60 * 60 * 24

# Load model labels
labels = ['BBL', 'KBANK', 'KTB', 'MAKEbyKBANK']

class ModelService(model_service_pb2_grpc.ModelServiceServicer):
    def __init__(self):
        self.model = tf.keras.models.load_model("saved_model")

    def Predict(self, request, context):
        # Convert bytes to image
        image = Image.open(io.BytesIO(request.image_data)).convert('RGB')
        
        # Resize image to match model input
        image = image.resize((224, 224))
        
        # Convert to numpy array and normalize
        input_arr = np.array(image) / 255.0
        
        # Add batch dimension
        input_arr = np.expand_dims(input_arr, axis=0).astype(np.float32)
        
        # Inference
        preds = self.model.predict(input_arr)
        
        # Get prediction
        probs = preds.flatten()
        max_idx = np.argmax(probs)
        label = labels[max_idx]
        confidence = float(probs[max_idx])
        
        return model_service_pb2.PredictResponse(label=label, confidence=confidence)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    model_service_pb2_grpc.add_ModelServiceServicer_to_server(ModelService(), server)
    server.add_insecure_port('[::]:50051')
    server.start()
    print("Server started at port 50051")
    try:
        while True:
            time.sleep(_ONE_DAY_IN_SECONDS)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == '__main__':
    serve()