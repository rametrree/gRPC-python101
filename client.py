import grpc
import model_service_pb2
import model_service_pb2_grpc
import sys

def run(image_path):
    with open(image_path, 'rb') as f:
        image_data = f.read()

    channel = grpc.insecure_channel('localhost:50051')
    stub = model_service_pb2_grpc.ModelServiceStub(channel)
    
    request = model_service_pb2.PredictRequest(image_data=image_data)
    
    response = stub.Predict(request)
    
    print(f"Prediction for {image_path}: Label: {response.label}, Confidence: {response.confidence:.2f}")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = 'test.jpeg'
        print(f"No image path provided. Using default image: {image_path}")
        
    run(image_path)
