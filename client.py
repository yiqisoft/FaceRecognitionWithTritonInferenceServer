import argparse
import os
import sys

import cv2
import numpy as np
import tritonclient.grpc as grpcclient


def draw_results(image, boxes, landmarks, output_path="output_image.jpg"):
    """
    Draws bounding boxes and landmarks on the image and saves the result.
    """
    output_image = image.copy()
    for i in range(boxes.shape[0]):
        # Draw bounding box
        x1, y1, x2, y2 = boxes[i].astype(int)
        cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw 5 landmarks
        for j in range(5):
            x, y = landmarks[i, j].astype(int)
            cv2.circle(output_image, (x, y), 3, (0, 0, 255), -1)
            
        # Add index number
        cv2.putText(output_image, str(i+1), (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    cv2.imwrite(output_path, output_image)
    print(f"Result image saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Triton Face Recognition Client")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--url", default="192.168.200.122:30894", help="Triton server URL (e.g., host:port)")
    parser.add_argument("--model-name", default="face_recognition", help="Model name in Triton server")
    args = parser.parse_args()

    try:
        # Create client
        client = grpcclient.InferenceServerClient(url=args.url)
        
        # Read image
        image = cv2.imread(args.image)
        if image is None:
            raise ValueError(f"Could not load image: {args.image}")
            
        print(f"Input image dimensions: {image.shape}")

        # Prepare input
        inputs = []
        # The input name "INPUT_IMAGE", shape, and data type must match config.pbtxt
        inputs.append(grpcclient.InferInput("INPUT_IMAGE", image.shape, "UINT8"))
        inputs[0].set_data_from_numpy(image)

        # Prepare output requests
        outputs = []
        outputs.append(grpcclient.InferRequestedOutput("EMBEDDINGS"))
        outputs.append(grpcclient.InferRequestedOutput("BOXES"))
        outputs.append(grpcclient.InferRequestedOutput("LANDMARKS"))

        # Send request
        print(f"Sending inference request to model '{args.model_name}'...")
        results = client.infer(
            model_name=args.model_name,
            inputs=inputs,
            outputs=outputs
        )

        # Get results
        embeddings = results.as_numpy("EMBEDDINGS")
        boxes = results.as_numpy("BOXES")
        landmarks = results.as_numpy("LANDMARKS")

        print(f"Number of faces detected: {boxes.shape[0]}")
        
        for i in range(boxes.shape[0]):
            print(f"Face {i+1}:")
            print(f"  Bounding Box (x1, y1, x2, y2): {boxes[i]}")
            print(f"  Landmarks: {landmarks[i]}")
            print(f"  Embedding (first 5 dims): {embeddings[i][:5]}")
            print()

        # Draw results
        draw_results(image, boxes, landmarks)

    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
    
    