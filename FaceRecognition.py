import cv2
from random import randrange

# Load the pre-trained Haar Cascade classifier for face detection
trained_face_data = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Capture video from the default webcam
webcam = cv2.VideoCapture(0)

# Loop through frames continuously
while True:
    # Read the current frame from the webcam
    successful_frame_read, frame = webcam.read()

    # Convert the frame to grayscale (improves face detection accuracy)
    grayscaled_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    face_coordinates = trained_face_data.detectMultiScale(grayscaled_img)

    # Draw rectangles around each detected face
    for (x, y, w, h) in face_coordinates:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (randrange(256), randrange(256), randrange(256))
        )

    # Display the video feed with detected faces
    cv2.imshow('Real-Time Face Detection', frame)

    # Wait 1 ms and exit if 'Q' or 'q' is pressed
    key = cv2.waitKey(1)
    if key == 81 or key == 113:
        break

# Release the webcam resource
webcam.release()
