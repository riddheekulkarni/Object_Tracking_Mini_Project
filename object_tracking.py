import cv2
import numpy as np

# Open the input video
cap = cv2.VideoCapture("input_video.mp4")

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

# Read the first frame
ret, frame = cap.read()

if not ret:
    print("Error: Cannot read video.")
    cap.release()
    exit()

# Print original dimensions
print("Original width:", frame.shape[1])
print("Original height:", frame.shape[0])

# Resize the frame
frame = cv2.resize(frame, (450, 800))

# Select the car
bbox = cv2.selectROI("Select Car", frame, False)

if bbox[2] == 0 or bbox[3] == 0:
    print("No object selected.")
    cap.release()
    cv2.destroyAllWindows()
    exit()

# Get the initial car position
x, y, w, h = [int(v) for v in bbox]

# Create the CSRT tracker
tracker = cv2.TrackerCSRT_create()
tracker.init(frame, bbox)

# Create the Kalman Filter
kalman = cv2.KalmanFilter(4, 2)

# State: x position, y position, x velocity, y velocity
kalman.transitionMatrix = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=np.float32)

# Measurement: x position and y position
kalman.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], dtype=np.float32)

kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
kalman.errorCovPost = np.eye(4, dtype=np.float32)

# Initialize the position and velocity
kalman.statePost = np.array([
    [x + w / 2],
    [y + h / 2],
    [0],
    [0]
], dtype=np.float32)

cv2.destroyWindow("Select Car")

# Get video frame rate
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "tracked_output.mp4",
    fourcc,
    fps,
    (450, 800)
)

while True:
    ret, original_frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(original_frame, (450, 800))

    # Predict the next position using Kalman Filter
    prediction = kalman.predict()

    predicted_x = int(prediction[0, 0])
    predicted_y = int(prediction[1, 0])

    # Get visual tracking measurement
    success, bbox = tracker.update(frame)

    if success:
        x, y, w, h = [int(v) for v in bbox]

        # Measure the centre of the tracked car
        measured_x = x + w / 2
        measured_y = y + h / 2

        measurement = np.array([
            [measured_x],
            [measured_y]
        ], dtype=np.float32)

        # Correct the Kalman prediction
        estimate = kalman.correct(measurement)

        estimated_x = int(estimate[0, 0])
        estimated_y = int(estimate[1, 0])

        # Draw the visual tracking box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Draw the estimated centre
        cv2.circle(
            frame,
            (estimated_x, estimated_y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            "Tracking + Kalman Filter",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    else:
        # Show the predicted position if tracking fails
        cv2.circle(
            frame,
            (predicted_x, predicted_y),
            8,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            "Tracking Lost - Kalman Prediction",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2
        )

    # Save and display the frame
    out.write(frame)
    cv2.imshow("Kalman Object Tracking", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Tracking completed.")
print("Output saved as tracked_output.mp4")