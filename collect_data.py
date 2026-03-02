import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands_module
import mediapipe.python.solutions.drawing_utils as mp_drawing_module
import csv
import os

mp_hands = mp_hands_module
mp_drawing = mp_drawing_module
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

dataset_dir = "dataset"
data_file = os.path.join(dataset_dir, "data.csv")
os.makedirs(dataset_dir, exist_ok=True)

if not os.path.exists(data_file):
    open(data_file, 'w').close()

def extract_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y])
    return landmarks

def main():
    print("Welcome to InstaCap Data Collector")
    label = input("Enter the letter (A-Z) to collect data for: ").strip().upper()
    if not label.isalpha() or len(label) != 1:
        print("Invalid label. Exiting.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print(f"Collecting data for '{label}'. Press 'S' to save sample, 'ESC' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        key = cv2.waitKey(1) & 0xFF
        saved = False

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                if key == ord('s') or key == ord('S'):
                    landmarks = extract_landmarks(hand_landmarks)
                    if len(landmarks) == 42:
                        with open(data_file, mode='a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow(landmarks + [label])
                        print(f"Sample saved for {label}")
                        saved = True

        display_text = f"Label: {label} | S: Save | ESC: Exit"
        if saved:
            display_text += " [SAVED]"

        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if saved else (255, 0, 0), 2)
        cv2.imshow("InstaCap - Data Collection", frame)

        if key == 27: # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
