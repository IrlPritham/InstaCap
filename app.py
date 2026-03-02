import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands_module
import mediapipe.python.solutions.drawing_utils as mp_drawing_module
import numpy as np
import pickle
import tensorflow as tf
import os
import sys

def load_resources():
    if not (os.path.exists("sign_model.h5") and os.path.exists("scaler.pkl") and os.path.exists("label_encoder.pkl")):
        print("Ensure model, scaler, and encoder exist. Run train_model.py first.")
        return None, None, None

    model = tf.keras.models.load_model("sign_model.h5")
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return model, scaler, encoder

def extract_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y])
    return landmarks

def main():
    model, scaler, encoder = load_resources()
    if model is None:
        sys.exit(1)

    mp_hands = mp_hands_module
    mp_drawing = mp_drawing_module
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Warning: Could not open camera. Exiting gracefully.")
        sys.exit(0)

    stability_counter = 0
    last_pred = None
    sentence = ""
    current_letter = ""

    print("Starting InstaCap Live Recognition. Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                landmarks = extract_landmarks(hand_landmarks)
                
                if len(landmarks) == 42:
                    input_data = np.array([landmarks])
                    scaled_data = scaler.transform(input_data)
                    preds = model.predict(scaled_data, verbose=0)
                    pred_idx = np.argmax(preds)
                    confidence = preds[0][pred_idx]
                    
                    if confidence >= 0.80:
                        pred_letter = encoder.inverse_transform([pred_idx])[0]
                        if pred_letter == last_pred:
                            stability_counter += 1
                        else:
                            stability_counter = 0
                            last_pred = pred_letter
                            
                        if stability_counter >= 15:
                            current_letter = pred_letter
                            if len(sentence) == 0 or sentence[-1] != current_letter:
                                sentence += current_letter
                            stability_counter = 0
                    else:
                        last_pred = None
                        stability_counter = 0
        else:
            last_pred = None
            stability_counter = 0

        cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Letter: {current_letter}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Sentence: {sentence}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, "ESC to exit", (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("InstaCap", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
