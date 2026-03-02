# InstaCap

InstaCap is a real-time American Sign Language (ASL) alphabetical recognition system. It uses a camera to detect hand gestures and converts them into text in real-time.

## Project Structure

- `collect_data.py`: Script to collect hand landmark data for training.
- `train_model.py`: Script to train a neural network model using the collected data.
- `app.py`: Main application for real-time sign language recognition.
- `dataset/`: Directory where the training data is stored.
- `verify.py`: Automated script to check project files and dependencies.

## Setup Instructions

1. Ensure you have Python installed on your computer.
2. Open a terminal or command prompt.
3. Navigate to the project directory.
4. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
5. Activate the virtual environment:
   - On Windows: `.\venv\Scripts\activate`
   - On MacOS/Linux: `source venv/bin/activate`
6. Install the required packages:
   ```bash
   pip install numpy==1.26.4 opencv-python mediapipe==0.10.9 pandas scikit-learn==1.4.0 tensorflow==2.15.0
   ```

## Usage

### 1. Collect Data
Run the data collection script to record gestures for different letters:
```bash
python collect_data.py
```
Follow the on-screen prompts to save samples.

### 2. Train the Model
Once you have enough data, train the recognition model:
```bash
python train_model.py
```

### 3. Run the Application
Start the real-time recognition system:
```bash
python app.py
```

## Technical Details

The system uses MediaPipe for hand landmark extraction and a TensorFlow-based deep neural network for classification. It monitors for stable gestures before confirming a letter to ensure accuracy.
