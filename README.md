# FireSafe: Autonomous Early Fire Detection System
![views](https://komarev.com/ghpvc/?username=Azazokcreator&FireSafe&color=brightgreen)

FireSafe is an early fire detection prototype that combines computer vision (CNN) with environmental sensor data to evaluate fire risk in real time.  
The system is designed for edge deployment on Raspberry Pi and supports remote monitoring and short-term analytics.

## Key Features
- Real-time fire probability estimation from a camera stream (TensorFlow Lite)
- Risk-based evaluation using CNN output + temperature + humidity
- 3-level risk classification: **LOW / MEDIUM / HIGH**
- Instant alerts with processed frames and sensor values (Telegram interface)
- Short-term analytics and plots for **6 / 12 / 24 hours**

## Hardware
- Raspberry Pi 5 (4 GB)
- Raspberry Pi Camera Module 3
- DHT22 temperature & humidity sensor
- PCA9685 servo controller
- 2× SG90 servo motors (camera rotation)

## Software / Tech Stack
- Python
- OpenCV
- TensorFlow Lite (`tflite-runtime`)
- Telegram interface (remote monitoring and commands)
- Matplotlib (analytics plots)

## Repository Structure
- `src/fd7.py` — main application logic (detection pipeline, risk evaluation, alerts, analytics)
- `src/picam_stream.py` — camera streaming / frame acquisition
- `models/best_fire_mobilenet_model3_fp16.tflite` — trained TensorFlow Lite model used for inference
- `requirements.txt` — project dependencies

## Project Structure
The source code and model files are located in the `FireSafe/` directory.

## Installation
Clone the repository and navigate to the project folder:

```bash
git clone https://github.com/Azazokcreator/FireSafe.git
cd FireSafe

