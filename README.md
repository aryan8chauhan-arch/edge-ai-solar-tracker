# ☀️ Vision based Sun tracking solar panel using EdgeAI

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/Edge%20AI-LiteRT%20(TFLite)-orange)](https://www.tensorflow.org/lite)
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)](https://streamlit.io/)
[![Cloud](https://img.shields.io/badge/Database-Supabase-3ECF8E)](https://supabase.com/)

> **Research Paper:** The architecture and findings of this system have been compiled and submitted to **IEEE INDISCON 2026**.

An autonomous, hardware-in-the-loop solar tracking system designed to maximize energy production efficiency. This project modernizes traditional static solar panels and Light Dependent Resistor (LDR) trackers by utilizing an Edge AI computer vision pipeline to track the sun directly, coupled with a real-time IoT telemetry dashboard. 

## 🚀 Key Features

* **AI-Driven Vision Tracking:** Replaces analog light sensors with a Pi Camera and a custom-trained object detection model (`best_float32.tflite`) running via LiteRT to calculate the geometric center of the sun.
* **Custom-Fabricated Mechanics:** Utilizes hand-fabricated hardboard gears for the pan and tilt axes, demonstrating resourceful mechanical engineering and iterative physical prototyping.
* **IoT Telemetry:** Streams real-time power generation metrics, Pi system vitals, and live annotated AI vision feeds to a Supabase cloud backend.
* **Mission Control Dashboard:** A dark-mode Streamlit dashboard that visualizes tracking errors, power outputs, and hardware temperatures via interactive Plotly graphs.

## 🛠️ Hardware Bill of Materials
* **Compute:** Raspberry Pi (liteOSx64)
* **Vision:** Raspberry Pi Camera Module
* **Energy Yield:** 6W Solar Panel (<500g)
* **Actuation:** Metal gear servo motors
* **Power Supply:** 2x 3.7V Li-ion Batteries (total 8.4V)
* **Power Management:** TP5100 Charging Module & 24v to 5v Buck Converter
* **Power Monitoring:** INA219 I2C Current/Voltage Sensor
* **Mechanics:** Custom Hand-Fabricated Hardboard Gears

## 📂 Repository Structure

~~~text
Edge-AI-Solar-Tracker/
├── src/                    # Source code
│   ├── main_scripts/      # Pi-side camera, AI, and motor control scripts
│   └── dashboard/          # Streamlit UI scripts
├── models/                 # Pre-trained LiteRT (TFLite) models
├── data/                   # Datasets, evaluation, and deployment imagery
├── results/                # Classical CV and AI inference validation data
├── requirements.txt        # Python dependencies
└── README.md
~~~

## 💻 Installation & Setup

### 1. Clone the Repository
~~~bash
git clone https://github.com/YOUR_USERNAME/edge-ai-solar-tracker.git
cd edge-ai-solar-tracker
~~~

### 2. Environment Setup
Create and activate a virtual environment, then install the dependencies:

**On macOS and Linux:**
~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

**On Windows:**
~~~cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
~~~

### 3. Cloud Database Credentials
To run the telemetry pipeline, create a `.streamlit/secrets.toml` file in the root directory and add your Supabase credentials:
~~~toml
SUPABASE_URL = "your_supabase_url"
SUPABASE_KEY = "your_supabase_api_key"
~~~
*(Note: Ensure `.streamlit/secrets.toml` is in your `.gitignore` to protect your keys).*

### 4. Running the System

**On the Raspberry Pi (Hardware Loop):**
~~~bash
python src/hardware_loop/main.py
~~~

**On your local machine (Dashboard):**
~~~bash
streamlit run src/dashboard/dashboard.py
~~~

## 🚧 Future Work
- [x] Achieve closed-loop pan-axis tracking with live IoT telemetry.
- [ ] Complete manual fabrication of the hardboard tilt-axis mechanism.
- [ ] Full dual-axis outdoor deployment for empirical energy yield data collection.
- [ ] Comparative analysis against static panel generation.

## 🙏 Acknowledgments
This project is made possible by the continuous technical guidance and support of my guide, **Dr. Priyanka Mathur**, and my mentor, **Dr.Rohan Katti**. 

A special thank you to our HOD, **Dr.Muhammad Usman**, the entire **ECE Department at Bennett University**, and our dedicated lab staff for outfitting this project with the necessary hardware components to bring it from concept to reality.
