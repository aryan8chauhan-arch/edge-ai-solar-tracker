import os
import time
import cv2
import board
import busio
import numpy as np
import RPi.GPIO as GPIO
from adafruit_ina219 import INA219
from ai_edge_litert.interpreter import Interpreter
from supabase import create_client, Client

# ==========================================
# 1. CLOUD & SYSTEM CONFIGURATION
# ==========================================
SUPABASE_URL = "https://msugwtzomcpskglsifhj.supabase.co"
SUPABASE_KEY = "sb_publishable_CQ0nX0fDdu3xU9KzZZlUyg_5N1ovYn0"
BUCKET_NAME = "shy_images"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Change model to your exported TFLite model
MODEL_PATH = "best_float32.tflite"  
IMAGE_DIR = "./test_images"  
TEMP_IMG_PATH = "./temp_annotated.jpg"

# Control Constants
DEADZONE = 15          # Pixel distance before motor reacts
Kp_PAN = 0.015         # Proportional control constant for Pan
Kp_TILT = 0.015        # Proportional control constant for Tilt (Virtual)
CENTER_PAN_DC = 7.5    # 90 degrees starting point
CENTER_TILT_DC = 7.5   # 90 degrees starting point
CONFIDENCE_THRESH = 0.60 # Minimum confidence to track the sun

# ==========================================
# 2. HARDWARE & INFERENCE SETUP
# ==========================================
# INA219 Setup
try:
    i2c = busio.I2C(board.SCL, board.SDA)
    ina = INA219(i2c)
    print("✓ INA219 Sensor Initialized")
except Exception as e:
    print(f"✗ Failed to find INA219: {e}")
    exit()

# Pan Servo Setup
SERVO_PAN_PIN = 12
GPIO.setmode(GPIO.BCM)
GPIO.setup(SERVO_PAN_PIN, GPIO.OUT)
pan_pwm = GPIO.PWM(SERVO_PAN_PIN, 50)
pan_pwm.start(0)

# Load LiteRT Model
print("Loading LiteRT (TFLite) Model...")
try:
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✓ LiteRT Engine Loaded Successfully")
except Exception as e:
    print(f"✗ Failed to load TFLite model: {e}")
    exit()
print("==========================================\n")

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def smooth_sweep(start_dc, end_dc, step=0.04, delay=0.03):
    """Moves the motor slowly and smoothly to prevent gear stripping."""
    # Clamp duty cycles to safe physical limits (0 to 180 deg)
    end_dc = max(2.5, min(12.5, end_dc))
    
    print(f"  [Motor] Sweeping Pan from {start_dc:.2f} to {end_dc:.2f}")
    direction = 1 if start_dc < end_dc else -1
    curr = start_dc
    
    # Smooth step loop
    while (direction == 1 and curr <= end_dc) or (direction == -1 and curr >= end_dc):
        pan_pwm.ChangeDutyCycle(curr)
        time.sleep(delay)
        curr += (step * direction)
        
    pan_pwm.ChangeDutyCycle(end_dc)
    time.sleep(0.5)
    pan_pwm.ChangeDutyCycle(0) # Relax motor
    return end_dc

def get_power_data():
    """Reads voltage, current, and power from INA219."""
    try:
        return ina.bus_voltage, ina.current, ina.power
    except Exception as e:
        print(f"  [Error] INA219 read failed: {e}")
        return 0.0, 0.0, 0.0

def process_and_upload(image_filename, current_pan, current_tilt):
    """Handles preprocessing, LiteRT inference, actuation, and cloud sync."""
    img_path = os.path.join(IMAGE_DIR, image_filename)
    original_img = cv2.imread(img_path)
    if original_img is None:
        print(f"✗ Could not read {image_filename}. Skipping.")
        return current_pan, current_tilt
        
    print(f"\n>>> Processing: {image_filename} <<<")
    
    # ---------------------------------------------------------
    # A. PREPROCESSING PIPELINE (512x512)
    # ---------------------------------------------------------
    # 1. Decimate resolution to exactly 512x512
    img_512 = cv2.resize(original_img, (512, 512))
    
    # 2. Convert BGR to RGB (OpenCV uses BGR, AI models expect RGB)
    img_rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)
    
    # 3. Normalize pixel values to Float32 array between 0.0 and 1.0
    input_data = np.array(img_rgb, dtype=np.float32) / 255.0
    
    # 4. Add Batch Dimension (Shape becomes [1, 512, 512, 3])
    input_data = np.expand_dims(input_data, axis=0)

    # ---------------------------------------------------------
    # B. LITERT INFERENCE EXECUTION
    # ---------------------------------------------------------
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0] 
    
    # YOLO TFLite output is usually shape (features, anchors) e.g., (5, 5376)
    # Transpose it to (anchors, features) so we can loop through the predictions
    predictions = np.transpose(output_data)
    
    # ---------------------------------------------------------
    # C. POST-PROCESSING & ERROR CALCULATION
    # ---------------------------------------------------------
    # Feature map: [x_center, y_center, width, height, confidence]
    # Find the single bounding box with the highest confidence score
    max_conf_idx = np.argmax(predictions[:, 4])
    best_detection = predictions[max_conf_idx]
    
    conf = best_detection[4]
    
    # The optical center is now fixed exactly at 256x256
    opt_center_x, opt_center_y = 256, 256 
    e_x, e_y = 0, 0
    new_pan, new_tilt = current_pan, current_tilt
    
    if conf > CONFIDENCE_THRESH:
        # Extract coordinates (these are directly scaled to our 512x512 image)
        sun_cx = int(best_detection[0])
        sun_cy = int(best_detection[1])
        w = int(best_detection[2])
        h = int(best_detection[3])
        
        # Calculate Bounding Box Corners
        x1 = int(sun_cx - (w / 2))
        y1 = int(sun_cy - (h / 2))
        x2 = int(sun_cx + (w / 2))
        y2 = int(sun_cy + (h / 2))
        
        # Calculate Error Vectors
        e_x = sun_cx - opt_center_x
        e_y = sun_cy - opt_center_y
        
        print(f"  [AI] Sun detected! Conf: {conf:.2f} | Error X: {e_x}, Error Y: {e_y}")
        
        # Draw Annotations on the 512x512 Image
        cv2.rectangle(img_512, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(img_512, (sun_cx, sun_cy), 5, (0, 0, 255), -1)  
        cv2.circle(img_512, (opt_center_x, opt_center_y), 5, (255, 0, 0), -1) 
        cv2.line(img_512, (opt_center_x, opt_center_y), (sun_cx, sun_cy), (0, 255, 255), 2)
        cv2.putText(img_512, f"Ex:{e_x} Ey:{e_y}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # ---------------------------------------------------------
        # D. HARDWARE ACTUATION
        # ---------------------------------------------------------
        if abs(e_x) > DEADZONE:
            target_pan = current_pan + (e_x * Kp_PAN)
            new_pan = smooth_sweep(current_pan, target_pan)
        else:
            print("  [Motor] Pan X within deadzone. No movement.")
            
        if abs(e_y) > DEADZONE:
            new_tilt = current_tilt + (e_y * Kp_TILT)
            new_tilt = max(2.5, min(12.5, new_tilt)) 
            print(f"  [Virtual Tilt] Calculated target: {new_tilt:.2f}")

    else:
        print(f"  [AI] No sun met confidence threshold. Max was {conf:.2f}")

    # Save the 512x512 annotated image locally
    cv2.imwrite(TEMP_IMG_PATH, img_512)
    
    # ---------------------------------------------------------
    # E. TELEMETRY & CLOUD UPLOAD
    # ---------------------------------------------------------
    volts, current_ma, power_mw = get_power_data()
    print(f"  [Telemetry] {volts:.2f}V | {current_ma:.2f}mA | {power_mw:.2f}mW")
    
    try:
        cloud_filename = f"{int(time.time())}_{image_filename}"
        with open(TEMP_IMG_PATH, 'rb') as f:
            supabase.storage.from_("solar_images").upload(cloud_filename, f)
        
        img_url = supabase.storage.from_("solar_images").get_public_url(cloud_filename)
        
        data = {
            "x_error": float(e_x),
            "y_error": float(e_y),
            "pan_pwm": float(round(new_pan, 2)),
            "tilt_pwm": float(round(new_tilt, 2)),
            "voltage_v": float(round(volts, 2)),
            "current_ma": float(round(current_ma, 2)),
            "power_mw": float(round(power_mw, 2)),
            "image_url": img_url
        }
        supabase.table("tracker_logs").insert(data).execute()
        print("  [Cloud] Telemetry and Image uploaded successfully.")
        
    except Exception as e:
        print(f"  [Cloud Error] Failed to upload: {e}")

    return new_pan, new_tilt

# ==========================================
# 4. BATCH EXECUTION LOOP
# ==========================================
try:
    current_pan_dc = CENTER_PAN_DC
    current_tilt_dc = CENTER_TILT_DC
    pan_pwm.ChangeDutyCycle(current_pan_dc)
    time.sleep(1)
    pan_pwm.ChangeDutyCycle(0)
    
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    print(f"Found {len(image_files)} images for testing.")
    
    for filename in image_files:
        current_pan_dc, current_tilt_dc = process_and_upload(filename, current_pan_dc, current_tilt_dc)
        
        print("--- Waiting 3 seconds for next image ---")
        time.sleep(3)
        
    print("\n✅ All test images processed successfully via LiteRT.")

except KeyboardInterrupt:
    print("\nProcess interrupted by user.")
finally:
    pan_pwm.stop()
    GPIO.cleanup()
    if os.path.exists(TEMP_IMG_PATH):
        os.remove(TEMP_IMG_PATH)
    print("GPIO Pins cleaned up. Exiting.")