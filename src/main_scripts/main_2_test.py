import os
import time
import cv2
import board
import busio
import numpy as np
import psutil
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
TABLE_NAME = "solar_metrics"  # <-- Updated to your exact table name
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

MODEL_PATH = "/home/aryan/Solar_Tracking_System/models/best_float32.tflite"  
#IMAGE_DIR = os.path.abspath("/home/aryan/Solar_Tracking_System/HDP deployment images")
IMAGE_DIR = os.path.abspath("/home/aryan/Solar_Tracking_System/HDP deployment images")   
TEMP_IMG_PATH = os.path.abspath("./temp_annotated.jpg")

# Control Constants
DEADZONE = 15          
Kp_PAN = 0.015         
Kp_TILT = 0.015        
CENTER_PAN_DC = 7.5    
CENTER_TILT_DC = 7.5 
BACKLASH_DC = 2.5       # Represents your 45-degree mechanical gap
last_direction = 0      # 1 for Right, -1 for Left. Starts at 0. 

# ==========================================
# 2. HARDWARE & AI SETUP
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
print(f"Loading AI Model from: {MODEL_PATH}...")
try:
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✓ AI Engine Ready\n")
except Exception as e:
    print(f"✗ Failed to load TFLite model: {e}")
    exit()

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def smooth_sweep(start_dc, end_dc, step=0.04, delay=0.03):
    end_dc = max(2.5, min(12.5, end_dc))
    print(f"  [Motor] Sweeping Pan from {start_dc:.2f} to {end_dc:.2f}")
    direction = 1 if start_dc < end_dc else -1
    curr = start_dc
    while (direction == 1 and curr <= end_dc) or (direction == -1 and curr >= end_dc):
        pan_pwm.ChangeDutyCycle(curr)
        time.sleep(delay)
        curr += (step * direction)
    pan_pwm.ChangeDutyCycle(end_dc)
    time.sleep(0.5)
    pan_pwm.ChangeDutyCycle(0) 
    return end_dc

def get_power_data():
    try:
        return ina.bus_voltage, ina.current, ina.power
    except:
        return 0.0, 0.0, 0.0

def get_pi_vitals():
    try:
        cpu_usage = psutil.cpu_percent(interval=None)
        temps = psutil.sensors_temperatures()
        if 'cpu_thermal' in temps:
            cpu_temp = temps['cpu_thermal'][0].current
        else:
            cpu_temp = 0.0
        return round(cpu_temp, 1), round(cpu_usage, 1)
    except Exception as e:
        print(f"  [Error] Failed to read Pi vitals: {e}")
        return 0.0, 0.0

def process_and_upload(image_filename, current_pan, current_tilt, last_direction):
#def process_and_upload(image_filename, current_pan, current_tilt):
    img_path = os.path.join(IMAGE_DIR, image_filename)
    original_img = cv2.imread(img_path)
    if original_img is None:
        return current_pan, current_tilt
        
    print(f"\n>>> Processing Image: {image_filename} <<<")
    
    # --- A. PREPROCESSING ---
    h, w = original_img.shape[:2]
    min_dim = min(h, w)
    start_x = (w // 2) - (min_dim // 2)
    start_y = (h // 2) - (min_dim // 2)
    cropped_img = original_img[start_y:start_y+min_dim, start_x:start_x+min_dim]
    
    img_512 = cv2.resize(cropped_img, (512, 512))
    draw_img = img_512.copy() 
    
    img_rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)
    input_data = np.array(img_rgb, dtype=np.float32) / 255.0
    input_data = np.expand_dims(input_data, axis=0)

    # --- B. INFERENCE ---
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0] 
    predictions = np.transpose(output_data)

    # --- C. POST-PROCESSING ---
    max_conf_idx = np.argmax(predictions[:, 4])
    best_detection = predictions[max_conf_idx]
    
    conf = float(best_detection[4])
    sun_cx = float(best_detection[0])
    sun_cy = float(best_detection[1])
    w_box = float(best_detection[2])
    h_box = float(best_detection[3])
    
    if sun_cx <= 1.5 and sun_cy <= 1.5:
        sun_cx *= 512; sun_cy *= 512; w_box *= 512; h_box *= 512
    
    e_x = sun_cx - 256
    e_y = sun_cy - 256
    
    print(f"  [AI] Sun Conf: {conf*100:.1f}% | Error X: {e_x:.1f}, Error Y: {e_y:.1f}")
    
    x1, y1 = max(0, int(sun_cx - w_box/2)), max(0, int(sun_cy - h_box/2))
    x2, y2 = min(512, int(sun_cx + w_box/2)), min(512, int(sun_cy + h_box/2))
    
    cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.circle(draw_img, (int(sun_cx), int(sun_cy)), 6, (0, 0, 255), -1)
    cv2.putText(draw_img, f"Conf: {conf*100:.1f}% Ex:{e_x:.0f}", (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(TEMP_IMG_PATH, draw_img)
    
    # --- D. MOTOR ACTUATION (WITH 45° BACKLASH COMPENSATION) ---
    new_pan, new_tilt = current_pan, current_tilt
    new_direction = last_direction
    
    if abs(e_x) > DEADZONE:
        # 1. Figure out which way the AI wants to move (1 for Right, -1 for Left)
        intended_direction = 1 if e_x > 0 else -1
        
        # 2. Check if the gear needs to cross the 45-degree "Dead Air" gap
        if intended_direction != last_direction and last_direction != 0:
            print(f"  [Mechanics] Direction changed! Smoothly sweeping 45° to engage gear teeth...")
            
            # --- NEW CODE: Slow, smooth backlash sweep ---
            backlash_target = current_pan + (BACKLASH_DC * intended_direction)
            current_pan = smooth_sweep(current_pan, backlash_target)
        '''    
        # 2. Check if the gear needs to cross the 45-degree "Dead Air" gap
        if intended_direction != last_direction and last_direction != 0:
            print(f"  [Mechanics] Direction changed! Jumping 45° to engage gear teeth...")
            # Instantly jump the dead space so we don't waste time sweeping
            current_pan += (BACKLASH_DC * intended_direction)
            pan_pwm.ChangeDutyCycle(current_pan)
            time.sleep(0.2) # Give it a fraction of a second to physically hit the tooth
        '''    
        # 3. Now apply your normal, smooth proportional tracking
        target_pan = current_pan + (e_x * Kp_PAN)
        new_pan = smooth_sweep(current_pan, target_pan)
        
        # 4. Save this direction so the next image knows where the teeth are resting
        new_direction = intended_direction
        
    else:
        print("  [Motor] Pan within deadzone. No movement.")
        
    if abs(e_y) > DEADZONE:
        new_tilt = current_tilt + (e_y * Kp_TILT)
        new_tilt = max(2.5, min(12.5, new_tilt))
    '''
    # --- D. MOTOR ACTUATION ---
    new_pan, new_tilt = current_pan, current_tilt
    if abs(e_x) > DEADZONE:
        target_pan = current_pan + (e_x * Kp_PAN)
        new_pan = smooth_sweep(current_pan, target_pan)
    else:
        print("  [Motor] Pan within deadzone. No movement.")
        
    if abs(e_y) > DEADZONE:
        new_tilt = current_tilt + (e_y * Kp_TILT)
        new_tilt = max(2.5, min(12.5, new_tilt)) 
    '''
    # --- E. TELEMETRY & CLOUD UPLOAD ---
    volts, current_ma, power_mw = get_power_data()
    cpu_temp, cpu_usage = get_pi_vitals()
    
    print(f"  [Power] {volts:.2f}V | {current_ma:.2f}mA | {power_mw:.2f}mW")
    print(f"  [System] CPU Temp: {cpu_temp}°C | CPU Usage: {cpu_usage}%")
    
    try:
        cloud_filename = f"{int(time.time())}_{image_filename}"
        with open(TEMP_IMG_PATH, 'rb') as f:
            supabase.storage.from_(BUCKET_NAME).upload(cloud_filename, f)
        
        img_url = supabase.storage.from_(BUCKET_NAME).get_public_url(cloud_filename)
        
        # ---> UPDATED SCHEMA MAPPING <---
        data = {
            "x_error": float(e_x),
            "y_error": float(e_y),
            "pan_duty": float(round(new_pan, 2)),      # Matches "pan_duty"
            "tilt_duty": float(round(new_tilt, 2)),    # Matches "tilt_duty"
            "voltage": float(round(volts, 2)),         # Matches "voltage"
            "current": float(round(current_ma, 2)),    # Matches "current"
            "power": float(round(power_mw, 2)),        # Matches "power"
            "pi_temp": float(cpu_temp),                # Matches "pi_temp"
            "cpu_usage": float(cpu_usage),             # Matches "cpu_usage"
            "image_url": img_url                       # Matches "image_url"
        }
        
        supabase.table(TABLE_NAME).insert(data).execute()
        print("  [Cloud] Data & Image synced to Supabase.")
        
    except Exception as e:
        print(f"  [Cloud Error] Supabase sync failed: {e}")

    return new_pan, new_tilt, new_direction
    #return new_pan, new_tilt

# ==========================================
# 4. BATCH EXECUTION LOOP (FOLDER ITERATOR)
# ==========================================
try:
    current_pan_dc = CENTER_PAN_DC
    current_tilt_dc = CENTER_TILT_DC
    pan_pwm.ChangeDutyCycle(current_pan_dc)
    time.sleep(1)
    pan_pwm.ChangeDutyCycle(0)
    
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    print(f"Found {len(image_files)} test images in '{IMAGE_DIR}'.")
    
    # Inside Section 4:
    for filename in image_files:
        current_pan_dc, current_tilt_dc, last_direction = process_and_upload(
            filename, current_pan_dc, current_tilt_dc, last_direction
        )
        print("--- Testing next image ---")
        #time.sleep(3)
    '''   
    for filename in image_files:
        current_pan_dc, current_tilt_dc = process_and_upload(filename, current_pan_dc, current_tilt_dc)
        print("--- Waiting 3 seconds ---")
        time.sleep(3)
    '''   
    print("\n✅ All test images processed successfully.")

except KeyboardInterrupt:
    print("\nProcess interrupted by user.")
finally:
    pan_pwm.stop()
    GPIO.cleanup()
    if os.path.exists(TEMP_IMG_PATH):
        os.remove(TEMP_IMG_PATH)
    print("GPIO Pins cleaned up. Exiting.")