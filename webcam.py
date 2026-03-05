# import cv2
# import numpy as np
# from datetime import datetime
# import time
# import socket
# import pickle
# import struct
# import threading
# import requests
# from flask import Flask, Response, render_template_string
# import urllib.request
# import os
# from collections import deque

# class BodyMovementDetector:
#     def __init__(self):
#         # Initialize face and body cascades
#         self.face_cascade = cv2.CascadeClassifier(
#             cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
#         )
#         self.upper_body_cascade = cv2.CascadeClassifier(
#             cv2.data.haarcascades + 'haarcascade_upperbody.xml'
#         )
#         self.full_body_cascade = cv2.CascadeClassifier(
#             cv2.data.haarcascades + 'haarcascade_fullbody.xml'
#         )
        
#         # Check if cascades loaded properly
#         if self.face_cascade.empty() or self.upper_body_cascade.empty():
#             print("Error loading cascade files!")
#             exit()
        
#         # Movement detection variables
#         self.previous_gray = None
#         self.movement_threshold = 20000  # Reduced for better sensitivity
#         self.movement_history = []
#         self.max_history = 30
        
#         # Detection colors
#         self.colors = {
#             'face': (255, 0, 0),        # Blue
#             'upper_body': (0, 255, 0),   # Green
#             'full_body': (0, 255, 255),  # Yellow
#             'movement': (0, 0, 255)      # Red
#         }
        
#         # Indicator light states
#         self.indicators = {
#             'face_detected': False,
#             'body_detected': False,
#             'movement_detected': False,
#             'any_detection': False
#         }
        
#         # Detection history for smoothing (prevents flickering)
#         self.detection_history = {
#             'face': deque(maxlen=5),
#             'body': deque(maxlen=5),
#             'movement': deque(maxlen=5)
#         }
        
#         # FPS calculation
#         self.fps = 0
#         self.prev_time = time.time()
#         self.frame_count = 0
        
#         # Detection settings
#         self.detection_settings = {
#             'face': {'scale': 1.1, 'neighbors': 5, 'min_size': (30, 30)},
#             'upper_body': {'scale': 1.05, 'neighbors': 5, 'min_size': (60, 60)},
#             'full_body': {'scale': 1.05, 'neighbors': 5, 'min_size': (80, 160)}
#         }
        
#         # Statistics
#         self.stats = {
#             'total_frames': 0,
#             'faces_detected': 0,
#             'bodies_detected': 0,
#             'movement_events': 0
#         }
        
#         # For network streaming
#         self.current_frame = None
#         self.frame_lock = threading.Lock()
#         self.is_running = False
#         self.phone_connected = False
        
#         # Performance settings
#         self.frame_skip = 2  # Process every 2nd frame
#         self.current_frame_count = 0
#         self.resize_width = 480  # Resize for faster processing
        
#     def calculate_fps(self):
#         """Calculate and return current FPS"""
#         self.frame_count += 1
#         if self.frame_count >= 30:
#             current_time = time.time()
#             self.fps = self.frame_count / (current_time - self.prev_time)
#             self.frame_count = 0
#             self.prev_time = current_time
#         return self.fps
    
#     def detect_movement(self, gray):
#         """Detect movement in frame"""
#         movement_info = {
#             'detected': False,
#             'amount': 0,
#             'contours': []
#         }
        
#         if self.previous_gray is not None:
#             # Resize for faster processing
#             if gray.shape[1] > self.resize_width:
#                 scale = self.resize_width / gray.shape[1]
#                 new_width = self.resize_width
#                 new_height = int(gray.shape[0] * scale)
#                 gray_small = cv2.resize(gray, (new_width, new_height))
#                 prev_gray_small = cv2.resize(self.previous_gray, (new_width, new_height))
                
#                 diff = cv2.absdiff(prev_gray_small, gray_small)
#             else:
#                 diff = cv2.absdiff(self.previous_gray, gray)
            
#             diff = cv2.GaussianBlur(diff, (3, 3), 0)  # Smaller kernel for speed
#             _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
#             thresh = cv2.dilate(thresh, None, iterations=1)  # Fewer iterations
            
#             movement_amount = cv2.countNonZero(thresh)
#             movement_info['amount'] = movement_amount
            
#             # Scale movement amount for display
#             if gray.shape[1] > self.resize_width:
#                 movement_amount = int(movement_amount * (gray.shape[1] / self.resize_width) ** 2)
            
#             self.movement_history.append(movement_amount)
#             if len(self.movement_history) > self.max_history:
#                 self.movement_history.pop(0)
            
#             if movement_amount > self.movement_threshold:
#                 movement_info['detected'] = True
#                 self.stats['movement_events'] += 1
            
#             # Update movement indicator with smoothing
#             self.detection_history['movement'].append(movement_info['detected'])
#             self.indicators['movement_detected'] = sum(self.detection_history['movement']) > len(self.detection_history['movement']) // 2
        
#         self.previous_gray = gray.copy()
#         return movement_info
    
#     def detect_bodies(self, gray, frame):
#         """Detect faces and bodies in frame"""
#         detections = {
#             'faces': [],
#             'upper_bodies': [],
#             'full_bodies': []
#         }
        
#         # Resize for faster detection
#         if gray.shape[1] > self.resize_width:
#             scale = self.resize_width / gray.shape[1]
#             new_width = self.resize_width
#             new_height = int(gray.shape[0] * scale)
#             gray_small = cv2.resize(gray, (new_width, new_height))
#         else:
#             gray_small = gray
#             scale = 1.0
        
#         # Detect faces (using smaller image)
#         faces = self.face_cascade.detectMultiScale(
#             gray_small,
#             scaleFactor=1.2,  # Larger scale factor for speed
#             minNeighbors=4,    # Fewer neighbors for speed
#             minSize=(20, 20)   # Smaller min size
#         )
        
#         # Scale back coordinates
#         if scale != 1.0:
#             faces = [(int(x/scale), int(y/scale), int(w/scale), int(h/scale)) for (x, y, w, h) in faces]
        
#         detections['faces'] = faces
#         self.stats['faces_detected'] += len(faces)
        
#         # Update face indicator
#         self.detection_history['face'].append(len(faces) > 0)
#         self.indicators['face_detected'] = sum(self.detection_history['face']) > len(self.detection_history['face']) // 2
        
#         # Detect upper bodies (less frequent - every 3rd frame)
#         if self.current_frame_count % 3 == 0:
#             upper_bodies = self.upper_body_cascade.detectMultiScale(
#                 gray_small,
#                 scaleFactor=1.1,
#                 minNeighbors=3,
#                 minSize=(40, 40)
#             )
            
#             if scale != 1.0:
#                 upper_bodies = [(int(x/scale), int(y/scale), int(w/scale), int(h/scale)) for (x, y, w, h) in upper_bodies]
            
#             detections['upper_bodies'] = upper_bodies
#             self.stats['bodies_detected'] += len(upper_bodies)
            
#             # Update body indicator
#             has_body = len(upper_bodies) > 0
#         else:
#             has_body = self.indicators['body_detected']  # Keep previous value
        
#         self.detection_history['body'].append(has_body)
#         self.indicators['body_detected'] = sum(self.detection_history['body']) > len(self.detection_history['body']) // 2
        
#         # Any detection indicator
#         self.indicators['any_detection'] = (self.indicators['face_detected'] or 
#                                            self.indicators['body_detected'] or 
#                                            self.indicators['movement_detected'])
        
#         return detections
    
#     def draw_indicator_lights(self, frame):
#         """Draw indicator lights on frame"""
#         # Create indicator panel
#         panel_x = frame.shape[1] - 180
#         panel_y = 10
#         light_size = 20
#         spacing = 30
        
#         # Draw panel background
#         cv2.rectangle(frame, (panel_x - 5, panel_y - 5), 
#                      (panel_x + 170, panel_y + 120), (30, 30, 30), -1)
        
#         # Face indicator
#         color = (0, 255, 0) if self.indicators['face_detected'] else (0, 0, 255)
#         cv2.circle(frame, (panel_x, panel_y + 10), light_size//2, color, -1)
#         cv2.putText(frame, "Face", (panel_x + 30, panel_y + 15), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
#         # Body indicator
#         color = (0, 255, 0) if self.indicators['body_detected'] else (0, 0, 255)
#         cv2.circle(frame, (panel_x, panel_y + 10 + spacing), light_size//2, color, -1)
#         cv2.putText(frame, "Body", (panel_x + 30, panel_y + 15 + spacing), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
#         # Movement indicator
#         color = (0, 255, 0) if self.indicators['movement_detected'] else (0, 0, 255)
#         cv2.circle(frame, (panel_x, panel_y + 10 + spacing*2), light_size//2, color, -1)
#         cv2.putText(frame, "Movement", (panel_x + 30, panel_y + 15 + spacing*2), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
#         # Any detection (big indicator)
#         color = (0, 255, 0) if self.indicators['any_detection'] else (0, 0, 255)
#         cv2.rectangle(frame, (panel_x - 5, panel_y + 90), 
#                      (panel_x + 165, panel_y + 115), color, -1)
#         cv2.putText(frame, "ACTIVE" if self.indicators['any_detection'] else "INACTIVE", 
#                    (panel_x + 20, panel_y + 110), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
#     def draw_detections(self, frame, detections, movement_info):
#         """Draw all detections on frame"""
#         # Draw faces
#         for (x, y, w, h) in detections['faces']:
#             cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['face'], 3)
#             cv2.putText(frame, "Face", (x, y-10), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['face'], 2)
        
#         # Draw upper bodies
#         for (x, y, w, h) in detections['upper_bodies']:
#             cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['upper_body'], 2)
#             cv2.putText(frame, "Upper Body", (x, y-10), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['upper_body'], 2)
        
#         # Draw movement contours
#         if movement_info['detected']:
#             # Draw a pulsing red border effect
#             pulse = int((np.sin(time.time() * 5) + 1) * 3) + 2
#             cv2.rectangle(frame, (5, 5), (frame.shape[1]-5, frame.shape[0]-5), 
#                          self.colors['movement'], pulse)
    
#     def draw_info_panel(self, frame, detections, movement_info):
#         """Draw information panel with statistics"""
#         overlay = frame.copy()
#         cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
#         cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
#         y_offset = 40
#         info_lines = [
#             f"FPS: {int(self.fps)}",
#             f"Faces: {len(detections['faces'])}",
#             f"Bodies: {len(detections['upper_bodies'])}",
#             f"Movement: {movement_info['amount']}",
#             f"Skip: {self.frame_skip} frame(s)",
#             f"Events: {self.stats['movement_events']}"
#         ]
        
#         for line in info_lines:
#             cv2.putText(frame, line, (20, y_offset), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
#             y_offset += 25
        
#         # Draw indicator lights
#         self.draw_indicator_lights(frame)
        
#         # Draw movement graph
#         if len(self.movement_history) > 1:
#             graph_x = 20
#             graph_y = 180
#             graph_width = 260
#             graph_height = 50
            
#             cv2.rectangle(frame, (graph_x, graph_y), 
#                          (graph_x + graph_width, graph_y + graph_height), 
#                          (50, 50, 50), -1)
            
#             points = []
#             max_movement = max(self.movement_history) if max(self.movement_history) > 0 else 1
            
#             for i, value in enumerate(self.movement_history):
#                 x = graph_x + int((i / len(self.movement_history)) * graph_width)
#                 y = graph_y + graph_height - int((value / max_movement) * graph_height)
#                 points.append((x, y))
            
#             for i in range(1, len(points)):
#                 cv2.line(frame, points[i-1], points[i], self.colors['movement'], 2)
    
#     def process_frame(self, frame):
#         """Process a single frame and return annotated frame"""
#         # Skip frames for speed
#         self.current_frame_count += 1
#         if self.current_frame_count % self.frame_skip != 0:
#             return frame
        
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
#         # Calculate FPS
#         self.calculate_fps()
        
#         # Detect movement
#         movement_info = self.detect_movement(gray)
        
#         # Detect bodies
#         detections = self.detect_bodies(gray, frame)
        
#         # Draw all detections
#         self.draw_detections(frame, detections, movement_info)
        
#         # Draw information panel
#         self.draw_info_panel(frame, detections, movement_info)
        
#         # Add timestamp
#         timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#         cv2.putText(frame, timestamp, (frame.shape[1] - 250, 30),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
#         return frame

#     # ==================== OPTIMIZED PHONE CAMERA ====================

#     def connect_phone_ip_webcam_optimized(self, ip_address, port=8080):
#         """Connect to phone using IP Webcam app with optimized settings"""
        
#         # Try different stream URLs
#         urls = [
#             f"http://{ip_address}:{port}/video",
#             f"http://{ip_address}:{port}/videofeed",
#             f"http://{ip_address}:{port}/video?dummy=param.mjpg",
#         ]
        
#         for url in urls:
#             print(f"Trying: {url}")
#             cap = cv2.VideoCapture(url)
#             if cap.isOpened():
#                 # Reduce buffer size to minimize lag
#                 cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
#                 print(f"✅ Connected using: {url}")
#                 return cap
        
#         return None

#     def run_phone_as_camera_laptop_preview(self):
#         """USE PHONE AS CAMERA - LAPTOP AS PREVIEW (OPTIMIZED)"""
#         print("\n" + "="*60)
#         print("   📱 PHONE AS CAMERA - LAPTOP AS PREVIEW")
#         print("   WITH INDICATOR LIGHTS & SPEED OPTIMIZATIONS")
#         print("="*60)
#         print("\n📱 Your phone will be the camera")
#         print("💻 Your laptop will show the preview with detection")
#         print("\n📋 Steps:")
#         print("1. Install IP Webcam app on your phone")
#         print("2. Open app and tap 'Start Server'")
#         print("3. Enter your phone's IP address below")
#         print("\n⚡ Speed Tips:")
#         print("   - In IP Webcam app, set resolution to 320x240")
#         print("   - Set FPS to 15, Quality to 50%")
#         print("-"*50)
        
#         ip_address = input("📱 Enter phone IP address: ").strip()
#         port = input("📡 Enter port (default 8080): ").strip() or "8080"
        
#         print(f"\n🔌 Connecting to phone at {ip_address}:{port}...")
        
#         # Connect with optimized settings
#         cap = self.connect_phone_ip_webcam_optimized(ip_address, int(port))
        
#         if cap is None or not cap.isOpened():
#             print("\n❌ Failed to connect to phone camera!")
#             print("\n🔧 Troubleshooting tips:")
#             print("1. Make sure IP Webcam app is running on phone")
#             print("2. Check if phone and laptop are on SAME WiFi")
#             print("3. Verify IP address is correct")
#             print("4. Try changing port in IP Webcam settings")
#             return
        
#         print("\n✅ Connected successfully!")
#         print("📱 Phone is now your camera")
#         print("💻 Laptop showing preview with body detection")
#         print("\n🎮 Controls:")
#         print("   'q' - Quit")
#         print("   's' - Save screenshot")
#         print("   '+/-' - Adjust frame skip (speed/accuracy)")
#         print("   'r' - Reset statistics")
#         print("-"*50)
        
#         screenshot_counter = 0
#         frame_count = 0
#         fps_display = 0
#         fps_timer = time.time()
        
#         # Performance monitoring
#         process_times = deque(maxlen=30)
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 print("❌ Lost connection to phone camera")
#                 break
            
#             # Calculate FPS
#             frame_count += 1
#             if time.time() - fps_timer >= 1.0:
#                 fps_display = frame_count
#                 frame_count = 0
#                 fps_timer = time.time()
            
#             # Process frame with timing
#             start_time = time.time()
#             processed_frame = self.process_frame(frame)
#             process_time = (time.time() - start_time) * 1000  # ms
#             process_times.append(process_time)
#             avg_process_time = sum(process_times) / len(process_times)
            
#             # Add connection info and performance metrics
#             cv2.putText(processed_frame, f"📱 Phone Camera: {ip_address}", 
#                        (10, processed_frame.shape[0] - 60),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
#             cv2.putText(processed_frame, f"FPS: {fps_display} | Process: {avg_process_time:.1f}ms", 
#                        (10, processed_frame.shape[0] - 40),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
#             cv2.putText(processed_frame, "Press 'q' to quit, 's' screenshot, '+/-' speed", 
#                        (10, processed_frame.shape[0] - 20),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
#             # Show preview
#             cv2.imshow("📱 PHONE CAMERA - LAPTOP PREVIEW (Body Movement Detection)", processed_frame)
            
#             key = cv2.waitKey(1) & 0xFF
#             if key == ord('q'):
#                 print("\n👋 Quitting...")
#                 break
#             elif key == ord('s'):
#                 filename = f"phone_camera_screenshot_{screenshot_counter}.png"
#                 cv2.imwrite(filename, processed_frame)
#                 print(f"📸 Screenshot saved as {filename}")
#                 screenshot_counter += 1
#             elif key == ord('+') or key == ord('='):
#                 self.frame_skip = min(5, self.frame_skip + 1)
#                 print(f"⚡ Frame skip increased to {self.frame_skip} (faster)")
#             elif key == ord('-'):
#                 self.frame_skip = max(1, self.frame_skip - 1)
#                 print(f"⚡ Frame skip decreased to {self.frame_skip} (smoother)")
#             elif key == ord('r'):
#                 self.stats = {k: 0 for k in self.stats}
#                 print("📊 Statistics reset")
        
#         cap.release()
#         cv2.destroyAllWindows()
#         print("\n✅ Disconnected from phone camera")

#     # ==================== OTHER METHODS (unchanged) ====================

#     def get_local_ip(self):
#         """Get local IP address"""
#         try:
#             s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#             s.connect(("8.8.8.8", 80))
#             ip = s.getsockname()[0]
#             s.close()
#             return ip
#         except:
#             return "192.168.0.103"

#     def test_phone_connection(self):
#         """Test connection to phone"""
#         ip_address = input("Enter phone IP address to test: ").strip()
        
#         ports = [8080, 4747, 5000, 8081]
        
#         print(f"\nTesting connection to {ip_address}...")
        
#         for port in ports:
#             try:
#                 test_url = f"http://{ip_address}:{port}"
#                 response = requests.get(test_url, timeout=2)
#                 print(f"✅ Port {port}: Connected")
#             except:
#                 print(f"❌ Port {port}: No response")
        
#         print("\nIf IP Webcam is running, try: http://{}:8080/video".format(ip_address))

#     def run_local_webcam(self):
#         """Run with computer's webcam (local only)"""
#         print("\nStarting with computer webcam...")
#         cap = cv2.VideoCapture(0)
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
#         if not cap.isOpened():
#             print("Error: Could not open camera")
#             return
        
#         print("Press 'q' to quit, 's' to save screenshot")
#         screenshot_counter = 0
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
            
#             frame = cv2.flip(frame, 1)
#             processed_frame = self.process_frame(frame)
            
#             cv2.putText(processed_frame, "Local Webcam - Press 'q' to quit", 
#                        (10, processed_frame.shape[0] - 20),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
#             cv2.imshow("Local Webcam - Body Movement Detection", processed_frame)
            
#             key = cv2.waitKey(1) & 0xFF
#             if key == ord('q'):
#                 break
#             elif key == ord('s'):
#                 filename = f"screenshot_{screenshot_counter}.png"
#                 cv2.imwrite(filename, processed_frame)
#                 print(f"Screenshot saved as {filename}")
#                 screenshot_counter += 1
        
#         cap.release()
#         cv2.destroyAllWindows()

#     # ==================== MAIN MENU ====================

#     def show_menu(self):
#         """Show connection options menu"""
#         print("\n" + "="*60)
#         print("   BODY MOVEMENT DETECTOR - PHONE CONNECTION")
#         print("="*60)
#         print("\n📱 Choose connection method:")
#         print("1️⃣  Computer webcam (local only)")
#         print("2️⃣  Phone as camera - Laptop preview (with lights & speed) 👈")
#         print("3️⃣  Test connection to phone")
#         print("0️⃣  Exit")
#         print("-"*60)
        
#         choice = input("\nEnter your choice (0-3): ").strip()
#         return choice

# def main():
#     """Main function to run the detector"""
#     detector = BodyMovementDetector()
    
#     while True:
#         choice = detector.show_menu()
        
#         if choice == '1':
#             detector.run_local_webcam()
        
#         elif choice == '2':
#             detector.run_phone_as_camera_laptop_preview()
        
#         elif choice == '3':
#             detector.test_phone_connection()
        
#         elif choice == '0':
#             print("\nGoodbye! 👋")
#             break
        
#         else:
#             print("Invalid choice. Please try again.")
        
#         if choice != '0':
#             input("\nPress Enter to return to menu...")

# if __name__ == "__main__":
#     try:
#         # Install required packages if not present
#         required_packages = ['flask', 'requests']
#         for package in required_packages:
#             try:
#                 __import__(package)
#             except ImportError:
#                 print(f"Installing {package}...")
#                 os.system(f"pip install {package}")
        
#         main()
        
#     except KeyboardInterrupt:
#         print("\n\nProgram stopped by user")
#     except Exception as e:
#         print(f"\nError: {e}")
#         import traceback
#         traceback.print_exc()

import cv2
import numpy as np
from datetime import datetime
import time
import socket
import pickle
import struct
import threading
import requests
from flask import Flask, Response, render_template_string
import urllib.request
import os
from collections import deque

class BodyMovementDetector:
    def __init__(self):
        # Initialize face and body cascades
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.upper_body_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_upperbody.xml'
        )
        self.full_body_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_fullbody.xml'
        )
        
        # Check if cascades loaded properly
        if self.face_cascade.empty() or self.upper_body_cascade.empty():
            print("Error loading cascade files!")
            exit()
        
        # Movement detection variables
        self.previous_gray = None
        self.movement_threshold = 20000  # Reduced for better sensitivity
        self.movement_history = []
        self.max_history = 30
        
        # Detection colors
        self.colors = {
            'face': (255, 0, 0),        # Blue
            'upper_body': (0, 255, 0),   # Green
            'full_body': (0, 255, 255),  # Yellow
            'movement': (0, 0, 255)      # Red
        }
        
        # Indicator light states
        self.indicators = {
            'face_detected': False,
            'body_detected': False,
            'movement_detected': False,
            'any_detection': False
        }
        
        # Detection history for smoothing (prevents flickering)
        self.detection_history = {
            'face': deque(maxlen=5),
            'body': deque(maxlen=5),
            'movement': deque(maxlen=5)
        }
        
        # FPS calculation
        self.fps = 0
        self.prev_time = time.time()
        self.frame_count = 0
        
        # Detection settings
        self.detection_settings = {
            'face': {'scale': 1.1, 'neighbors': 5, 'min_size': (30, 30)},
            'upper_body': {'scale': 1.05, 'neighbors': 5, 'min_size': (60, 60)},
            'full_body': {'scale': 1.05, 'neighbors': 5, 'min_size': (80, 160)}
        }
        
        # Statistics
        self.stats = {
            'total_frames': 0,
            'faces_detected': 0,
            'bodies_detected': 0,
            'movement_events': 0
        }
        
        # For network streaming
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.is_running = False
        self.phone_connected = False
        
        # Performance settings
        self.frame_skip = 2  # Process every 2nd frame
        self.current_frame_count = 0
        self.resize_width = 480  # Resize for faster processing
        
        # Store last processed info for display on skipped frames
        self.last_detections = {
            'faces': [],
            'upper_bodies': [],
            'full_bodies': []
        }
        self.last_movement_info = {
            'detected': False,
            'amount': 0,
            'contours': []
        }
        
    def calculate_fps(self):
        """Calculate and return current FPS"""
        self.frame_count += 1
        if self.frame_count >= 30:
            current_time = time.time()
            self.fps = self.frame_count / (current_time - self.prev_time)
            self.frame_count = 0
            self.prev_time = current_time
        return self.fps
    
    def detect_movement(self, gray):
        """Detect movement in frame"""
        movement_info = {
            'detected': False,
            'amount': 0,
            'contours': []
        }
        
        if self.previous_gray is not None:
            # Resize for faster processing
            if gray.shape[1] > self.resize_width:
                scale = self.resize_width / gray.shape[1]
                new_width = self.resize_width
                new_height = int(gray.shape[0] * scale)
                gray_small = cv2.resize(gray, (new_width, new_height))
                prev_gray_small = cv2.resize(self.previous_gray, (new_width, new_height))
                
                diff = cv2.absdiff(prev_gray_small, gray_small)
            else:
                diff = cv2.absdiff(self.previous_gray, gray)
            
            diff = cv2.GaussianBlur(diff, (3, 3), 0)  # Smaller kernel for speed
            _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=1)  # Fewer iterations
            
            movement_amount = cv2.countNonZero(thresh)
            movement_info['amount'] = movement_amount
            
            # Scale movement amount for display
            if gray.shape[1] > self.resize_width:
                movement_amount = int(movement_amount * (gray.shape[1] / self.resize_width) ** 2)
            
            self.movement_history.append(movement_amount)
            if len(self.movement_history) > self.max_history:
                self.movement_history.pop(0)
            
            if movement_amount > self.movement_threshold:
                movement_info['detected'] = True
                self.stats['movement_events'] += 1
            
            # Update movement indicator with smoothing
            self.detection_history['movement'].append(movement_info['detected'])
            self.indicators['movement_detected'] = sum(self.detection_history['movement']) > len(self.detection_history['movement']) // 2
        
        self.previous_gray = gray.copy()
        return movement_info
    
    def detect_bodies(self, gray, frame):
        """Detect faces and bodies in frame"""
        detections = {
            'faces': [],
            'upper_bodies': [],
            'full_bodies': []
        }
        
        # Resize for faster detection
        if gray.shape[1] > self.resize_width:
            scale = self.resize_width / gray.shape[1]
            new_width = self.resize_width
            new_height = int(gray.shape[0] * scale)
            gray_small = cv2.resize(gray, (new_width, new_height))
        else:
            gray_small = gray
            scale = 1.0
        
        # Detect faces (using smaller image)
        faces = self.face_cascade.detectMultiScale(
            gray_small,
            scaleFactor=1.2,  # Larger scale factor for speed
            minNeighbors=4,    # Fewer neighbors for speed
            minSize=(20, 20)   # Smaller min size
        )
        
        # Scale back coordinates
        if scale != 1.0:
            faces = [(int(x/scale), int(y/scale), int(w/scale), int(h/scale)) for (x, y, w, h) in faces]
        
        detections['faces'] = faces
        self.stats['faces_detected'] += len(faces)
        
        # Update face indicator
        self.detection_history['face'].append(len(faces) > 0)
        self.indicators['face_detected'] = sum(self.detection_history['face']) > len(self.detection_history['face']) // 2
        
        # Detect upper bodies (less frequent - every 3rd frame)
        if self.current_frame_count % 3 == 0:
            upper_bodies = self.upper_body_cascade.detectMultiScale(
                gray_small,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(40, 40)
            )
            
            if scale != 1.0:
                upper_bodies = [(int(x/scale), int(y/scale), int(w/scale), int(h/scale)) for (x, y, w, h) in upper_bodies]
            
            detections['upper_bodies'] = upper_bodies
            self.stats['bodies_detected'] += len(upper_bodies)
            
            # Update body indicator
            has_body = len(upper_bodies) > 0
        else:
            has_body = self.indicators['body_detected']  # Keep previous value
        
        self.detection_history['body'].append(has_body)
        self.indicators['body_detected'] = sum(self.detection_history['body']) > len(self.detection_history['body']) // 2
        
        # Any detection indicator
        self.indicators['any_detection'] = (self.indicators['face_detected'] or 
                                           self.indicators['body_detected'] or 
                                           self.indicators['movement_detected'])
        
        # Store last detections for skipped frames
        self.last_detections = detections
        
        return detections
    
    def draw_indicator_lights(self, frame):
        """Draw indicator lights on frame"""
        # Create indicator panel
        panel_x = frame.shape[1] - 180
        panel_y = 10
        light_size = 20
        spacing = 30
        
        # Draw panel background with semi-transparency
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 5, panel_y - 5), 
                     (panel_x + 170, panel_y + 120), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Face indicator
        color = (0, 255, 0) if self.indicators['face_detected'] else (0, 0, 255)
        cv2.circle(frame, (panel_x, panel_y + 10), light_size//2, color, -1)
        cv2.putText(frame, "Face", (panel_x + 30, panel_y + 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Body indicator
        color = (0, 255, 0) if self.indicators['body_detected'] else (0, 0, 255)
        cv2.circle(frame, (panel_x, panel_y + 10 + spacing), light_size//2, color, -1)
        cv2.putText(frame, "Body", (panel_x + 30, panel_y + 15 + spacing), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Movement indicator
        color = (0, 255, 0) if self.indicators['movement_detected'] else (0, 0, 255)
        cv2.circle(frame, (panel_x, panel_y + 10 + spacing*2), light_size//2, color, -1)
        cv2.putText(frame, "Movement", (panel_x + 30, panel_y + 15 + spacing*2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Any detection (big indicator)
        color = (0, 255, 0) if self.indicators['any_detection'] else (0, 0, 255)
        cv2.rectangle(frame, (panel_x - 5, panel_y + 90), 
                     (panel_x + 165, panel_y + 115), color, -1)
        cv2.putText(frame, "ACTIVE" if self.indicators['any_detection'] else "INACTIVE", 
                   (panel_x + 20, panel_y + 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    def draw_detections(self, frame, detections, movement_info):
        """Draw all detections on frame"""
        # Draw faces
        for (x, y, w, h) in detections['faces']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['face'], 3)
            cv2.putText(frame, "Face", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['face'], 2)
        
        # Draw upper bodies
        for (x, y, w, h) in detections['upper_bodies']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['upper_body'], 2)
            cv2.putText(frame, "Upper Body", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['upper_body'], 2)
        
        # Draw movement contours
        if movement_info['detected']:
            # Draw a pulsing red border effect
            pulse = int((np.sin(time.time() * 5) + 1) * 3) + 2
            cv2.rectangle(frame, (5, 5), (frame.shape[1]-5, frame.shape[0]-5), 
                         self.colors['movement'], pulse)
    
    def draw_info_panel(self, frame, detections, movement_info):
        """Draw information panel with statistics"""
        # Use semi-transparent overlay for panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        y_offset = 40
        info_lines = [
            f"FPS: {int(self.fps)}",
            f"Faces: {len(detections['faces'])}",
            f"Bodies: {len(detections['upper_bodies'])}",
            f"Movement: {movement_info['amount']}",
            f"Skip: {self.frame_skip} frame(s)",
            f"Events: {self.stats['movement_events']}"
        ]
        
        for line in info_lines:
            cv2.putText(frame, line, (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += 25
        
        # Draw movement graph
        if len(self.movement_history) > 1:
            graph_x = 20
            graph_y = 180
            graph_width = 260
            graph_height = 50
            
            cv2.rectangle(frame, (graph_x, graph_y), 
                         (graph_x + graph_width, graph_y + graph_height), 
                         (50, 50, 50), -1)
            
            points = []
            max_movement = max(self.movement_history) if max(self.movement_history) > 0 else 1
            
            for i, value in enumerate(self.movement_history):
                x = graph_x + int((i / len(self.movement_history)) * graph_width)
                y = graph_y + graph_height - int((value / max_movement) * graph_height)
                points.append((x, y))
            
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], self.colors['movement'], 2)
    
    def draw_persistent_info(self, frame, ip_address, fps_display, avg_process_time):
        """Draw information that should always be visible"""
        # Bottom info - always visible
        cv2.putText(frame, f"📱 Phone Camera: {ip_address}", 
                   (10, frame.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.putText(frame, f"FPS: {fps_display} | Process: {avg_process_time:.1f}ms | Skip: {self.frame_skip}", 
                   (10, frame.shape[0] - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.putText(frame, "Press 'q' quit, 's' screenshot, '+/-' speed, 'r' reset", 
                   (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw indicator lights
        self.draw_indicator_lights(frame)
    
    def process_frame(self, frame):
        """Process a single frame and return annotated frame"""
        # Always increment frame count
        self.current_frame_count += 1
        
        # Check if we should process this frame
        should_process = (self.current_frame_count % self.frame_skip == 0)
        
        if should_process:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate FPS
            self.calculate_fps()
            
            # Detect movement
            self.last_movement_info = self.detect_movement(gray)
            
            # Detect bodies
            detections = self.detect_bodies(gray, frame)
            
            # Draw all detections
            self.draw_detections(frame, detections, self.last_movement_info)
            
            # Draw information panel
            self.draw_info_panel(frame, detections, self.last_movement_info)
        else:
            # On skipped frames, still draw the last detection info
            # but don't run detection again
            self.draw_detections(frame, self.last_detections, self.last_movement_info)
            self.draw_info_panel(frame, self.last_detections, self.last_movement_info)
        
        # Add timestamp - always visible
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (frame.shape[1] - 250, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame

    # ==================== OPTIMIZED PHONE CAMERA ====================

    def connect_phone_ip_webcam_optimized(self, ip_address, port=8080):
        """Connect to phone using IP Webcam app with optimized settings"""
        
        # Try different stream URLs
        urls = [
            f"http://{ip_address}:{port}/video",
            f"http://{ip_address}:{port}/videofeed",
            f"http://{ip_address}:{port}/video?dummy=param.mjpg",
        ]
        
        for url in urls:
            print(f"Trying: {url}")
            cap = cv2.VideoCapture(url)
            if cap.isOpened():
                # Reduce buffer size to minimize lag
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print(f"✅ Connected using: {url}")
                return cap
        
        return None

    def run_phone_as_camera_laptop_preview(self):
        """USE PHONE AS CAMERA - LAPTOP AS PREVIEW (OPTIMIZED)"""
        print("\n" + "="*60)
        print("   📱 PHONE AS CAMERA - LAPTOP AS PREVIEW")
        print("   WITH INDICATOR LIGHTS & SPEED OPTIMIZATIONS")
        print("="*60)
        print("\n📱 Your phone will be the camera")
        print("💻 Your laptop will show the preview with detection")
        print("\n📋 Steps:")
        print("1. Install IP Webcam app on your phone")
        print("2. Open app and tap 'Start Server'")
        print("3. Enter your phone's IP address below")
        print("\n⚡ Speed Tips:")
        print("   - In IP Webcam app, set resolution to 320x240")
        print("   - Set FPS to 15, Quality to 50%")
        print("-"*50)
        
        ip_address = input("📱 Enter phone IP address: ").strip()
        port = input("📡 Enter port (default 8080): ").strip() or "8080"
        
        print(f"\n🔌 Connecting to phone at {ip_address}:{port}...")
        
        # Connect with optimized settings
        cap = self.connect_phone_ip_webcam_optimized(ip_address, int(port))
        
        if cap is None or not cap.isOpened():
            print("\n❌ Failed to connect to phone camera!")
            print("\n🔧 Troubleshooting tips:")
            print("1. Make sure IP Webcam app is running on phone")
            print("2. Check if phone and laptop are on SAME WiFi")
            print("3. Verify IP address is correct")
            print("4. Try changing port in IP Webcam settings")
            return
        
        print("\n✅ Connected successfully!")
        print("📱 Phone is now your camera")
        print("💻 Laptop showing preview with body detection")
        print("\n🎮 Controls:")
        print("   'q' - Quit")
        print("   's' - Save screenshot")
        print("   '+/-' - Adjust frame skip (speed/accuracy)")
        print("   'r' - Reset statistics")
        print("-"*50)
        
        screenshot_counter = 0
        frame_count = 0
        fps_display = 0
        fps_timer = time.time()
        
        # Performance monitoring
        process_times = deque(maxlen=30)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Lost connection to phone camera")
                break
            
            # Calculate FPS
            frame_count += 1
            if time.time() - fps_timer >= 1.0:
                fps_display = frame_count
                frame_count = 0
                fps_timer = time.time()
            
            # Process frame with timing
            start_time = time.time()
            processed_frame = self.process_frame(frame)
            process_time = (time.time() - start_time) * 1000  # ms
            process_times.append(process_time)
            avg_process_time = sum(process_times) / len(process_times)
            
            # Draw persistent info (always visible)
            self.draw_persistent_info(processed_frame, ip_address, fps_display, avg_process_time)
            
            # Show preview
            cv2.imshow("📱 PHONE CAMERA - LAPTOP PREVIEW (Body Movement Detection)", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Quitting...")
                break
            elif key == ord('s'):
                filename = f"phone_camera_screenshot_{screenshot_counter}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"📸 Screenshot saved as {filename}")
                screenshot_counter += 1
            elif key == ord('+') or key == ord('='):
                self.frame_skip = min(5, self.frame_skip + 1)
                print(f"⚡ Frame skip increased to {self.frame_skip} (faster)")
            elif key == ord('-'):
                self.frame_skip = max(1, self.frame_skip - 1)
                print(f"⚡ Frame skip decreased to {self.frame_skip} (smoother)")
            elif key == ord('r'):
                self.stats = {k: 0 for k in self.stats}
                print("📊 Statistics reset")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Disconnected from phone camera")

    # ==================== OTHER METHODS ====================

    def get_local_ip(self):
        """Get local IP address"""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except:
            return "192.168.0.103"

    def test_phone_connection(self):
        """Test connection to phone"""
        ip_address = input("Enter phone IP address to test: ").strip()
        
        ports = [8080, 4747, 5000, 8081]
        
        print(f"\nTesting connection to {ip_address}...")
        
        for port in ports:
            try:
                test_url = f"http://{ip_address}:{port}"
                response = requests.get(test_url, timeout=2)
                print(f"✅ Port {port}: Connected")
            except:
                print(f"❌ Port {port}: No response")
        
        print("\nIf IP Webcam is running, try: http://{}:8080/video".format(ip_address))

    def run_local_webcam(self):
        """Run with computer's webcam (local only)"""
        print("\nStarting with computer webcam...")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Press 'q' to quit, 's' to save screenshot")
        screenshot_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame = self.process_frame(frame)
            
            cv2.putText(processed_frame, "Local Webcam - Press 'q' to quit", 
                       (10, processed_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Local Webcam - Body Movement Detection", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"screenshot_{screenshot_counter}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved as {filename}")
                screenshot_counter += 1
        
        cap.release()
        cv2.destroyAllWindows()

    # ==================== MAIN MENU ====================

    def show_menu(self):
        """Show connection options menu"""
        print("\n" + "="*60)
        print("   BODY MOVEMENT DETECTOR - PHONE CONNECTION")
        print("="*60)
        print("\n📱 Choose connection method:")
        print("1️⃣  Computer webcam (local only)")
        print("2️⃣  Phone as camera - Laptop preview (with lights & speed) 👈")
        print("3️⃣  Test connection to phone")
        print("0️⃣  Exit")
        print("-"*60)
        
        choice = input("\nEnter your choice (0-3): ").strip()
        return choice

def main():
    """Main function to run the detector"""
    detector = BodyMovementDetector()
    
    while True:
        choice = detector.show_menu()
        
        if choice == '1':
            detector.run_local_webcam()
        
        elif choice == '2':
            detector.run_phone_as_camera_laptop_preview()
        
        elif choice == '3':
            detector.test_phone_connection()
        
        elif choice == '0':
            print("\nGoodbye! 👋")
            break
        
        else:
            print("Invalid choice. Please try again.")
        
        if choice != '0':
            input("\nPress Enter to return to menu...")

if __name__ == "__main__":
    try:
        # Install required packages if not present
        required_packages = ['flask', 'requests']
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                print(f"Installing {package}...")
                os.system(f"pip install {package}")
        
        main()
        
    except KeyboardInterrupt:
        print("\n\nProgram stopped by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()