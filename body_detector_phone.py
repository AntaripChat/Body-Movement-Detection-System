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
        self.movement_threshold = 30000
        self.movement_history = []
        self.max_history = 30
        
        # Detection colors
        self.colors = {
            'face': (255, 0, 0),        # Blue
            'upper_body': (0, 255, 0),   # Green
            'full_body': (0, 255, 255),  # Yellow
            'movement': (0, 0, 255)      # Red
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
            diff = cv2.absdiff(self.previous_gray, gray)
            diff = cv2.GaussianBlur(diff, (5, 5), 0)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            movement_amount = cv2.countNonZero(thresh)
            movement_info['amount'] = movement_amount
            
            self.movement_history.append(movement_amount)
            if len(self.movement_history) > self.max_history:
                self.movement_history.pop(0)
            
            if movement_amount > self.movement_threshold:
                movement_info['detected'] = True
                movement_info['contours'] = contours
                self.stats['movement_events'] += 1
        
        self.previous_gray = gray.copy()
        return movement_info
    
    def detect_bodies(self, gray, frame):
        """Detect faces and bodies in frame"""
        detections = {
            'faces': [],
            'upper_bodies': [],
            'full_bodies': []
        }
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.detection_settings['face']['scale'],
            minNeighbors=self.detection_settings['face']['neighbors'],
            minSize=self.detection_settings['face']['min_size']
        )
        detections['faces'] = faces
        self.stats['faces_detected'] += len(faces)
        
        # Detect upper bodies
        upper_bodies = self.upper_body_cascade.detectMultiScale(
            gray,
            scaleFactor=self.detection_settings['upper_body']['scale'],
            minNeighbors=self.detection_settings['upper_body']['neighbors'],
            minSize=self.detection_settings['upper_body']['min_size']
        )
        detections['upper_bodies'] = upper_bodies
        self.stats['bodies_detected'] += len(upper_bodies)
        
        # Detect full bodies
        full_bodies = self.full_body_cascade.detectMultiScale(
            gray,
            scaleFactor=self.detection_settings['full_body']['scale'],
            minNeighbors=self.detection_settings['full_body']['neighbors'],
            minSize=self.detection_settings['full_body']['min_size']
        )
        detections['full_bodies'] = full_bodies
        
        return detections
    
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
        
        # Draw full bodies
        for (x, y, w, h) in detections['full_bodies']:
            cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['full_body'], 2)
            cv2.putText(frame, "Full Body", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['full_body'], 2)
        
        # Draw movement contours
        if movement_info['detected']:
            for contour in movement_info['contours']:
                if cv2.contourArea(contour) > 1000:
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), self.colors['movement'], 2)
            
            cv2.putText(frame, "MOVEMENT DETECTED!", (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.colors['movement'], 3)
    
    def draw_info_panel(self, frame, detections, movement_info):
        """Draw information panel with statistics"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        y_offset = 40
        info_lines = [
            f"FPS: {int(self.fps)}",
            f"Faces: {len(detections['faces'])}",
            f"Upper Bodies: {len(detections['upper_bodies'])}",
            f"Full Bodies: {len(detections['full_bodies'])}",
            f"Movement: {'Yes' if movement_info['detected'] else 'No'}",
            f"Movement Level: {movement_info['amount']}",
            f"Total Events: {self.stats['movement_events']}"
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
    
    def process_frame(self, frame):
        """Process a single frame and return annotated frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate FPS
        self.calculate_fps()
        
        # Detect movement
        movement_info = self.detect_movement(gray)
        
        # Detect bodies
        detections = self.detect_bodies(gray, frame)
        
        # Draw all detections
        self.draw_detections(frame, detections, movement_info)
        
        # Draw information panel
        self.draw_info_panel(frame, detections, movement_info)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (frame.shape[1] - 250, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame

    # ==================== PHONE AS CAMERA - LAPTOP PREVIEW ====================

    def connect_phone_ip_webcam(self, ip_address, port=8080):
        """Connect to phone using IP Webcam app"""
        url = f"http://{ip_address}:{port}/video"
        print(f"Connecting to IP Webcam at {url}")
        
        try:
            # Test connection
            test_url = f"http://{ip_address}:{port}/status.json"
            response = requests.get(test_url, timeout=5)
            if response.status_code == 200:
                print("✅ Successfully connected to phone camera!")
                return cv2.VideoCapture(url)
            else:
                print("❌ Could not connect to phone camera")
                return None
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return None

    def run_phone_as_camera_laptop_preview(self):
        """USE PHONE AS CAMERA - LAPTOP AS PREVIEW"""
        print("\n" + "="*60)
        print("   📱 PHONE AS CAMERA - LAPTOP AS PREVIEW")
        print("="*60)
        print("\n📱 Your phone will be the camera")
        print("💻 Your laptop will show the preview with detection")
        print("\n📋 Steps:")
        print("1. Install IP Webcam app on your phone")
        print("2. Open app and tap 'Start Server'")
        print("3. Enter your phone's IP address below")
        print("\n🔍 Find your phone's IP:")
        print("   - Android: Settings → Wi-Fi → Tap network → IP address")
        print("   - iPhone: Settings → Wi-Fi → (i) next to network")
        print("-"*50)
        
        ip_address = input("📱 Enter phone IP address: ").strip()
        port = input("📡 Enter port (default 8080): ").strip() or "8080"
        
        print(f"\n🔌 Connecting to phone at {ip_address}:{port}...")
        
        # Connect to phone camera
        cap = self.connect_phone_ip_webcam(ip_address, int(port))
        
        if cap is None or not cap.isOpened():
            print("\n❌ Failed to connect to phone camera!")
            print("\n🔧 Troubleshooting tips:")
            print("1. Make sure IP Webcam app is running on phone")
            print("2. Check if phone and laptop are on SAME WiFi")
            print("3. Verify IP address is correct")
            print("4. Disable phone firewall temporarily")
            print("5. Try restarting IP Webcam app")
            return
        
        print("\n✅ Connected successfully!")
        print("📱 Phone is now your camera")
        print("💻 Laptop showing preview with body detection")
        print("\n🎮 Controls:")
        print("   'q' - Quit")
        print("   's' - Save screenshot")
        print("-"*50)
        
        screenshot_counter = 0
        frame_count = 0
        fps_display = 0
        fps_timer = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Lost connection to phone camera")
                print("🔄 Check if IP Webcam app is still running on phone")
                break
            
            # Calculate FPS
            frame_count += 1
            if time.time() - fps_timer >= 1.0:
                fps_display = frame_count
                frame_count = 0
                fps_timer = time.time()
            
            # Process frame (detection, drawing, etc.)
            processed_frame = self.process_frame(frame)
            
            # Add connection info to laptop preview
            cv2.putText(processed_frame, f"📱 Phone Camera: {ip_address}", 
                       (10, processed_frame.shape[0] - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(processed_frame, f"FPS: {fps_display}", 
                       (processed_frame.shape[1] - 150, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            cv2.putText(processed_frame, "Press 'q' to quit, 's' for screenshot", 
                       (10, processed_frame.shape[0] - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show preview on laptop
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
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Disconnected from phone camera")

    # ==================== PHONE AS CAMERA - WITH WEB VIEW (OPTIONAL) ====================

    def run_phone_as_camera_with_web(self, port=5000):
        """Phone as camera, laptop preview + optional web view"""
        
        app = Flask(__name__)
        
        HTML_TEMPLATE = '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Phone Camera View</title>
            <style>
                body { background: #1a1a1a; color: white; font-family: Arial; text-align: center; }
                h1 { color: #4CAF50; }
                .video-container { max-width: 100%; margin: 20px auto; }
                img { width: 100%; max-width: 800px; border: 3px solid #4CAF50; border-radius: 10px; }
                .status { color: #4CAF50; }
            </style>
        </head>
        <body>
            <h1>📱 Phone Camera Feed</h1>
            <p>Status: <span class="status">● Live</span></p>
            <div class="video-container">
                <img src="{{ url_for('video_feed') }}" alt="Phone Camera Feed">
            </div>
            <p>Viewing phone camera on laptop browser</p>
        </body>
        </html>
        '''
        
        @app.route('/')
        def index():
            return render_template_string(HTML_TEMPLATE)
        
        @app.route('/video_feed')
        def video_feed():
            return Response(self.generate_phone_frames(),
                          mimetype='multipart/x-mixed-replace; boundary=frame')
        
        # Get computer IP
        computer_ip = self.get_local_ip()
        
        print(f"\n{'='*60}")
        print(f"   📱 PHONE AS CAMERA - LAPTOP PREVIEW + WEB VIEW")
        print(f"{'='*60}")
        print(f"\n📱 Phone is the camera")
        print(f"💻 Laptop preview window opening...")
        print(f"🌐 Web view available at: http://{computer_ip}:{port}")
        print(f"\nControls:")
        print("   'q' - Quit in laptop window")
        print("   's' - Save screenshot")
        print(f"\n{'='*60}\n")
        
        # Start phone camera capture in separate thread
        camera_thread = threading.Thread(target=self.capture_from_phone)
        camera_thread.daemon = True
        camera_thread.start()
        
        # Start Flask server
        app.run(host='0.0.0.0', port=port, threaded=True)
    
    def capture_from_phone(self):
        """Capture from phone camera and process frames"""
        print("\n📱 Enter phone IP address for camera:")
        ip_address = input("Phone IP: ").strip()
        port = input("Port (default 8080): ").strip() or "8080"
        
        url = f"http://{ip_address}:{port}/video"
        cap = cv2.VideoCapture(url)
        
        if not cap.isOpened():
            print("❌ Failed to connect to phone camera")
            return
        
        print("✅ Connected to phone camera")
        print("💻 Laptop preview window opening...")
        
        screenshot_counter = 0
        frame_count = 0
        fps_display = 0
        fps_timer = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Lost connection to phone")
                break
            
            # Calculate FPS
            frame_count += 1
            if time.time() - fps_timer >= 1.0:
                fps_display = frame_count
                frame_count = 0
                fps_timer = time.time()
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Add info
            cv2.putText(processed_frame, f"📱 Phone Camera", 
                       (10, processed_frame.shape[0] - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(processed_frame, f"FPS: {fps_display}", 
                       (processed_frame.shape[1] - 150, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Store for web streaming
            with self.frame_lock:
                self.current_frame = processed_frame.copy()
            
            # Show laptop preview
            cv2.imshow("📱 PHONE CAMERA - LAPTOP PREVIEW", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"phone_cam_{screenshot_counter}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"📸 Screenshot saved: {filename}")
                screenshot_counter += 1
        
        cap.release()
        cv2.destroyAllWindows()
        os._exit(0)
    
    def generate_phone_frames(self):
        """Generate frames from phone camera for web viewing"""
        while True:
            with self.frame_lock:
                if self.current_frame is None:
                    time.sleep(0.03)
                    continue
                
                frame = self.current_frame.copy()
                cv2.putText(frame, "Web View", (frame.shape[1] - 150, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ret:
                    continue
                    
                frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.03)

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

    # ==================== OTHER METHODS ====================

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
        print("2️⃣  Phone as camera - Laptop preview 👈 (What you want!)")
        print("3️⃣  Phone as camera - Laptop preview + Web view (optional)")
        print("4️⃣  Network streaming server (advanced)")
        print("5️⃣  Test connection to phone")
        print("0️⃣  Exit")
        print("-"*60)
        
        choice = input("\nEnter your choice (0-5): ").strip()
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
            detector.run_phone_as_camera_with_web(port=5000)
        
        elif choice == '4':
            port = input("Enter port for streaming server (default 9999): ").strip()
            port = int(port) if port else 9999
            # This would need implementation
            print("Coming soon...")
        
        elif choice == '5':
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