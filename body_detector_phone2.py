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
        self.phone_count = 0
        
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
        
        # Store frame for web streaming
        with self.frame_lock:
            self.current_frame = frame.copy()
        
        return frame

    # ==================== PHONE CONNECTION METHODS ====================

    def connect_phone_ip_webcam(self, ip_address, port=8080):
        """Connect to phone using IP Webcam app"""
        url = f"http://{ip_address}:{port}/video"
        print(f"Connecting to IP Webcam at {url}")
        
        try:
            # Test connection
            test_url = f"http://{ip_address}:{port}/status.json"
            response = requests.get(test_url, timeout=5)
            if response.status_code == 200:
                print("Successfully connected to phone camera!")
                return cv2.VideoCapture(url)
            else:
                print("Could not connect to phone camera")
                return None
        except Exception as e:
            print(f"Connection failed: {e}")
            return None

    def run_with_phone_ip_webcam(self):
        """Run detector using phone as camera (IP Webcam)"""
        print("\n=== IP Webcam Phone Connection ===")
        print("1. Install IP Webcam app on your phone")
        print("2. Open app and start server")
        print("3. Enter your phone's IP address (e.g., 192.168.1.100)")
        
        ip_address = input("Enter phone IP address: ").strip()
        port = input("Enter port (default 8080): ").strip() or "8080"
        
        cap = self.connect_phone_ip_webcam(ip_address, int(port))
        
        if cap is None or not cap.isOpened():
            print("Failed to connect to phone camera")
            print("\nTroubleshooting tips:")
            print("- Make sure phone and computer are on same WiFi")
            print("- Check if IP address is correct")
            print("- Disable phone firewall temporarily")
            print("- Try restarting IP Webcam app")
            return
        
        print("\nConnected successfully! Press 'q' to quit")
        
        screenshot_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lost connection to phone")
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame = self.process_frame(frame)
            
            # Add connection info
            cv2.putText(processed_frame, f"Phone Camera: {ip_address}", (10, processed_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.imshow("Phone Camera - Body Movement Detection", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"phone_screenshot_{screenshot_counter}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved as {filename}")
                screenshot_counter += 1
        
        cap.release()
        cv2.destroyAllWindows()

    # ==================== NETWORK STREAMING SERVER ====================

    def start_streaming_server(self, host='0.0.0.0', port=9999):
        """Start a server to receive video stream from phone"""
        print(f"\n=== Starting Network Streaming Server on {host}:{port} ===")
        
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((host, port))
        server_socket.listen(1)
        
        print(f"Waiting for phone connection on port {port}...")
        print("Use an app like 'IP Camera' or custom sender app on phone")
        
        try:
            conn, addr = server_socket.accept()
            print(f"Connected to phone: {addr}")
            
            data = b""
            payload_size = struct.calcsize("Q")
            
            while True:
                # Receive frame size
                while len(data) < payload_size:
                    packet = conn.recv(4*1024)
                    if not packet:
                        break
                    data += packet
                
                if len(data) < payload_size:
                    break
                    
                packed_msg_size = data[:payload_size]
                data = data[payload_size:]
                msg_size = struct.unpack("Q", packed_msg_size)[0]
                
                # Receive frame data
                while len(data) < msg_size:
                    data += conn.recv(4*1024)
                
                frame_data = data[:msg_size]
                data = data[msg_size:]
                
                # Deserialize frame
                frame = pickle.loads(frame_data)
                frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display
                cv2.imshow("Network Stream - Body Movement Detection", processed_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except Exception as e:
            print(f"Error in streaming: {e}")
        finally:
            conn.close()
            server_socket.close()
            cv2.destroyAllWindows()

    # ==================== WEB INTERFACE (VIEW ON PHONE) ====================

    def start_web_server(self, port=5000):
        """Start a web server to view processed video on phone with laptop preview"""
        
        app = Flask(__name__)
        
        HTML_TEMPLATE = '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Body Movement Detection - Phone View</title>
            <style>
                body { 
                    background: #1a1a1a; 
                    color: white; 
                    font-family: Arial; 
                    text-align: center;
                    margin: 0;
                    padding: 20px;
                }
                h1 { color: #4CAF50; }
                .status {
                    background: #333;
                    padding: 10px;
                    border-radius: 5px;
                    margin: 10px auto;
                    max-width: 400px;
                }
                .connected { color: #4CAF50; }
                .disconnected { color: #ff4444; }
                .video-container {
                    max-width: 100%;
                    margin: 20px auto;
                    border: 3px solid #4CAF50;
                    border-radius: 10px;
                    overflow: hidden;
                }
                img { width: 100%; height: auto; }
                .stats {
                    background: #333;
                    padding: 15px;
                    border-radius: 10px;
                    margin: 20px auto;
                    max-width: 400px;
                }
                .stat-item {
                    display: flex;
                    justify-content: space-between;
                    margin: 10px 0;
                    padding: 5px;
                    border-bottom: 1px solid #444;
                }
                .label { color: #888; }
                .value { color: #4CAF50; font-weight: bold; }
                .controls {
                    margin: 20px 0;
                }
                button {
                    background: #4CAF50;
                    color: white;
                    border: none;
                    padding: 10px 20px;
                    margin: 5px;
                    border-radius: 5px;
                    font-size: 16px;
                    cursor: pointer;
                }
                button:hover { background: #45a049; }
                .info {
                    color: #888;
                    font-size: 12px;
                    margin-top: 20px;
                }
            </style>
        </head>
        <body>
            <h1>📱 Body Movement Detection</h1>
            <div class="status" id="status">
                Status: <span class="connected">● Live</span>
            </div>
            <div class="video-container">
                <img src="{{ url_for('video_feed') }}" alt="Live Feed" onload="updateStatus()">
            </div>
            
            <div class="stats">
                <h3>Live Statistics</h3>
                <div class="stat-item">
                    <span class="label">FPS:</span>
                    <span class="value" id="fps">-</span>
                </div>
                <div class="stat-item">
                    <span class="label">Faces Detected:</span>
                    <span class="value" id="faces">-</span>
                </div>
                <div class="stat-item">
                    <span class="label">Bodies Detected:</span>
                    <span class="value" id="bodies">-</span>
                </div>
                <div class="stat-item">
                    <span class="label">Movement:</span>
                    <span class="value" id="movement">-</span>
                </div>
                <div class="stat-item">
                    <span class="label">Connected Phones:</span>
                    <span class="value" id="phones">1</span>
                </div>
            </div>
            
            <div class="controls">
                <button onclick="location.reload()">🔄 Refresh Feed</button>
                <button onclick="toggleFullscreen()">📱 Fullscreen</button>
            </div>
            
            <div class="info">
                Viewing on phone • Connected to computer: {{ computer_ip }}
            </div>
            
            <script>
                function toggleFullscreen() {
                    const container = document.querySelector('.video-container');
                    if (document.fullscreenElement) {
                        document.exitFullscreen();
                    } else {
                        container.requestFullscreen();
                    }
                }
                
                function updateStatus() {
                    document.getElementById('status').innerHTML = 'Status: <span class="connected">● Live - Connected</span>';
                }
                
                // Auto-reconnect if image fails to load
                document.querySelector('img').onerror = function() {
                    document.getElementById('status').innerHTML = 'Status: <span class="disconnected">● Disconnected - Reconnecting...</span>';
                    setTimeout(() => location.reload(), 3000);
                };
            </script>
        </body>
        </html>
        '''
        
        # Get computer IP
        computer_ip = self.get_local_ip()
        
        @app.route('/')
        def index():
            return render_template_string(HTML_TEMPLATE, computer_ip=computer_ip)
        
        @app.route('/video_feed')
        def video_feed():
            return Response(self.generate_web_frames(),
                          mimetype='multipart/x-mixed-replace; boundary=frame')
        
        print(f"\n{'='*60}")
        print(f"   BODY MOVEMENT DETECTION - PREVIEW MODE")
        print(f"{'='*60}")
        print(f"\n📺 LAPTOP PREVIEW: Opening window on your laptop...")
        print(f"📱 PHONE VIEW:    http://{computer_ip}:{port}")
        print(f"\nInstructions:")
        print(f"1. A window will open on your laptop showing the video feed")
        print(f"2. Open the URL above on your phone to view the same feed")
        print(f"3. Press 'q' in the laptop window to quit")
        print(f"4. Press 's' in laptop window to save screenshot")
        print(f"\n{'='*60}\n")
        
        # Start laptop preview in a separate thread
        preview_thread = threading.Thread(target=self.run_local_webcam_with_stream, args=(port,))
        preview_thread.daemon = True
        preview_thread.start()
        
        # Start Flask server
        app.run(host='0.0.0.0', port=port, threaded=True)
    
    def get_local_ip(self):
        """Get local IP address"""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except:
            return "192.168.0.103"  # Your IP from earlier
    
    def generate_web_frames(self):
        """Generate frames for web streaming"""
        while True:
            with self.frame_lock:
                if self.current_frame is None:
                    time.sleep(0.03)
                    continue
                
                # Make a copy to avoid modification during encoding
                frame = self.current_frame.copy()
                
                # Add phone viewer notification
                self.phone_count += 1
                if self.phone_count > 1000000:
                    self.phone_count = 0
                
                cv2.putText(frame, f"Streaming to Phone ({self.phone_count})", 
                           (frame.shape[1] - 250, frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Encode frame
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ret:
                    continue
                    
                frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.03)  # ~30 FPS
    
    def run_local_webcam_with_stream(self, port):
        """Run with computer's webcam and show preview while streaming"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Lower resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print(f"\n📸 Laptop camera preview opened - Press 'q' to quit")
        print(f"📱 Phone viewers can connect to http://{self.get_local_ip()}:{port}")
        
        screenshot_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera disconnected")
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame (detection, drawing, etc.)
            processed_frame = self.process_frame(frame)
            
            # Add streaming info to laptop preview
            cv2.putText(processed_frame, f"Streaming to Phone: http://{self.get_local_ip()}:{port}", 
                       (10, processed_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.putText(processed_frame, "Press 'q' to quit, 's' for screenshot", 
                       (10, processed_frame.shape[0] - 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show preview
            cv2.imshow("Laptop Preview - Body Movement Detection (Streaming to Phone)", processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"preview_screenshot_{screenshot_counter}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"📸 Screenshot saved as {filename}")
                screenshot_counter += 1
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n📸 Laptop preview closed")
        os._exit(0)  # Force exit to close Flask server too

    # ==================== DROIDCAM SUPPORT ====================

    def run_with_droidcam(self):
        """Use DroidCam app as camera source"""
        print("\n=== DroidCam Connection ===")
        print("1. Install DroidCam on phone and computer")
        print("2. Connect both to same WiFi")
        print("3. Start DroidCam on phone")
        print("4. Connect from computer DroidCam client")
        
        # DroidCam typically creates a virtual camera
        # Try different camera indices
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Testing camera {i}...")
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Using camera index {i} for DroidCam")
                    break
            cap.release()
        
        cap = cv2.VideoCapture(1)  # Often DroidCam is index 1
        
        if not cap.isOpened():
            print("Could not find DroidCam virtual camera")
            print("Try running DroidCam client first")
            return
        
        print("Connected to DroidCam! Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame = self.process_frame(frame)
            cv2.imshow("DroidCam - Body Movement Detection", processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

    # ==================== MAIN MENU ====================

    def show_menu(self):
        """Show connection options menu"""
        print("\n" + "="*50)
        print("   BODY MOVEMENT DETECTOR - PHONE CONNECTION")
        print("="*50)
        print("\nChoose connection method:")
        print("1️⃣  Use computer webcam (local only)")
        print("2️⃣  Use phone as camera (IP Webcam app)")
        print("3️⃣  Stream to phone WITH laptop preview 👈 NEW!")
        print("4️⃣  Network streaming server (advanced)")
        print("5️⃣  Use DroidCam")
        print("6️⃣  Test connection to phone")
        print("0️⃣  Exit")
        print("-"*50)
        
        choice = input("\nEnter your choice (0-6): ").strip()
        return choice

    def test_phone_connection(self):
        """Test connection to phone"""
        ip_address = input("Enter phone IP address to test: ").strip()
        
        # Test common ports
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
        print("\nStarting with computer webcam (local only)...")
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
            
            # Add instructions
            cv2.putText(processed_frame, "Local Webcam Only - Press 'q' to quit", 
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

def main():
    """Main function to run the detector"""
    detector = BodyMovementDetector()
    
    while True:
        choice = detector.show_menu()
        
        if choice == '1':
            detector.run_local_webcam()
        
        elif choice == '2':
            detector.run_with_phone_ip_webcam()
        
        elif choice == '3':
            print("\n🚀 Starting enhanced mode with laptop preview and phone streaming...")
            detector.start_web_server(port=5000)
        
        elif choice == '4':
            port = input("Enter port for streaming server (default 9999): ").strip()
            port = int(port) if port else 9999
            detector.start_streaming_server(port=port)
        
        elif choice == '5':
            detector.run_with_droidcam()
        
        elif choice == '6':
            detector.test_phone_connection()
        
        elif choice == '0':
            print("\nGoodbye!")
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