# Body Movement Detection System

## 📱 Overview
Use your phone as a wireless camera for real-time face, body, and movement detection on your laptop.

![App Screenshot](your_screenshot.png)

## ✨ Features
- **Face Detection** - Blue boxes
- **Body Detection** - Green boxes  
- **Movement Detection** - Red alerts
- **Status Lights** - Live indicators
- **FPS Counter** - Performance stats

## 🚀 Quick Start

### 1. Install Python Packages
```bash
pip install opencv-python numpy requests flask
```

### 2. Install IP Webcam on Phone
- [Android App](https://play.google.com/store/apps/details?id=com.pas.webcam)
- [iPhone App](https://apps.apple.com/us/app/ip-webcam/id1195765364)

### 3. Connect Phone
- Open IP Webcam app → Tap "Start Server"
- Note IP address (e.g., `192.168.0.105:8080`)

### 4. Run Program
```bash
python body_detector.py
```
Select option **2** and enter your phone's IP.

## 🎮 Controls
| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Screenshot |
| `+` | Faster |
| `-` | Smoother |
| `r` | Reset stats |

## 📸 Screenshots
*Add your screenshots here:*

**Main Interface**
![Main](your_screenshot1.png)

**Detection Example**  
![Detection](your_screenshot2.png)

**Status Lights**
![Status](your_screenshot3.png)

## ⚡ Tips
- Set phone camera to **320x240** for best speed
- Both devices on same WiFi network
- Good lighting improves detection

## 📝 Requirements
- Python 3.7+
- WiFi network
- Phone with camera

## 🔧 Troubleshooting
- **Can't connect?** Check firewall settings
- **Slow video?** Lower resolution in IP Webcam
- **No detection?** Improve lighting
\