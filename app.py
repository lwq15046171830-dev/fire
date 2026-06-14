import os
import cv2
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from fire_detector import FireDetector
import json

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

# Create folders
for folder in [UPLOAD_FOLDER, MODEL_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Initialize detector
detector = FireDetector(model_name='yolov8m.pt', confidence_threshold=0.4)

# Detection history
detection_history = []

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect():
    """
    Detect fire/smoke in uploaded image
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed. Use: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Run detection
        result = detector.detect_fire(filepath)
        
        if not result['success']:
            return jsonify(result), 400
        
        # Annotate image
        output_filename = 'result_' + filename
        output_filepath = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        detector.annotate_image(filepath, result['detections'], output_filepath)
        
        # Prepare response
        response = {
            'success': True,
            'has_fire': result['has_fire'],
            'alert_level': result['alert_level'],
            'max_confidence': result['max_confidence'],
            'detections': result['detections'],
            'detection_count': result['detection_count'],
            'fire_count': result['fire_count'],
            'result_image': f'/uploads/{output_filename}',
            'original_image': f'/uploads/{filename}',
            'timestamp': result['timestamp']
        }
        
        # Add to history
        detection_history.append({
            'filename': filename,
            'has_fire': result['has_fire'],
            'alert_level': result['alert_level'],
            'detection_count': result['detection_count'],
            'timestamp': result['timestamp']
        })
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """
    Serve uploaded/result files
    """
    try:
        return send_file(os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename)))
    except Exception as e:
        return jsonify({'error': str(e)}), 404

@app.route('/api/history')
def get_history():
    """
    Get detection history
    """
    return jsonify({
        'history': detection_history[-20:],  # Last 20 detections
        'total': len(detection_history)
    })

@app.route('/api/info')
def get_info():
    """
    Get system information
    """
    return jsonify({
        'model': 'YOLOv8 Medium',
        'classes': 80,
        'confidence_threshold': 0.4,
        'supported_formats': list(ALLOWED_EXTENSIONS),
        'max_file_size': f'{MAX_FILE_SIZE // (1024*1024)}MB'
    })

if __name__ == '__main__':
    print("🔥 Fire & Smoke Detection System")
    print("🚀 Starting server...")
    print("🌐 Open http://localhost:5000 in your browser")
    print("⏹️  Press Ctrl+C to stop")
    app.run(debug=True, host='0.0.0.0', port=5000)
