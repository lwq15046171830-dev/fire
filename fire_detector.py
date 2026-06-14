import os
import cv2
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from typing import List, Dict, Tuple

class FireDetector:
    """Fire and smoke detection using YOLOv8"""
    
    def __init__(self, model_name='yolov8m.pt', confidence_threshold=0.5):
        """
        Initialize fire detector
        
        Args:
            model_name: YOLO model to use (nano/small/medium/large/xlarge)
            confidence_threshold: Minimum confidence for detections
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = 'cuda' if os.environ.get('USE_GPU', 'true').lower() == 'true' else 'cpu'
        print(f"📍 Using device: {self.device}")
        self.load_model()
    
    def load_model(self):
        """Load YOLOv8 model"""
        if self.model is None:
            print(f"🔄 Loading {self.model_name}...")
            self.model = YOLO(self.model_name)
            print(f"✅ Model loaded successfully!")
    
    def detect_fire(self, image_path: str) -> Dict:
        """
        Detect fire and smoke in an image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with detection results
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {'success': False, 'error': 'Failed to read image'}
        
        # Get original dimensions
        orig_height, orig_width = image.shape[:2]
        
        # Run detection
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        
        # Extract detections
        detections = []
        has_fire = False
        max_confidence = 0
        
        # Fire-related keywords
        fire_keywords = ['fire', 'smoke', 'flame', 'burn']
        
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = result.names[cls].lower()
                
                # Check if detection is fire/smoke related
                is_fire = any(keyword in cls_name for keyword in fire_keywords)
                
                if is_fire:
                    has_fire = True
                    max_confidence = max(max_confidence, conf)
                
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                detections.append({
                    'class': result.names[cls],
                    'confidence': conf,
                    'is_fire': is_fire,
                    'bbox': [x1, y1, x2, y2]
                })
        
        # Determine alert level
        if has_fire:
            if max_confidence > 0.8:
                alert_level = 'critical'
            elif max_confidence > 0.6:
                alert_level = 'high'
            else:
                alert_level = 'medium'
        else:
            alert_level = 'safe'
        
        return {
            'success': True,
            'has_fire': has_fire,
            'alert_level': alert_level,
            'max_confidence': max_confidence,
            'detections': detections,
            'detection_count': len(detections),
            'fire_count': sum(1 for d in detections if d['is_fire']),
            'image_size': [orig_width, orig_height],
            'timestamp': datetime.now().isoformat()
        }
    
    def annotate_image(self, image_path: str, detections: List[Dict], output_path: str) -> bool:
        """
        Draw detection boxes on image
        
        Args:
            image_path: Input image path
            detections: List of detection results
            output_path: Output image path
            
        Returns:
            True if successful
        """
        image = cv2.imread(image_path)
        if image is None:
            return False
        
        # Color coding: red for fire, orange for smoke, yellow for other
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            conf = det['confidence']
            class_name = det['class']
            is_fire = det['is_fire']
            
            # Choose color based on fire/smoke
            if is_fire:
                if 'fire' in class_name.lower() or 'flame' in class_name.lower():
                    color = (0, 0, 255)  # Red for fire
                else:
                    color = (0, 165, 255)  # Orange for smoke
            else:
                color = (0, 255, 255)  # Yellow for others
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Background for label
            cv2.rectangle(image, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), color, -1)
            
            # Text
            cv2.putText(image, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save annotated image
        cv2.imwrite(output_path, image)
        return True
