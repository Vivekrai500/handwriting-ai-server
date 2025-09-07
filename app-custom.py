#!/usr/bin/env python3
"""
Custom AI Models Flask Server
Integration of custom-built AI models
No external API dependencies
"""

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import time
import traceback
from datetime import datetime
import sys

# Add custom models to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from custom_models import CustomAIEngine

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), '..', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

# Initialize custom AI engine
print("🔧 Initializing Custom AI Models...")
ai_engine = CustomAIEngine()
print("✅ Custom AI Engine Ready!")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "🧠 Smart Handwriting Assistant - Custom AI Models",
        "version": "1.0.0-custom",
        "status": "running",
        "models": "Built from scratch for college project",
        "api_dependencies": "None - All custom implementation"
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "version": "1.0.0-custom",
        "timestamp": datetime.now().isoformat(),
        "backend_type": "Custom AI Models",
        "features": {
            "custom_ocr_model": True,
            "custom_math_solver": True,
            "custom_text_summarizer": True,
            "external_api_dependencies": False,
            "college_project": True
        }
    })

@app.route('/process-image', methods=['POST'])
def process_image():
    start_time = time.time()
    
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "No image file provided"}), 400
        
        file = request.files['image']
        processing_type = request.form.get('processing_type', 'text')
        
        if not file.filename or not allowed_file(file.filename):
            return jsonify({"success": False, "error": "Invalid file type"}), 400
        
        # Save uploaded file
        filename = f"{int(time.time())}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"📷 Processing {processing_type} request for: {filename}")
        
        # Process with custom AI models
        result = ai_engine.process_handwriting(filepath, processing_type)
        result["processing_time"] = time.time() - start_time
        
        # Cleanup
        try:
            os.remove(filepath)
        except:
            pass
        
        print(f"✅ Processing completed in {result['processing_time']:.2f}s")
        return jsonify(result)
        
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"❌ Processing error: {error_trace}")
        
        return jsonify({
            "success": False,
            "error": f"Custom AI processing failed: {str(e)}",
            "processing_time": time.time() - start_time if 'start_time' in locals() else 0,
            "custom_models": True
        }), 500

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    print("🚀 Starting Custom AI Models Server...")
    print("🧠 All models built from scratch")
    print("📚 Perfect for college project demonstration")
    app.run(debug=False, host='0.0.0.0', port=port)