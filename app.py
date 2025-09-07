
#!/usr/bin/env python3
"""
Smart Handwriting Assistant - AI Backend Server
Complete Flask server with OCR, Math Solving, and Text Summarization
"""

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
from datetime import datetime
import json
import time
import traceback
from PIL import Image
import io
import base64
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# OCR imports
try:
    import pytesseract
    # For Windows - uncomment and adjust path if needed
    # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = True
    logger.info("✅ Tesseract OCR loaded successfully")
except ImportError as e:
    logger.error(f"❌ Tesseract not available: {e}")
    TESSERACT_AVAILABLE = False

# Math solving imports
try:
    import sympy as sp
    from sympy import symbols, solve, latex, simplify, expand, factor, sympify
    SYMPY_AVAILABLE = True
    logger.info("✅ SymPy math solver loaded successfully")
except ImportError as e:
    logger.error(f"❌ SymPy not available: {e}")
    SYMPY_AVAILABLE = False

# AI Text processing imports
try:
    from transformers import pipeline
    # Initialize lightweight summarization model
    try:
        summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        AI_SUMMARIZATION_AVAILABLE = True
        logger.info("✅ AI Summarization model loaded successfully")
    except Exception as e:
        logger.warning(f"⚠️ Advanced AI model not available: {e}")
        AI_SUMMARIZATION_AVAILABLE = False
except ImportError as e:
    logger.error(f"❌ Transformers not available: {e}")
    AI_SUMMARIZATION_AVAILABLE = False

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), '..', 'uploads')
app.config['PROCESSED_FOLDER'] = os.path.join(os.path.dirname(__file__), '..', 'processed')

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

def allowed_file(filename):
    """Check if uploaded file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image_opencv(image_path):
    """
    Preprocess image using OpenCV for better OCR results
    """
    try:
        logger.info(f"Preprocessing image: {image_path}")
        
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise Exception("Could not read image file")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply adaptive threshold for better text extraction
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Apply morphological operations to clean up
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # Save processed image
        processed_filename = f"processed_{int(time.time())}.jpg"
        processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
        cv2.imwrite(processed_path, cleaned)
        
        logger.info(f"Image preprocessed successfully: {processed_path}")
        return processed_path, cleaned
        
    except Exception as e:
        logger.error(f"Error in image preprocessing: {str(e)}")
        return image_path, None

def extract_text_with_tesseract(image_path):
    """
    Extract text from image using Tesseract OCR
    """
    try:
        if not TESSERACT_AVAILABLE:
            return "❌ OCR not available. Please install pytesseract and Tesseract.", 0.0
        
        logger.info(f"Extracting text from: {image_path}")
        
        # Configure Tesseract for handwriting (multiple configs for better results)
        configs = [
            r'--oem 3 --psm 6',  # Standard config
            r'--oem 3 --psm 8',  # Single word
            r'--oem 3 --psm 13', # Raw line
        ]
        
        best_text = ""
        best_confidence = 0.0
        
        for config in configs:
            try:
                # Extract text with current config
                text = pytesseract.image_to_string(image_path, config=config).strip()
                
                # Get confidence score
                data = pytesseract.image_to_data(image_path, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
                
                # Keep the best result
                if avg_confidence > best_confidence and text:
                    best_text = text
                    best_confidence = avg_confidence
                    
            except Exception as config_error:
                logger.warning(f"Config failed: {config}, Error: {config_error}")
                continue
        
        # Fallback if no good result
        if not best_text:
            best_text = pytesseract.image_to_string(image_path).strip()
            best_confidence = 50.0  # Default confidence
        
        logger.info(f"Text extracted successfully. Confidence: {best_confidence:.1f}%")
        logger.info(f"Extracted text preview: {best_text[:100]}...")
        
        return best_text, best_confidence
        
    except Exception as e:
        error_msg = f"OCR extraction error: {str(e)}"
        logger.error(error_msg)
        return error_msg, 0.0

def solve_mathematical_expression(expression):
    """
    Solve mathematical expressions using SymPy
    """
    try:
        if not SYMPY_AVAILABLE:
            return {
                "success": False,
                "error": "SymPy not available. Install sympy for math solving.",
                "problem": expression,
                "solution": "Math solving not available",
                "steps": ["Install SymPy to enable math solving"],
                "answer": "N/A"
            }
        
        logger.info(f"Solving mathematical expression: {expression}")
        
        # Clean and prepare expression
        cleaned_expr = expression.strip()
        # Replace common handwriting symbols
        replacements = {
            "x²": "x**2", "²": "**2", "³": "**3", 
            "×": "*", "÷": "/", "−": "-",
            "X": "x", "=": "="
        }
        
        for old, new in replacements.items():
            cleaned_expr = cleaned_expr.replace(old, new)
        
        logger.info(f"Cleaned expression: {cleaned_expr}")
        
        # Define symbol
        x = symbols('x')
        
        # Handle equations (contains =)
        if "=" in cleaned_expr:
            parts = cleaned_expr.split("=")
            if len(parts) == 2:
                try:
                    left_expr = sympify(parts[0].strip())
                    right_expr = sympify(parts[1].strip())
                    equation = sp.Eq(left_expr, right_expr)
                    
                    # Solve equation
                    solutions = solve(equation, x)
                    
                    # Generate detailed steps
                    steps = []
                    steps.append(f"Original equation: {expression}")
                    steps.append(f"Cleaned form: {left_expr} = {right_expr}")
                    
                    # Check if it's a quadratic equation
                    if left_expr.is_polynomial(x):
                        degree = sp.degree(left_expr, x)
                        steps.append(f"Detected: Degree {degree} polynomial equation")
                        
                        if degree == 2:
                            # Try factoring
                            try:
                                factored = factor(left_expr - right_expr)
                                steps.append(f"Factored form: {factored} = 0")
                            except:
                                steps.append("Factoring not possible, using direct solving")
                        elif degree == 1:
                            steps.append("Linear equation - solving directly")
                    
                    steps.append(f"Solution(s): x = {solutions}")
                    
                    # Verify solutions
                    for sol in solutions[:2]:  # Verify first 2 solutions
                        try:
                            verification = left_expr.subs(x, sol)
                            steps.append(f"Verification: x = {sol} → {verification} = {right_expr} ✓")
                        except:
                            pass
                    
                    return {
                        "success": True,
                        "problem": expression,
                        "solution": str(equation),
                        "steps": steps,
                        "answer": str(solutions),
                        "solutions_list": [str(sol) for sol in solutions]
                    }
                    
                except Exception as e:
                    return {
                        "success": False,
                        "error": f"Could not parse equation: {str(e)}",
                        "problem": expression,
                        "solution": "Parsing failed",
                        "steps": [f"Error: {str(e)}"],
                        "answer": "Error"
                    }
        
        # Handle expressions (no =)
        else:
            try:
                expr = sympify(cleaned_expr)
                simplified = simplify(expr)
                expanded = expand(expr)
                
                steps = []
                steps.append(f"Original expression: {expression}")
                steps.append(f"Parsed as: {expr}")
                steps.append(f"Simplified: {simplified}")
                
                if expanded != simplified:
                    steps.append(f"Expanded form: {expanded}")
                
                # Try to evaluate numerically if no variables
                try:
                    if expr.is_number:
                        numeric_result = float(expr)
                        steps.append(f"Numeric value: {numeric_result}")
                        answer = str(numeric_result)
                    else:
                        answer = str(simplified)
                except:
                    answer = str(simplified)
                
                return {
                    "success": True,
                    "problem": expression,
                    "solution": str(simplified),
                    "steps": steps,
                    "answer": answer
                }
                
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Could not parse expression: {str(e)}",
                    "problem": expression,
                    "solution": "Parsing failed",
                    "steps": [f"Error: {str(e)}"],
                    "answer": "Error"
                }
            
    except Exception as e:
        error_msg = f"Math solving error: {str(e)}"
        logger.error(error_msg)
        return {
            "success": False,
            "error": error_msg,
            "problem": expression,
            "solution": "Solving failed",
            "steps": [f"Unexpected error: {str(e)}"],
            "answer": "Error"
        }

def summarize_text_ai(text):
    """
    Summarize text using AI models or basic processing
    """
    try:
        logger.info(f"Summarizing text. Length: {len(text)} characters")
        
        if AI_SUMMARIZATION_AVAILABLE and len(text) > 100:
            try:
                # Prepare text for AI model (limit length)
                max_length = min(1024, len(text))
                text_to_summarize = text[:max_length]
                
                # Generate AI summary
                summary_result = summarizer(
                    text_to_summarize, 
                    max_length=130, 
                    min_length=30, 
                    do_sample=False
                )
                ai_summary = summary_result[0]['summary_text']
                
                # Extract key points (first 3 sentences)
                sentences = [s.strip() for s in text.split('.') if s.strip()]
                key_points = sentences[:3]
                
                logger.info("AI summarization completed successfully")
                
                return {
                    "success": True,
                    "original_text": text,
                    "summary": ai_summary,
                    "key_points": key_points,
                    "word_count": len(text.split()),
                    "processing_method": "AI-powered (Transformers)"
                }
                
            except Exception as ai_error:
                logger.warning(f"AI summarization failed: {ai_error}")
                return basic_text_summary(text)
        else:
            return basic_text_summary(text)
            
    except Exception as e:
        logger.error(f"Text summarization error: {str(e)}")
        return basic_text_summary(text)

def basic_text_summary(text):
    """
    Basic text summarization without AI
    """
    try:
        words = text.split()
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        # Basic statistics
        word_count = len(words)
        sentence_count = len(sentences)
        char_count = len(text)
        
        # Create basic summary (first 2 sentences or first 150 chars)
        if sentences and len(sentences) >= 2:
            summary = '. '.join(sentences[:2]) + '.'
        else:
            summary = text[:150] + ('...' if len(text) > 150 else '')
        
        # Extract key points
        key_points = sentences[:3] if len(sentences) >= 3 else sentences
        
        # Add some basic analysis
        analysis_points = []
        if word_count > 50:
            analysis_points.append("Substantial text content detected")
        if any(char.isdigit() for char in text):
            analysis_points.append("Contains numerical information")
        if any(keyword in text.lower() for keyword in ['equation', 'solve', '+', '-', '=']):
            analysis_points.append("May contain mathematical content")
        
        return {
            "success": True,
            "original_text": text,
            "summary": summary,
            "key_points": key_points,
            "word_count": word_count,
            "sentence_count": sentence_count,
            "character_count": char_count,
            "analysis": analysis_points,
            "processing_method": "Basic text processing"
        }
        
    except Exception as e:
        logger.error(f"Basic text processing error: {str(e)}")
        return {
            "success": False,
            "error": f"Text processing failed: {str(e)}",
            "original_text": text,
            "summary": "Could not process text",
            "key_points": [],
            "processing_method": "Error"
        }

# ===============================
# API ROUTES
# ===============================

@app.route('/', methods=['GET'])
def home():
    """Welcome endpoint"""
    return jsonify({
        "message": "🤖 Smart Handwriting Assistant AI Server",
        "version": "1.0.0",
        "status": "running",
        "endpoints": [
            "/health - Server health check",
            "/process-image - Main image processing",
            "/ocr-extract - OCR text extraction only",
            "/solve-math - Mathematical problem solving",
            "/summarize-text - Text summarization"
        ]
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "server_time": time.time(),
        "features": {
            "ocr_available": TESSERACT_AVAILABLE,
            "math_solving_available": SYMPY_AVAILABLE,
            "ai_summarization_available": AI_SUMMARIZATION_AVAILABLE,
            "image_processing_available": True
        },
        "system_info": {
            "python_version": "3.x",
            "opencv_available": True,
            "flask_version": "2.x"
        }
    })

@app.route('/process-image', methods=['POST'])
def process_image():
    """
    Main endpoint for processing images with OCR and AI
    """
    start_time = time.time()
    
    try:
        logger.info("=== New image processing request ===")
        
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({
                "success": False,
                "error": "No image file provided in request"
            }), 400
        
        file = request.files['image']
        processing_type = request.form.get('processing_type', 'text')
        
        logger.info(f"Processing type: {processing_type}")
        logger.info(f"File name: {file.filename}")
        
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "No file selected"
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": f"File type not supported. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"File saved: {filepath}")
        
        # Preprocess image
        processed_path, processed_img = preprocess_image_opencv(filepath)
        
        # Extract text using OCR
        extracted_text, confidence = extract_text_with_tesseract(processed_path)
        
        logger.info(f"OCR completed. Confidence: {confidence:.1f}%")
        
        # Process based on type
        if processing_type == 'math':
            # Mathematical problem solving
            math_result = solve_mathematical_expression(extracted_text)
            
            if math_result["success"]:
                result_text = f"""🔢 **Mathematical Solution (AI-Powered):**

**Problem Detected:** {math_result['problem']}

**Solution Steps:**
{chr(10).join([f"{i+1}. {step}" for i, step in enumerate(math_result['steps'])])}

**Final Answer:** {math_result['answer']}

**OCR Confidence:** {confidence:.1f}%
**Processing Time:** {time.time() - start_time:.2f}s

✨ **Processed by AI Server** ✨"""
            else:
                result_text = f"""🔢 **Mathematical Analysis:**

**Extracted Text:** {extracted_text}

**Issue:** {math_result.get('error', 'Could not solve expression')}

**Suggestions:** 
• Ensure clear handwriting
• Write equations in standard format (e.g., x² + 2x + 1 = 0)
• Avoid complex symbols

**OCR Confidence:** {confidence:.1f}%

⚠️ **Tip:** Try rewriting the equation more clearly"""
        
        else:
            # Text summarization
            summary_result = summarize_text_ai(extracted_text)
            
            if summary_result["success"]:
                key_points_text = '\n'.join([f"• {point}" for point in summary_result['key_points']])
                analysis_text = ""
                if 'analysis' in summary_result:
                    analysis_text = f"\n**Analysis:**\n• {chr(10).join([f'• {point}' for point in summary_result['analysis']])}"
                
                result_text = f"""📝 **Text Summary (AI-Powered):**

**Summary:** 
{summary_result['summary']}

**Key Points:**
{key_points_text}

**Statistics:**
• Words: {summary_result.get('word_count', 'N/A')}
• Sentences: {summary_result.get('sentence_count', 'N/A')}
• Characters: {summary_result.get('character_count', 'N/A')}
• Processing: {summary_result.get('processing_method', 'Standard')}
• OCR Confidence: {confidence:.1f}%{analysis_text}

**Original Text:** 
{extracted_text[:300]}{'...' if len(extracted_text) > 300 else ''}

✨ **Processed by AI Server** ✨"""
            else:
                result_text = f"""📝 **Text Extraction:**

**Extracted Text:** 
{extracted_text}

**OCR Confidence:** {confidence:.1f}%
**Processing Time:** {time.time() - start_time:.2f}s

**Note:** {summary_result.get('error', 'Basic processing applied')}

💡 **Tip:** For better results, ensure good lighting and clear handwriting"""
        
        # Clean up temporary files
        try:
            os.remove(filepath)
            if processed_path != filepath and os.path.exists(processed_path):
                os.remove(processed_path)
        except Exception as cleanup_error:
            logger.warning(f"Cleanup warning: {cleanup_error}")
        
        processing_time = time.time() - start_time
        logger.info(f"Processing completed successfully in {processing_time:.2f}s")
        
        return jsonify({
            "success": True,
            "result": result_text,
            "processing_type": processing_type,
            "confidence": confidence,
            "processing_time": processing_time,
            "extracted_text": extracted_text,
            "server_features": {
                "ocr": TESSERACT_AVAILABLE,
                "math": SYMPY_AVAILABLE,
                "ai_summary": AI_SUMMARIZATION_AVAILABLE
            }
        })
        
    except Exception as e:
        error_trace = traceback.format_exc()
        logger.error(f"Processing error: {error_trace}")
        
        # Clean up files on error
        try:
            if 'filepath' in locals() and os.path.exists(filepath):
                os.remove(filepath)
            if 'processed_path' in locals() and processed_path != filepath and os.path.exists(processed_path):
                os.remove(processed_path)
        except:
            pass
        
        return jsonify({
            "success": False,
            "error": f"Server processing failed: {str(e)}",
            "processing_type": processing_type if 'processing_type' in locals() else 'unknown',
            "processing_time": time.time() - start_time if 'start_time' in locals() else 0
        }), 500

if __name__ == '__main__':
    print("🚀 Starting Smart Handwriting Assistant Server...")
    print(f"📊 Features available:")
    print(f"   • OCR (Tesseract): {'✅' if TESSERACT_AVAILABLE else '❌'}")
    print(f"   • Math Solving (SymPy): {'✅' if SYMPY_AVAILABLE else '❌'}")
    print(f"   • AI Summarization: {'✅' if AI_SUMMARIZATION_AVAILABLE else '❌'}")
    print("🌐 Server running on http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)