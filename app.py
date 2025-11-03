from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

# Load the model once when the server starts.
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    app.logger.info("SentenceTransformer model loaded successfully.")
except Exception as e:
    app.logger.error(f"Error loading model: {e}")
    model = None

@app.route('/vectorize', methods=['POST'])
def vectorize():
    if model is None:
        return jsonify({'error': 'Model is not loaded'}), 500

    try:
        text = request.json['text']
        if not text:
            return jsonify({'error': 'No text provided'}), 400

        app.logger.info(f"Vectorizing text: {text[:50]}...")
        # .tolist() converts the vector into a standard JSON-friendly list
        vector = model.encode(text).tolist() 
        return jsonify({'vector': vector})

    except Exception as e:
        app.logger.error(f"Error during vectorization: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5001, host='0.0.0.0')
    