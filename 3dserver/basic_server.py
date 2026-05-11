import os
from flask import Flask, render_template, send_from_directory, jsonify
from werkzeug.utils import secure_filename

# --- Configuration ---
# Use an absolute path for safety when serving files
MODEL_3D_DIR = os.path.abspath("./3d_models") 
os.makedirs(MODEL_3D_DIR, exist_ok=True)

# --- Flask App ---
# We use the 'templates' folder implicitly
app = Flask(__name__)

@app.route("/")
def index():
    """Serves the isolated 3D viewer HTML file."""
    # Ensure you've saved the HTML file in the 'templates' directory
    return render_template("3d_test_viewer.html")

@app.route("/3d/<filename>")
def serve_3d(filename):
    """
    Serves GLB files with the correct MIME type.
    This is essential for Three.js to load the model properly.
    """
    safe_name = secure_filename(filename) 
    
    # Check if the file is a GLB file to apply the MIME type
    mimetype = 'model/gltf-binary' if safe_name.lower().endswith('.glb') else None
    
    try:
        # Use send_from_directory to safely serve the file from the absolute path
        return send_from_directory(
            directory=MODEL_3D_DIR, 
            path=safe_name, 
            mimetype=mimetype, 
            as_attachment=False
        )
    except FileNotFoundError:
        # Handle case where the file is requested but doesn't exist
        return jsonify({"error": f"3D model file not found: {safe_name}"}), 404

# --- Run Server ---
if __name__ == "__main__":
    print(f"Serving models from: {MODEL_3D_DIR}")
    print("Go to http://127.0.0.1:5000/ to view the 3D model.")
    app.run(debug=True, port=5000)