import http.server
import socketserver
import os

# Configuration
PORT = 8000
DIRECTORY = r"C:\Users\HP\Downloads\Glutevia"

# Change to the directory containing index.html and static folder
os.chdir(DIRECTORY)

# Set up the HTTP server
Handler = http.server.SimpleHTTPRequestHandler
httpd = socketserver.TCPServer(("", PORT), Handler)

print(f"🚀 Serving frontend at http://localhost:{PORT}")
print(f"📁 Serving from directory: {DIRECTORY}")
print("Press Ctrl+C to stop the server")

# Start the server
try:
    httpd.serve_forever()
except KeyboardInterrupt:
    print("\n🛑 Server stopped")
    httpd.server_close()