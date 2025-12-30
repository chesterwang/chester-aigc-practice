import http.server
import socketserver
import json
import os
import glob
from pathlib import Path
from urllib.parse import urlparse, parse_qs


class ClusteringVisualizationHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # Set the directory to the script's directory to ensure proper file resolution
        script_dir = os.path.dirname(os.path.abspath(__file__))
        super().__init__(*args, directory=script_dir, **kwargs)

    def do_GET(self):
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == '/':
            # Serve the visualization HTML page
            self.serve_file('visualization.html', 'text/html')
        elif parsed_path.path == '/latest-results':
            # Return the latest clustering results
            self.serve_latest_results()
        elif parsed_path.path.startswith('/data/'):
            # Serve files from the data directory
            self.serve_data_file(parsed_path.path)
        else:
            # Serve other static files
            super().do_GET()

    def serve_file(self, filename, content_type):
        try:
            with open(filename, 'rb') as file:
                content = file.read()
            
            self.send_response(200)
            self.send_header('Content-type', content_type)
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404, f'File {filename} not found')

    def serve_latest_results(self):
        try:
            # Find the most recent clustering results file in the data directory
            data_files = glob.glob('data/clustering_results_*.json')
            
            if not data_files:
                self.send_error(404, 'No clustering results found')
                return
            
            # Find the most recent file based on timestamp in filename
            latest_file = max(data_files, key=lambda x: int(os.path.basename(x).split('_')[2].split('.')[0]))
            
            with open(latest_file, 'r', encoding='utf-8') as file:
                content = file.read()
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(content.encode('utf-8'))
        except Exception as e:
            # Log the error for debugging
            print(f"Error reading clustering results: {e}")
            self.send_error(500, f'Error reading clustering results: {str(e)}')

    def serve_data_file(self, path):
        # Remove the leading slash to get the actual file path
        file_path = path[1:]  # Remove the leading '/'
        
        if os.path.exists(file_path) and file_path.startswith('data/'):
            with open(file_path, 'rb') as file:
                content = file.read()
            
            # Determine content type based on file extension
            if file_path.endswith('.json'):
                content_type = 'application/json'
            else:
                content_type = 'application/octet-stream'
            
            self.send_response(200)
            self.send_header('Content-type', content_type)
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404, f'File {file_path} not found')


def start_server(port=8000):
    """
    Start the HTTP server to serve the clustering visualization
    """
    handler = ClusteringVisualizationHandler
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"Starting server at http://localhost:{port}")
        print("Serving clustering visualization...")
        print("Press Ctrl+C to stop the server")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
            return


def run_server(port=8000):
    """
    Function to run the server, used by main.py
    """
    start_server(port)


if __name__ == "__main__":
    start_server(port=9292)