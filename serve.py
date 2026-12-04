# ================================================================
# DermaVision — Frontend static server
# ================================================================
#
# Run:
#   python serve.py
# ================================================================

import http.server
import socketserver
import socket
import os

PORT = 5500
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    lan_ip = get_lan_ip()

    print("=" * 65)
    print(" DermaVision frontend server")
    print("=" * 65)
    print(f" Local       : http://127.0.0.1:{PORT}")
    print(f" LAN (share) : http://{lan_ip}:{PORT}")
    print("=" * 65)
    print(" Make sure api.py is running in another terminal.")
    print("=" * 65)

    with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")