from flask import Flask, Response
from picamera2 import Picamera2
import cv2, time

app = Flask(__name__)
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}

))
picam2.start(); time.sleep(0.3)

def gen():
    while True:
        frame_bgr = picam2.capture_array()
        ok, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buf.tobytes() + b'\r\n')

@app.route('/stream.mjpg')
def stream():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')  
def index():
    return '<h3>PiCam stream</h3><img src="/stream.mjpg" />'

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8081, threaded=True)