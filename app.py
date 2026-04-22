from flask import Flask, render_template, Response, request, jsonify
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__)

# --- AI SETUP ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    model_complexity=1, 
    min_detection_confidence=0.8, 
    min_tracking_confidence=0.8
)

session_conf = {"target": 10, "counter": 0, "stage": "EXTENDED", "feedback": "READY"}

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    return angle if angle <= 180.0 else 360 - angle

def generate_frames():
    global session_conf
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            
            # --- VISIBILITY GUARD ---
            if lm[11].visibility > 0.8 and lm[13].visibility > 0.8 and lm[15].visibility > 0.8:
                angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
                
                # Checkpoints to prevent automatic counting
                if angle > 160: # Full extension
                    session_conf["stage"] = "EXTENDED"
                    session_conf["feedback"] = "CURL UP"
                elif angle < 35 and session_conf["stage"] == "EXTENDED": # Full contraction
                    session_conf["stage"] = "CURLED"
                    session_conf["counter"] += 1
                    session_conf["feedback"] = "GOOD REP!"
            else:
                session_conf["feedback"] = "STEP BACK - ARM NOT VISIBLE"

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Drawing the HUD
        cv2.rectangle(frame, (0,0), (640, 45), (15, 15, 15), -1)
        cv2.putText(frame, f"REPS: {session_conf['counter']}/{session_conf['target']} | {session_conf['feedback']}", 
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (57, 255, 20), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# This is your new Welcome Page
@app.route('/')
def home():
    return render_template('welcome.html')

# This is your existing Setup Page (where you enter reps)
@app.route('/setup')
def setup():
    return render_template('setup.html')

@app.route('/workout', methods=['POST'])
def workout():
    session_conf.update({"target": int(request.form.get('reps', 10)), "counter": 0, "stage": "EXTENDED"})
    return render_template('workout.html')

@app.route('/video_feed')
def video_feed(): return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_status')
def get_status(): return jsonify({"finished": session_conf["counter"] >= session_conf["target"], "feedback": session_conf["feedback"]})

@app.route('/results')
def results(): return render_template('results.html', count=session_conf["counter"])

if __name__ == "__main__":
    app.run(debug=True, threaded=True)