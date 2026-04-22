from flask import Flask, render_template, Response, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import time

app = Flask(__name__)

# --- AI SETUP ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    model_complexity=1, 
    min_detection_confidence=0.8, 
    min_tracking_confidence=0.8
)

session_conf = {
    "target": 10, "counter": 0, "sets": 3, "current_set": 1,
    "stage": "INVALID", "feedback": "AI Coach Activated",
    "type": "curl", "is_resting": False 
}

hold_start_time = 0

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    return angle if angle <= 180.0 else 360 - angle

def generate_frames():
    global session_conf, hold_start_time
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if not session_conf["is_resting"] and results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            l_vis = (lm[11].visibility + lm[13].visibility + lm[15].visibility) / 3
            r_vis = (lm[12].visibility + lm[14].visibility + lm[16].visibility) / 3

            if l_vis > 0.7 or r_vis > 0.7:
                idx = {"s": 11, "e": 13, "w": 15, "ear": 7} if l_vis > r_vis else {"s": 12, "e": 14, "w": 16, "ear": 8}
                shoulder, elbow, wrist = [lm[idx["s"]].x, lm[idx["s"]].y], [lm[idx["e"]].x, lm[idx["e"]].y], [lm[idx["w"]].x, lm[idx["w"]].y]
                ear_y = lm[idx["ear"]].y
                angle = calculate_angle(shoulder, elbow, wrist)
                elbow_pos = (int(elbow[0] * w), int(elbow[1] * h))
                indicator_color = (0, 0, 255)

                if session_conf["type"] == "curl":
                    if angle > 160:
                        session_conf["stage"], session_conf["feedback"], indicator_color = "DOWN", "CURL UP", (0, 255, 255)
                    elif angle < 35 and session_conf["stage"] == "DOWN":
                        session_conf["stage"], session_conf["counter"], session_conf["feedback"], indicator_color = "UP", session_conf["counter"] + 1, "Nice Rep! 🔥", (0, 255, 0)

                elif session_conf["type"] == "press":
                    if 45 <= angle <= 105 and wrist[1] > ear_y:
                        if hold_start_time == 0: hold_start_time = time.time()
                        if (time.time() - hold_start_time) > 0.15:
                            session_conf["stage"], session_conf["feedback"], indicator_color = "DOWN", "READY - PRESS UP", (0, 255, 255)
                    elif angle > 140 and wrist[1] < ear_y and session_conf["stage"] == "DOWN":
                        session_conf["counter"] += 1
                        session_conf["stage"], hold_start_time, indicator_color = "UP", 0, (0, 255, 0)

                if session_conf["counter"] >= session_conf["target"]:
                    if session_conf["current_set"] < session_conf["sets"]:
                        session_conf["is_resting"], session_conf["feedback"] = True, "SET COMPLETE! RESTING..."
                    else:
                        session_conf["current_set"] = session_conf["sets"] + 1
                        session_conf["feedback"] = "ALL SETS COMPLETE!"

                cv2.circle(frame, elbow_pos, 30, indicator_color, 4)
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/action/<cmd>')
def control_action(cmd):
    if cmd == "start":
        session_conf["is_resting"], session_conf["counter"] = False, 0
        session_conf["current_set"] += 1
    return jsonify({"status": "ok"})

@app.route('/')
def home(): return render_template('welcome.html')

@app.route('/setup')
def setup(): return render_template('setup.html')

@app.route('/workout', methods=['POST'])
def workout():
    session_conf.update({
        "target": int(request.form.get('reps', 10)), 
        "sets": int(request.form.get('sets', 3)), 
        "counter": 0, "current_set": 1, "type": request.form.get('workout_type', 'curl'),
        "is_resting": False
    })
    return render_template('workout.html')

@app.route('/video_feed')
def video_feed(): return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_status')
def get_status():
    return jsonify({
        "reps": session_conf["counter"], "target": session_conf["target"],
        "set": session_conf["current_set"], "total_sets": session_conf["sets"],
        "feedback": session_conf["feedback"], "is_resting": session_conf["is_resting"],
        "finished": session_conf["current_set"] > session_conf["sets"]
    })

# --- UPDATED RESULTS ROUTE ---
@app.route('/results')
def results(): 
    # Calculate percentage for the progress circle
    # Prevent division by zero if target is somehow 0
    percent = (session_conf["counter"] / session_conf["target"]) * 100 if session_conf["target"] > 0 else 0
    
    return render_template('results.html', 
                           count=session_conf["counter"],  # Use 'counter' for actual reps
                           target=session_conf["target"],
                           sets=session_conf["sets"],
                           percent=int(percent)) # Send the calculated percentage

if __name__ == "__main__":
    app.run(debug=True, threaded=True)