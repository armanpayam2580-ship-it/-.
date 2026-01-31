import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from math import degrees, atan2, sqrt
import warnings
warnings.filterwarnings('ignore')

class SnookerPoseAnalyzer:
    def __init__(self):
        # Initialize MediaPipe Pose and Hands
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Pose detection model
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Hand detection model (for bridge hand analysis)
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Define key body parts indices
        self.LANDMARKS = {
            'NOSE': 0, 'LEFT_SHOULDER': 11, 'RIGHT_SHOULDER': 12,
            'LEFT_ELBOW': 13, 'RIGHT_ELBOW': 14,
            'LEFT_WRIST': 15, 'RIGHT_WRIST': 16,
            'LEFT_HIP': 23, 'RIGHT_HIP': 24,
            'LEFT_KNEE': 25, 'RIGHT_KNEE': 26,
            'LEFT_ANKLE': 27, 'RIGHT_ANKLE': 28,
            'LEFT_HEEL': 29, 'RIGHT_HEEL': 30,
            'LEFT_FOOT_INDEX': 31, 'RIGHT_FOOT_INDEX': 32
        }
        
        # Store analysis results
        self.analysis_results = {
            'stance_score': 0,
            'stroke_score': 0,
            'head_stability_score': 0,
            'overall_score': 0,
            'feedback': [],
            'angles_data': []
        }
        
        # For head stability tracking
        self.head_positions = []
        self.max_head_movement = 0
        
    def calculate_angle(self, a, b, c):
        """Calculate angle between three points (b is the vertex)"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(degrees(radians))
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def analyze_stance(self, landmarks):
        """Analyze player's stance and posture"""
        feedback = []
        score = 100  # Start with perfect score
        
        # Get key landmarks
        left_hip = landmarks[self.LANDMARKS['LEFT_HIP']]
        right_hip = landmarks[self.LANDMARKS['RIGHT_HIP']]
        left_ankle = landmarks[self.LANDMARKS['LEFT_ANKLE']]
        right_ankle = landmarks[self.LANDMARKS['RIGHT_ANKLE']]
        left_shoulder = landmarks[self.LANDMARKS['LEFT_SHOULDER']]
        right_shoulder = landmarks[self.LANDMARKS['RIGHT_SHOULDER']]
        
        # 1. Check shoulder-hip alignment (should be parallel to ground)
        shoulder_slope = abs(left_shoulder.y - right_shoulder.y)
        hip_slope = abs(left_hip.y - right_hip.y)
        
        if shoulder_slope > 0.05:  # Threshold
            feedback.append("شانه‌های شما صاف نیستند")
            score -= 15
        
        if hip_slope > 0.05:
            feedback.append("لگن شما صاف نیست")
            score -= 10
        
        # 2. Check weight distribution (foot positions)
        left_foot = landmarks[self.LANDMARKS['LEFT_FOOT_INDEX']]
        right_foot = landmarks[self.LANDMARKS['RIGHT_FOOT_INDEX']]
        
        foot_distance = abs(left_foot.x - right_foot.x)
        if foot_distance < 0.2:  # Feet too close
            feedback.append("پاهای شما بیش از حد نزدیک هستند. برای تعادل بهتر فاصله را بیشتر کنید")
            score -= 10
        elif foot_distance > 0.4:  # Feet too far
            feedback.append("پاهای شما بیش از حد باز هستند")
            score -= 5
        
        # 3. Check knee bend (slight bend is good)
        left_knee_angle = self.calculate_angle(
            [left_hip.x, left_hip.y],
            [left_knee.x, left_knee.y],
            [left_ankle.x, left_ankle.y]
        )
        
        if left_knee_angle > 175:  # Too straight
            feedback.append("زانوی چپ شما بیش از حد صاف است. کمی آن را خم کنید")
            score -= 8
        elif left_knee_angle < 160:  # Too bent
            feedback.append("زانوی چپ شما بیش از حد خم است")
            score -= 5
        
        return max(score, 0), feedback
    
    def analyze_stroke(self, landmarks, prev_landmarks=None):
        """Analyze the snooker stroke mechanics"""
        feedback = []
        score = 100
        
        # Get elbow and wrist landmarks
        right_elbow = landmarks[self.LANDMARKS['RIGHT_ELBOW']]
        right_wrist = landmarks[self.LANDMARKS['RIGHT_WRIST']]
        right_shoulder = landmarks[self.LANDMARKS['RIGHT_SHOULDER']]
        
        # Calculate elbow angle
        elbow_angle = self.calculate_angle(
            [right_shoulder.x, right_shoulder.y],
            [right_elbow.x, right_elbow.y],
            [right_wrist.x, right_wrist.y]
        )
        
        # Store angle for analysis
        self.analysis_results['angles_data'].append({
            'elbow_angle': elbow_angle,
            'frame': len(self.analysis_results['angles_data'])
        })
        
        # Ideal elbow angle for snooker: 90-120 degrees at address
        if elbow_angle < 80:
            feedback.append("آرنج شما بیش از حد خم است. برای ضربه‌های صاف‌تر، آرنج را کمی باز کنید")
            score -= 15
        elif elbow_angle > 140:
            feedback.append("آرنج شما بیش از حد صاف است. کمی آن را خم کنید")
            score -= 10
        
        # Check for pendulum motion (if we have previous frame)
        if prev_landmarks:
            prev_wrist = prev_landmarks[self.LANDMARKS['RIGHT_WRIST']]
            prev_elbow = prev_landmarks[self.LANDMARKS['RIGHT_ELBOW']]
            
            wrist_movement = self.calculate_distance(right_wrist, prev_wrist)
            elbow_movement = self.calculate_distance(right_elbow, prev_elbow)
            
            # Wrist should move more than elbow in good pendulum motion
            if wrist_movement < elbow_movement * 1.5:
                feedback.append("حرکت شما بیشتر از شانه است نه ساعد. مانند آونگ فقط از ساعد استفاده کنید")
                score -= 20
        
        return max(score, 0), feedback
    
    def analyze_head_stability(self, landmarks):
        """Analyze head movement during stroke"""
        nose = landmarks[self.LANDMARKS['NOSE']]
        
        # Store head position
        self.head_positions.append((nose.x, nose.y))
        
        if len(self.head_positions) > 10:  # Keep last 10 positions
            self.head_positions.pop(0)
            
            # Calculate head movement variance
            positions_array = np.array(self.head_positions)
            variance = np.var(positions_array)
            
            # Convert variance to score (0-100)
            head_score = max(100 - (variance * 1000), 0)
            
            if variance > 0.0005:
                feedback = ["سر شما در حین ضربه حرکت می‌کند. سعی کنید سر را کاملاً ثابت نگه دارید"]
                return head_score, feedback
            
        return 100, []
    
    def analyze_bridge_hand(self, hand_landmarks):
        """Analyze the bridge hand (hand on the table)"""
        feedback = []
        score = 100
        
        if not hand_landmarks:
            return score, feedback
        
        # Get key points of the hand
        wrist = hand_landmarks.landmark[0]
        mcp_joints = hand_landmarks.landmark[1:5]  # Knuckles
        
        # Check if hand is flat (good for open bridge)
        # Calculate variance in Y-coordinate of knuckles
        y_values = [joint.y for joint in mcp_joints]
        y_variance = np.var(y_values)
        
        if y_variance > 0.001:
            feedback.append("دست تکیه‌گاه (بریج) شما کاملاً صاف نیست")
            score -= 15
        
        # Check wrist height relative to table
        avg_knuckle_height = np.mean([joint.y for joint in mcp_joints])
        if wrist.y < avg_knuckle_height - 0.05:
            feedback.append("مچ دست شما بیش از حد بالا است. سعی کنید دست کاملاً روی میز قرار گیرد")
            score -= 10
        
        return max(score, 0), feedback
    
    def process_frame(self, frame, prev_landmarks=None):
        """Process a single frame for pose analysis"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        # Process with MediaPipe Pose
        pose_results = self.pose.process(rgb_frame)
        
        # Process with MediaPipe Hands (for bridge analysis)
        hand_results = self.hands.process(rgb_frame)
        
        # Enable writing for drawing
        rgb_frame.flags.writeable = True
        output_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        
        current_feedback = []
        frame_scores = {'stance': 0, 'stroke': 0, 'head': 0}
        
        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark
            
            # Draw pose landmarks
            self.mp_drawing.draw_landmarks(
                output_frame,
                pose_results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
            
            # Analyze different aspects
            stance_score, stance_feedback = self.analyze_stance(landmarks)
            stroke_score, stroke_feedback = self.analyze_stroke(landmarks, prev_landmarks)
            head_score, head_feedback = self.analyze_head_stability(landmarks)
            
            frame_scores = {
                'stance': stance_score,
                'stroke': stroke_score,
                'head': head_score
            }
            
            current_feedback = stance_feedback + stroke_feedback + head_feedback
            
            # Update overall results
            self.analysis_results['stance_score'] = stance_score
            self.analysis_results['stroke_score'] = stroke_score
            self.analysis_results['head_stability_score'] = head_score
            self.analysis_results['feedback'].extend(current_feedback)
            
            # Draw angles on frame
            # Draw elbow angle
            right_shoulder = landmarks[self.LANDMARKS['RIGHT_SHOULDER']]
            right_elbow = landmarks[self.LANDMARKS['RIGHT_ELBOW']]
            right_wrist = landmarks[self.LANDMARKS['RIGHT_WRIST']]
            
            elbow_angle = self.calculate_angle(
                [right_shoulder.x, right_shoulder.y],
                [right_elbow.x, right_elbow.y],
                [right_wrist.x, right_wrist.y]
            )
            
            # Convert normalized coordinates to pixel coordinates
            h, w, _ = output_frame.shape
            elbow_x, elbow_y = int(right_elbow.x * w), int(right_elbow.y * h)
            
            cv2.putText(output_frame, f"Elbow: {elbow_angle:.1f}°", 
                       (elbow_x - 50, elbow_y - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Analyze bridge hand if detected
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(
                        output_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    bridge_score, bridge_feedback = self.analyze_bridge_hand(hand_landmarks)
                    current_feedback.extend(bridge_feedback)
            
            # Display real-time feedback
            y_offset = 30
            for i, fb in enumerate(current_feedback[:3]):  # Show max 3 feedback items
                cv2.putText(output_frame, fb, (10, y_offset + i*25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return output_frame, frame_scores, current_feedback, landmarks if pose_results.pose_landmarks else None
    
    def generate_final_report(self):
        """Generate a comprehensive analysis report"""
        if not self.analysis_results['angles_data']:
            return "داده کافی برای تحلیل جمع‌آوری نشده است."
        
        # Calculate overall score
        stance = self.analysis_results['stance_score']
        stroke = self.analysis_results['stroke_score']
        head = self.analysis_results['head_stability_score']
        
        overall_score = (stance * 0.3 + stroke * 0.4 + head * 0.3)
        self.analysis_results['overall_score'] = overall_score
        
        # Analyze elbow angles over time
        angles_df = pd.DataFrame(self.analysis_results['angles_data'])
        
        report = f"""
        ====== گزارش تحلیل تکنیک اسنوکر ======
        
        🎯 امتیاز کلی: {overall_score:.1f}/100
        
        📊 جزئیات امتیازها:
        - وضعیت ایستادن (Stance): {stance:.1f}/100
        - مکانیک ضربه (Stroke): {stroke:.1f}/100
        - ثبات سر (Head Stability): {head:.1f}/100
        
        🔍 تحلیل زاویه آرنج:
        - میانگین زاویه آرنج: {angles_df['elbow_angle'].mean():.1f} درجه
        - تغییرپذیری زاویه: {angles_df['elbow_angle'].std():.1f} درجه
        
        💡 توصیه‌های کلیدی:
        """
        
        # Add specific feedback
        unique_feedback = list(set(self.analysis_results['feedback']))
        for i, fb in enumerate(unique_feedback[:5], 1):  # Top 5 unique feedback
            report += f"{i}. {fb}\n"
        
        # Add overall assessment
        if overall_score >= 80:
            report += "\n✅ وضعیت عالی! تکنیک شما بسیار خوب است."
        elif overall_score >= 60:
            report += "\n⚠️ وضعیت قابل قبول. نیاز به بهبود در برخی بخش‌ها دارید."
        else:
            report += "\n❌ نیاز به تمرین بیشتر دارید. روی اصول اولیه تمرکز کنید."
        
        # Add talent prediction
        if overall_score >= 85:
            report += "\n\n🌟 استعداد بالا: پتانسیل تبدیل شدن به بازیکن سطح متوسط-بالا را دارید."
        elif overall_score >= 70:
            report += "\n\n✨ استعداد متوسط: با تمرین منظم می‌توانید پیشرفت خوبی داشته باشید."
        else:
            report += "\n\n📚 نیاز به آموزش اصولی: پیشنهاد می‌شود با یک مربی کار کنید."
        
        return report
    
    def analyze_video_file(self, video_path, output_path='output_analysis.mp4'):
        """Analyze a video file and save results"""
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        prev_landmarks = None
        frame_count = 0
        
        print("در حال تحلیل ویدئو...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, scores, feedback, landmarks = self.process_frame(frame, prev_landmarks)
            prev_landmarks = landmarks
            
            # Display scores on frame
            cv2.putText(processed_frame, f"Stance: {scores['stance']:.0f}", (width-150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(processed_frame, f"Stroke: {scores['stroke']:.0f}", (width-150, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(processed_frame, f"Head: {scores['head']:.0f}", (width-150, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            out.write(processed_frame)
            frame_count += 1
            
            # Show progress
            if frame_count % 30 == 0:
                print(f"پردازش {frame_count} فریم...")
        
        cap.release()
        out.release()
        
        print("تحلیل ویدئو کامل شد!")
        
        # Generate and save report
        report = self.generate_final_report()
        print(report)
        
        # Save report to file
        with open('snooker_analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        return report

# ====== اجرای برنامه اصلی ======
if __name__ == "__main__":
    # گزینه ۱: تحلیل ویدئو از فایل
    analyzer = SnookerPoseAnalyzer()
    
    # اگر ویدئو دارید
    # report = analyzer.analyze_video_file('snooker_shot.mp4')
    
    # گزینه ۲: تحلیل از وب‌کم زنده
    print("🎱 سیستم استعدادیابی اسنوکر - نسخه دمو")
    print("دستورات:")
    print("  SPACE: ثبت ضربه و تحلیل")
    print("  ESC: خروج")
    
    cap = cv2.VideoCapture(0)
    analyzer = SnookerPoseAnalyzer()
    is_recording = False
    recording_frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror the frame for better user experience
        frame = cv2.flip(frame, 1)
        
        if is_recording:
            # Process frame in recording mode
            processed_frame, scores, feedback, _ = analyzer.process_frame(frame)
            
            # Add recording indicator
            cv2.putText(processed_frame, "RECORDING...", (frame.shape[1]//2-100, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            recording_frames.append(frame.copy())
        else:
            # Just display without processing (faster)
            processed_frame = frame
        
        # Display instructions
        cv2.putText(processed_frame, "SPACE: Start/Stop Recording | ESC: Exit", 
                   (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Snooker Talent Analyzer', processed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            if not is_recording:
                # Start recording
                is_recording = True
                recording_frames = []
                analyzer = SnookerPoseAnalyzer()  # Reset analyzer
                print("ضربه‌زنی را شروع کنید...")
            else:
                # Stop recording and analyze
                is_recording = False
                print("در حال تحلیل ضربه...")
                
                if recording_frames:
                    # Save recording as temporary video
                    height, width, _ = recording_frames[0].shape
                    temp_video = cv2.VideoWriter('temp_recording.mp4', 
                                                cv2.VideoWriter_fourcc(*'mp4v'), 
                                                30, (width, height))
                    
                    for f in recording_frames:
                        temp_video.write(f)
                    temp_video.release()
                    
                    # Analyze the recording
                    report = analyzer.analyze_video_file('temp_recording.mp4', 'analyzed_shot.mp4')
                    print("\n" + "="*50)
                    print("نتیجه تحلیل:")
                    print(report)
                    print("="*50)
                    print("\nویدئوی تحلیل‌شده در فایل 'analyzed_shot.mp4' ذخیره شد.")
                    print("گزارش کامل در 'snooker_analysis_report.txt' ذخیره شد.")
                
                recording_frames = []
    
    cap.release()
    cv2.destroyAllWindows()