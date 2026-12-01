import tkinter as tk
from tkinter import ttk, messagebox
import threading
from threading import Thread
from pathlib import Path
import time
import os
import tempfile
import pygame
from sarvamai import SarvamAI
import base64
import cv2
import mediapipe as mp
import numpy as np
import joblib
from PIL import Image, ImageTk
from googletrans import Translator

client = SarvamAI(
    api_subscription_key=os.environ["SARVAM_API_KEY"]
)

speech_lock = threading.Lock()


# ---------------- CONFIGURATION ----------------
WORD_LABELS = {
    "HELLO",
    "THANK_YOU",
    "YES",
    "NO",
    "VERY GOOD",
    "BAD"
}

BASE_DIR = Path(__file__).resolve().parent
CAMERA_INDEX = 0      # Change to 2 if your DroidCam uses camera index 2
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
STABLE_DURATION = 0.8  # Gesture must remain stable for 0.8 seconds
TRANSLATION_DELAY_MS = 1500

MODEL_PATH = BASE_DIR / "model.pkl"
LABELS_PATH = BASE_DIR / "labels.pkl"


WORD_CONFIDENCE_THRESHOLD = 0.85
# ---------------- LOAD MODEL ----------------

try:
    model = joblib.load(MODEL_PATH)
    labels = joblib.load(LABELS_PATH)
   
except Exception as exc:
    raise RuntimeError(
        "Could not load model.pkl or labels.pkl. Keep both files in the "
        "same folder as desktop_app_fixed.py. Original error: " + str(exc)
    ) from exc

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def get_label(prediction):
    """Convert a numeric model prediction to its label when necessary."""
    if isinstance(prediction, (int, np.integer)):
        index = int(prediction)
        if isinstance(labels, (list, tuple, np.ndarray)):
            if 0 <= index < len(labels):
                return str(labels[index])
    return str(prediction)


def extract_features(results):
    """Extract 126 values: normalized left-hand landmarks, then right-hand landmarks."""
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)

    if results.multi_hand_landmarks:
        handedness_list = results.multi_handedness or []

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_name = ""
            if i < len(handedness_list):
                hand_name = (
                    handedness_list[i].classification[0].label.lower()
                )

            values = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )

            # Preserve the normalization currently working for your model.
            values -= values.min(axis=0)
            values = values.flatten()

            if hand_name == "left":
                target = left_hand
            elif hand_name == "right":
                target = right_hand
            else:
                target = left_hand if not np.any(left_hand) else right_hand

            target[:] = values

    features = np.concatenate([left_hand, right_hand])
    assert features.shape == (126,)
    return features


# ---------------- APPLICATION ----------------

class SignToTextApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign-to-Text | Desktop Application")
        self.root.geometry("1100x720")
        self.root.minsize(900, 620)

        self.cap = None
        self.running = False
        self.sentence = ""
        self.hindi_text = ""
        self.translation_job = None
        self.translation_version = 0

        self.current_stable = None
        self.stable_start = 0.0
        self.last_appended = None

        self.current_stable_word = None
        self.word_stable_start = 0.0
        self.last_word_appended = None

        

        self.last_prediction = "No gesture"
        self.confidence = 0.0
        self.photo = None

        self.build_ui()

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.7,
        )

        self.root.protocol("WM_DELETE_WINDOW", self.close_app)

    def build_ui(self):
        title = ttk.Label(
            self.root,
            text="SIGN-TO-TEXT RECOGNITION",
            font=("Arial", 20, "bold"),
        )
        title.pack(pady=12)

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        camera_frame = ttk.LabelFrame(main, text="Live Webcam", padding=10)
        camera_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.video_label = ttk.Label(
            camera_frame,
            text="Click Start Camera to begin",
            anchor="center",
        )
        self.video_label.pack(fill="both", expand=True)

        self.prediction_label = ttk.Label(
            camera_frame,
            text="Prediction: No gesture",
            font=("Arial", 13, "bold"),
        )
        self.prediction_label.pack(pady=8)

        self.confidence_label = ttk.Label(camera_frame, text="Confidence: --")
        self.confidence_label.pack()

        output_frame = ttk.LabelFrame(main, text="Recognized Text", padding=12)
        output_frame.pack(side="right", fill="both", expand=True)

        ttk.Label(output_frame, text="English / Recognized Sentence").pack(anchor="w")

        self.text_box = tk.Text(
            output_frame, height=8, width=35, font=("Arial", 15), wrap="word"
        )
        self.text_box.pack(fill="both", expand=True, pady=(5, 10))

        buttons = ttk.Frame(output_frame)
        buttons.pack(fill="x", pady=5)

        ttk.Button(buttons, text="SPACE", command=self.insert_space).pack(
            side="left", expand=True, fill="x", padx=2
        )
        ttk.Button(buttons, text="DELETE", command=self.delete_character).pack(
            side="left", expand=True, fill="x", padx=2
        )
        ttk.Button(buttons, text="Clear", command=self.clear_text).pack(
            side="left", expand=True, fill="x", padx=2
        )

        ttk.Button(
            output_frame,
            text="Translate to Hindi Now",
            command=self.translate_text,
        ).pack(fill="x", pady=(10, 5))

        ttk.Button(
            output_frame,
            text="🔊 Speak English",
            command=self.speak_english
        ).pack(fill="x", pady=5)

        ttk.Button(
            output_frame,
            text="🔊 Speak Hindi",
            command=self.speak_hindi
        ).pack(fill="x", pady=5)


        ttk.Label(
            output_frame, text="Hindi Translation", font=("Arial", 12, "bold")
        ).pack(anchor="w", pady=(8, 2))

        self.hindi_box = tk.Text(
            output_frame, height=5, font=("Arial", 14), wrap="word"
        )
        self.hindi_box.pack(fill="both", expand=True)

        self.status_label = ttk.Label(
            self.root, text="Status: Camera stopped", anchor="w"
        )
        self.status_label.pack(fill="x", padx=15, pady=8)

        controls = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        controls.pack(fill="x")

        self.start_button = ttk.Button(
            controls, text="Start Camera", command=self.start_camera
        )
        self.start_button.pack(side="left", padx=5)

        self.stop_button = ttk.Button(
            controls, text="Stop Camera", command=self.stop_camera, state="disabled"
        )
        self.stop_button.pack(side="left", padx=5)

    # ---------------- CAMERA ----------------

    def start_camera(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            messagebox.showerror(
                "Camera Error",
                f"Could not open camera index {CAMERA_INDEX}. "
                "Close other camera apps or try another index.",
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        self.running = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.status_label.config(text="Status: Camera running")
        self.update_frame()

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.video_label.config(image="", text="Camera stopped")
        self.photo = None
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.status_label.config(text="Status: Camera stopped")
        self.current_stable = None
        self.last_appended = None

    
    def update_frame(self):
        if not self.running or self.cap is None:
            return

        success, frame = self.cap.read()

        if not success:
            self.status_label.config(text="Status: Failed to read camera")
            self.root.after(30, self.update_frame)
            return

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Convert frame for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        overlay_text = None
        overlay_position = (20, 40)

        if results.multi_hand_landmarks:

            # Draw hand landmarks
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            # Extract features for both hands
            features = extract_features(results)
            input_features = features.reshape(1, -1)

            # Predict using ONE model
            prediction = model.predict(input_features)[0]
            gesture = str(prediction)

            # Get confidence
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_features)[0]
                self.confidence = float(np.max(probabilities))
            else:
                self.confidence = 0.0

            self.last_prediction = gesture

            # Find hand position for displaying word
            all_x = []
            all_y = []

            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    h, w, _ = frame.shape
                    all_x.append(int(landmark.x * w))
                    all_y.append(int(landmark.y * h))

            x_min = min(all_x)
            y_min = min(all_y)

            # WORD DETECTION
            # WORD DETECTION
            # WORD DETECTION
            # WORD DETECTION
            if gesture in WORD_LABELS:

                overlay_text = gesture

                overlay_position = (
                    max(10, x_min),
                    max(35, y_min - 20)
                )

                self.current_stable = None
                self.last_appended = None

                self.process_stable_word(gesture)

            # ALPHABET DETECTION
            else:

                # Reset word stability
                self.current_stable_word = None
                self.last_word_appended = None

                self.process_stable_gesture(gesture)

            # Update prediction label
            self.prediction_label.config(
                text=f"Prediction: {gesture}"
            )

            self.confidence_label.config(
                text=f"Confidence: {self.confidence * 100:.2f}%"
            )

            # Draw word on camera
            if overlay_text:

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1
                thickness = 2

                text_size = cv2.getTextSize(
                    overlay_text,
                    font,
                    font_scale,
                    thickness
                )[0]

                text_x, text_y = overlay_position

                # Background rectangle
                cv2.rectangle(
                    frame,
                    (text_x - 5, text_y - text_size[1] - 10),
                    (text_x + text_size[0] + 10, text_y + 10),
                    (0, 0, 0),
                    -1
                )

                # Green text
                cv2.putText(
                    frame,
                    overlay_text,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (0, 255, 0),
                    thickness
                )

        else:
            # No hand detected
            self.current_stable = None
            self.last_appended = None
            self.last_prediction = None
            self.confidence = 0.0

            self.prediction_label.config(
                text="Prediction: None"
            )

            self.confidence_label.config(
                text="Confidence: 0%"
            )

        # Convert frame for Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)

        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        # Continue camera loop
        self.root.after(15, self.update_frame)

    # ---------------- STABLE GESTURES ----------------
    

    def process_stable_word(self, word):
        now = time.time()

        if word != self.current_stable_word:
            self.current_stable_word = word
            self.word_stable_start = now
            self.last_word_appended = None
            return

        if now - self.word_stable_start < STABLE_DURATION:
            return

        if self.last_word_appended == word:
            return

        self.last_word_appended = word

    def process_stable_gesture(self, gesture):
        now = time.time()
        if gesture != self.current_stable:
            self.current_stable = gesture
            self.stable_start = now
            self.last_appended = None
            return

        if now - self.stable_start < STABLE_DURATION:
            return

        # Append only once while a gesture is continuously held.
        if self.last_appended == gesture:
            return

        self.last_appended = gesture
        self.apply_gesture(gesture)

    def apply_gesture(self, gesture):
        gesture = gesture.strip().upper()
        if gesture == "SPACE":
            self.insert_space()
        elif gesture == "DELETE":
            self.delete_character()
        else:
            self.sentence += gesture
            self.refresh_text()

    # ---------------- TEXT CONTROLS ----------------

    
    
    def refresh_text(self):
        self.text_box.delete("1.0", tk.END)
        self.text_box.insert("1.0", self.sentence)

        # Cancel previous scheduled translation
        if self.translation_job is not None:
            try:
                self.root.after_cancel(self.translation_job)
            except tk.TclError:
                pass

            self.translation_job = None

        text = self.sentence.strip()
        self.translation_version += 1

        if not text:
            self.hindi_text = ""
            self.hindi_box.delete("1.0", tk.END)
            self.status_label.config(text="Status: Waiting for text")
            return

        # Automatically translate after 3 seconds of inactivity
        self.status_label.config(
            text="Status: Waiting for more signs..."
        )

        current_version = self.translation_version

        self.translation_job = self.root.after(
            TRANSLATION_DELAY_MS,
            lambda t=text, v=current_version:
                self.start_auto_translation(t, v)
        )



    def insert_space(self):
        self.sentence += " "
        self.refresh_text()

    def delete_character(self):
        self.sentence = self.sentence[:-1]
        self.refresh_text()

    def clear_text(self):
        self.sentence = ""
        self.hindi_text = ""
        self.refresh_text()

    # ---------------- HINDI TRANSLATION ----------------
    
    def translation_worker(self, text, version):
        try:
            translator = Translator()

            result = translator.translate(
                text,
                src="auto",
                dest="hi"
            )

            translated = result.text

            if not translated:
                raise ValueError("Translation returned empty text.")

            self.root.after(
                0,
                lambda: self.show_translation(
                    translated, text, version
                )
            )

        except Exception as error:
            error_message = str(error)

            try:
                self.root.after(
                    0,
                    lambda: self.translation_failed(
                        error_message, text, version
                    )
                )
            except tk.TclError:
                pass

    def start_auto_translation(self, text, version=None):
        self.translation_job = None

        if not text or text != self.sentence.strip():
            return

        if version is not None and version != self.translation_version:
            return

        self.status_label.config(
            text="Status: Translating to Hindi..."
        )

        Thread(
            target=self.translation_worker,
            args=(text, version),
            daemon=True
        ).start()

    def translate_text(self):
        """Manual retry button; automatic translation also runs after text changes."""
        text = self.sentence.strip()
        if not text:
            messagebox.showinfo("Translation", "Recognize some text first.")
            return
        self.translation_version += 1
        self.start_auto_translation(text, self.translation_version)

    

    def show_translation(self, translated_text, source_text, version):
        if source_text != self.sentence.strip():
            return
        if version is not None and version != self.translation_version:
            return

        self.hindi_text = translated_text
        self.hindi_box.delete("1.0", tk.END)
        self.hindi_box.insert("1.0", translated_text)
        self.status_label.config(text="Status: Hindi translation updated")

    def translation_failed(self, error_message, source_text, version):
        if source_text != self.sentence.strip():
            return
        if version is not None and version != self.translation_version:
            return

        self.status_label.config(
            text="Status: Translation failed; check internet connection"
        )
        print("Hindi translation error:", error_message)


   
    
    def speak_text(self, text, language):

        text = text.strip()

        if not text:
            messagebox.showinfo("Speech", "No text available.")
            return

        def run_speech():

            audio_path = None

            with speech_lock:
                try:
                    response = client.text_to_speech.convert_stream(
                        text=text,
                        language_code=language,
                        speaker="shubh_enhi_ads",
                        model="bulbul:v4-flash",
                        pace=1,
                        speech_sample_rate=24000,
                        output_audio_codec="mp3"
                    )

                    with tempfile.NamedTemporaryFile(
                        suffix=".mp3",
                        delete=False
                    ) as temp:

                        audio_path = temp.name

                        for chunk in response:
                            temp.write(chunk)

                    pygame.mixer.init()
                    pygame.mixer.music.load(audio_path)
                    pygame.mixer.music.play()

                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)

                except Exception as e:

                    print("TTS Error:", e)
                    error_message = str(e)

                    self.root.after(
                        0,
                        lambda msg=error_message:
                        messagebox.showerror("Speech Error", msg)
                    )

                finally:

                    if pygame.mixer.get_init():
                        pygame.mixer.music.stop()
                        pygame.mixer.quit()

                    if audio_path and os.path.exists(audio_path):
                        os.remove(audio_path)

        Thread(target=run_speech, daemon=True).start()


    def speak_english(self):
        text = self.text_box.get("1.0", "end-1c")
        self.speak_text(text, "en-IN")


    def speak_hindi(self):
        text = self.hindi_box.get("1.0", "end-1c")
        self.speak_text(text, "hi-IN")
    


    # ---------------- CLEANUP ----------------

    def close_app(self):
        self.running = False
        if self.translation_job is not None:
            try:
                self.root.after_cancel(self.translation_job)
            except tk.TclError:
                pass

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.hands.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignToTextApp(root)
    root.mainloop()
