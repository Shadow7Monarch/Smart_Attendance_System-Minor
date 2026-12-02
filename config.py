"""Central configuration. Values come from the environment, with defaults that
work out of the box on a laptop with no MySQL server installed."""
import os
from pathlib import Path

# Quiet TensorFlow's C++ logs before it is ever imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
DB_DIR = DATA_DIR / "db"

for _d in (DATA_DIR, FACES_DIR, DB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# MySQL when DATABASE_URL is set, e.g.
#   mysql+pymysql://root:pass@localhost:3306/smart_attendance
# SQLite otherwise, so the project runs before MySQL is provisioned.
DATABASE_URL = os.getenv(
    "DATABASE_URL", f"sqlite:///{(DB_DIR / 'attendance.db').as_posix()}"
)

SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")

# --- Recognition -----------------------------------------------------------
FACE_SIZE = 160                  # FaceNet input, pixels
MIN_DETECTION_CONFIDENCE = 0.90  # MTCNN box confidence floor
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.70"))  # cosine similarity
MIN_FACE_PIXELS = 60             # ignore faces smaller than this (width)
BLUR_THRESHOLD = 45.0            # variance of Laplacian; below this = too blurry

# A face at the edge of the frame has its crop clamped to the frame bounds and
# then stretched to FACE_SIZE, which distorts the geometry FaceNet relies on
# and yields an embedding unrelated to the person. Reject a detection that
# loses more than this fraction of its intended crop to the frame edge.
MAX_EDGE_CLIP = 0.08

# --- Enrolment -------------------------------------------------------------
ENROL_TARGET_IMAGES = 25         # synopsis: 20-30 images per student
ENROL_MIN_IMAGES = 20

# --- Liveness (eye aspect ratio) ------------------------------------------
EAR_THRESHOLD = float(os.getenv("EAR_THRESHOLD", "0.21"))
LIVENESS_WINDOW_SECONDS = 5.0    # blink must occur within this window

# A blink is a dip below EAR_THRESHOLD that recovers. The bounds are in
# seconds, not frames: MTCNN and FaceNet run far slower than Face Mesh, so a
# frame-count rule silently becomes unsatisfiable whenever the pipeline slows
# down. A human blink is roughly 100-400 ms.
BLINK_MIN_SECONDS = 0.08         # shorter dips are landmark jitter
BLINK_MIN_SAMPLES = 2            # ...unless at least this many samples dipped
BLINK_MAX_SECONDS = 0.8          # longer means eyes held shut, not a blink

# A brief dip also counts when it is deep: at 20 fps a fast blink can occupy a
# single frame, and requiring two samples threw away real blinks. Jitter
# grazes just under the threshold, whereas a closing eye falls well past it.
# Both tests must pass, so the depth level is always stricter than the
# threshold itself -- against a high open baseline the relative test alone
# would admit every sub-threshold sample and disable the guard.
# Expressed as a margin below the threshold, not a fraction of it: a fraction
# can demand a deeper dip than the threshold itself, which rejected genuine
# shallow blinks. The margin only excludes samples grazing the boundary, and
# the relative test below does the substantive work.
BLINK_DEEP_MARGIN_ABS = 0.010    # EAR units below EAR_THRESHOLD
BLINK_DEPTH_FRACTION = 0.6       # of the measured open-eye baseline

# Detection and identification are expensive; the eye aspect ratio is cheap.
# Face Mesh runs on every frame while MTCNN runs at most this often, so blinks
# are sampled fast enough to catch regardless of detection cost.
DETECT_INTERVAL_SECONDS = 0.75

# --- Guarding against one person enrolled as another ----------------------
# A new enrolment is refused if the face is at least this similar to another
# enrolled student (the same person under two roll numbers). Two different
# people typically score 0.2-0.5. Raise it only for identical twins.
DUPLICATE_FACE_THRESHOLD = float(os.getenv("DUPLICATE_FACE_THRESHOLD", str(MATCH_THRESHOLD)))
# Re-capturing a student who already has a face on file must look like the
# same person; below this the new face is refused until the old one is reset.
SAME_FACE_THRESHOLD = float(os.getenv("SAME_FACE_THRESHOLD", "0.55"))
# In a live session, if the best two students are both above MATCH_THRESHOLD
# and closer than this, nobody is marked (the face is ambiguous).
AMBIGUOUS_MATCH_MARGIN = 0.05

# --- Live camera performance ------------------------------------------------
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "960"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "540"))
# MTCNN runs on a copy of the frame shrunk by this factor (faces are still
# cropped from the full-resolution frame, so recognition quality is unchanged).
# 0.5 is about 3-4x faster; use 1.0 if faces far from the camera are missed.
DETECT_SCALE = float(os.getenv("DETECT_SCALE", "0.5"))
# Highest frame rate sent to the browser.
STREAM_MAX_FPS = 30

# --- Attendance session rules ---------------------------------------------
LATE_CUTOFF_MINUTES = int(os.getenv("LATE_CUTOFF_MINUTES", "10"))
TRACK_TTL_SECONDS = 30.0         # re-process a face only after this idle gap
DEFAULTER_THRESHOLD = float(os.getenv("DEFAULTER_THRESHOLD", "75.0"))
