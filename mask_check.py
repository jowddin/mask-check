"""
MASK CHECK - a simple face mask detector.
Made by Mohammed Foysal (github.com/jowddin)

    python mask_check.py              use the camera
    python mask_check.py photo.jpg    check one photo

Keys:  S = save a picture    R = set the counters to zero    Q = quit

How it works, for every camera picture:
    1. FIND   the faces             (face_finder.onnx)
    2. CHECK  each face for a mask  (mask_brain.onnx, trained by train.py)
    3. COUNT  each person one time
    4. DRAW   the result
Everything stays on this computer. No picture is sent anywhere.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
FACE_SIZE = 64            # the brain looks at faces of 64 x 64 dots
SURE = 0.75               # below this the program says "Not sure"

# Colours are (blue, green, red) in OpenCV
MINT = (178, 224, 92)
CORAL = (96, 110, 255)
AMBER = (80, 190, 250)
INK = (38, 26, 20)
PAPER = (240, 244, 246)
GREY = (170, 158, 150)
FONT = cv2.FONT_HERSHEY_DUPLEX


# ---------- 1. FIND the faces ----------
class FaceFinder:
    def __init__(self):
        self.net = cv2.FaceDetectorYN.create(str(HERE / "face_finder.onnx"), "", (320, 320), 0.7)

    def find(self, picture, cut_faces=False):
        """Return a list of boxes: (x, y, width, height).
        cut_faces=True also keeps faces that are cut by the edge of the picture."""
        scale = min(1, 640 / max(picture.shape[:2]))       # a smaller picture is faster
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.net.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.net.detect(small)
        if faces is None:
            return []
        boxes = [tuple(int(v / scale) for v in face[:4]) for face in faces]
        return [box for box in boxes if cut_faces or fully_visible(box, picture)]


def fully_visible(box, picture):
    """A face that is cut by the edge of the picture can't be checked fairly."""
    x, y, w, h = box
    tall, wide = picture.shape[:2]
    return x > 0 and y > 0 and x + w < wide and y + h < tall


def cut_face(picture, box):
    """Cut a square around the face and make it 64 x 64."""
    x, y, w, h = box
    side = int(max(w, h) * 1.15)
    square = cv2.getRectSubPix(picture, (side, side), (x + w / 2, y + h / 2))
    return cv2.resize(square, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)


# ---------- 2. CHECK for a mask ----------
class MaskBrain:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(HERE / "mask_brain.onnx"))

    def check(self, face):
        """Return the chance of a mask, from 0.0 (no mask) to 1.0 (mask)."""
        numbers = face.astype(np.float32) / 127.5 - 1
        self.net.setInput(numbers.transpose(2, 0, 1)[None])
        no_mask, mask = self.net.forward()[0]
        return float(1 / (1 + np.exp(no_mask - mask)))


# ---------- 3. COUNT each person one time ----------
class Person:
    def __init__(self, box, chance):
        self.box, self.chance = box, chance
        self.seen = 1                # in how many pictures we saw this person
        self.last_time = time.time()
        self.counted_as = None       # "mask" or "no mask", after we count them

    @property
    def answer(self):
        if self.chance >= SURE:
            return "mask"
        if self.chance <= 1 - SURE:
            return "no mask"
        return "not sure"


class Counter:
    """Remembers who is in front of the camera, so nobody is counted twice."""

    def __init__(self):
        self.people = []
        self.total = {"mask": 0, "no mask": 0}

    def update(self, boxes, chances):
        now = time.time()
        self.people = [p for p in self.people if now - p.last_time < 1.5]   # forget who left
        free = list(self.people)
        visible = []
        for box, chance in zip(boxes, chances):
            person = min(free, key=lambda p: distance(p.box, box), default=None)
            if person and distance(person.box, box) < box[2]:
                free.remove(person)
                person.box, person.last_time = box, now
                person.chance = 0.75 * person.chance + 0.25 * chance        # smooth, no flicker
                person.seen += 1
            else:
                person = Person(box, chance)
                self.people.append(person)
            self.count(person)
            visible.append(person)
        return visible

    def count(self, person):
        # Wait for 10 pictures, then count. If they put a mask on later, move them over.
        if person.seen < 10 or person.answer in ("not sure", person.counted_as):
            return
        if person.counted_as:
            self.total[person.counted_as] -= 1
        self.total[person.answer] += 1
        person.counted_as = person.answer


def distance(a, b):
    return np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


# ---------- 4. DRAW the result ----------
LOOK = {"mask": (MINT, "Mask on"), "no mask": (CORAL, "No mask"), "not sure": (AMBER, "Not sure")}


def write(picture, text, x, y, size, colour, middle=False):
    if middle:
        x -= cv2.getTextSize(text, FONT, size, 1)[0][0] // 2
    cv2.putText(picture, text, (int(x), int(y)), FONT, size, colour, 1, cv2.LINE_AA)


def draw_person(picture, person):
    """An arc around the face. The arc is longer when the program is more sure."""
    x, y, w, h = person.box
    colour, words = LOOK[person.answer]
    sure = max(person.chance, 1 - person.chance)
    centre = (x + w // 2, y + h // 2)
    size = (int(w * 0.78), int(h * 0.72))
    u = max(0.5, min(1.2, w / 170))                        # small face, small text
    cv2.ellipse(picture, centre, size, 0, 0, 360, PAPER, 1, cv2.LINE_AA)
    cv2.ellipse(picture, centre, size, 0, -90, -90 + 360 * sure, colour, max(2, int(5 * u)), cv2.LINE_AA)

    text = f"{words}  {sure:.0%}"
    tw = cv2.getTextSize(text, FONT, 0.6 * u, 1)[0][0]
    pill_w, pill_h = tw + int(28 * u), int(30 * u)
    px = max(0, min(centre[0] - pill_w // 2, picture.shape[1] - pill_w))
    py = max(0, min(centre[1] + size[1] - pill_h // 2, picture.shape[0] - pill_h))
    r = pill_h // 2
    cv2.line(picture, (px + r, py + r), (px + pill_w - r, py + r), colour, pill_h, cv2.LINE_AA)
    write(picture, text, px + int(14 * u), py + pill_h * 0.69, 0.6 * u, INK)


def draw_panel(height, people, total):
    """The dark panel on the right side."""
    panel = np.full((height, 260, 3), INK, np.uint8)
    write(panel, "MASK CHECK", 24, 46, 0.8, PAPER)
    write(panel, "by Mohammed Foysal", 24, 70, 0.45, GREY)

    answers = [p.answer for p in people]
    if not people:
        colour, line = GREY, "Show your full face"
    elif "no mask" in answers:
        colour, line = CORAL, "Please wear a mask"
    elif "not sure" in answers:
        colour, line = AMBER, "Look at the camera"
    else:
        colour, line = MINT, "Thank you!"
    cv2.rectangle(panel, (0, 96), (6, 136), colour, -1)
    write(panel, line, 24, 122, 0.6, colour)

    # A ring that shows how many of the counted people wear a mask
    everyone = total["mask"] + total["no mask"]
    centre = (130, 238)
    cv2.circle(panel, centre, 66, (62, 48, 40), 12, cv2.LINE_AA)
    if everyone:
        share = total["mask"] / everyone
        cv2.ellipse(panel, centre, (66, 66), -90, 0, 360, CORAL, 12, cv2.LINE_AA)
        if share:
            cv2.ellipse(panel, centre, (66, 66), -90, 0, 360 * share, MINT, 12, cv2.LINE_AA)
        write(panel, f"{share:.0%}", 130, 246, 0.9, PAPER, middle=True)
        write(panel, "with mask", 130, 268, 0.42, GREY, middle=True)
    else:
        write(panel, "0 people", 130, 244, 0.5, GREY, middle=True)

    write(panel, str(total["mask"]), 72, 358, 1.1, MINT, middle=True)
    write(panel, "Mask", 72, 382, 0.45, GREY, middle=True)
    write(panel, str(total["no mask"]), 188, 358, 1.1, CORAL, middle=True)
    write(panel, "No mask", 188, 382, 0.45, GREY, middle=True)
    write(panel, "S save   R reset   Q quit", 130, height - 22, 0.42, GREY, middle=True)
    return panel


def draw_screen(picture, people, total):
    scale = 540 / picture.shape[0]                         # every screen is 540 high
    screen = cv2.resize(picture, None, fx=scale, fy=scale)
    for person in people:
        shown = Person(tuple(int(v * scale) for v in person.box), person.chance)
        draw_person(screen, shown)
    return np.hstack([screen, draw_panel(screen.shape[0], people, total)])


# ---------- Run the program ----------
def check_photo(path, finder, brain):
    """Check one photo and return the finished screen."""
    picture = cv2.imread(str(path))
    if picture is None:
        sys.exit(f"I can't open this photo: {path}")
    people = [Person(box, brain.check(cut_face(picture, box))) for box in finder.find(picture)]
    total = {"mask": 0, "no mask": 0}
    for person in people:
        if person.answer in total:
            total[person.answer] += 1
        print(f"{LOOK[person.answer][1]}  (chance of a mask: {person.chance:.0%})")
    if not people:
        print("I found no face in this photo.")
    return draw_screen(picture, people, total)


def save(screen):
    name = time.strftime("mask-check-%Y%m%d-%H%M%S.png")
    cv2.imwrite(name, screen)
    print("Saved", name)


def run_camera(finder, brain):
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("I can't open the camera. Close other apps that use it (Zoom, Meet) and try again.")
    counter = Counter()
    while True:
        ok, picture = camera.read()
        if not ok:
            print("The camera stopped.")
            break
        picture = cv2.flip(picture, 1)                     # like a mirror
        boxes = finder.find(picture)
        chances = [brain.check(cut_face(picture, box)) for box in boxes]
        people = counter.update(boxes, chances)
        screen = draw_screen(picture, people, counter.total)
        cv2.imshow("Mask Check", screen)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            save(screen)
        if key == ord("r"):
            counter = Counter()
    camera.release()
    cv2.destroyAllWindows()


def main():
    finder, brain = FaceFinder(), MaskBrain()
    if len(sys.argv) > 1:
        screen = check_photo(sys.argv[1], finder, brain)
        cv2.imshow("Mask Check", screen)
        if cv2.waitKey(0) & 0xFF == ord("s"):
            save(screen)
    else:
        run_camera(finder, brain)


if __name__ == "__main__":
    main()
