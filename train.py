"""
train.py - teach the small brain (mask_brain.onnx) what a mask looks like.

You do NOT need this file to use the program. The brain is already trained.
Run it only if you want to train again, with these photos or your own:

    pip install -r requirements-train.txt
    git clone --depth 1 https://github.com/chandrikadeb7/Face-Mask-Detection photos
    python train.py photos/dataset

The folder must hold two folders of pictures: with_mask and without_mask.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mask_check import FACE_SIZE, FaceFinder, cut_face

ROUNDS = 40      # how many times the brain looks at every photo
BATCH = 64       # how many photos it looks at together
torch.manual_seed(7)
np.random.seed(7)


# ---------- Step 1: load the photos and cut out the faces ----------
def fingerprint(face):
    """A tiny 64-dot summary of a picture. Copies have almost the same one."""
    small = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def load_photos(folder):
    finder = FaceFinder()
    faces, answers = [], []
    for name, answer in (("without_mask", 0), ("with_mask", 1)):
        for path in sorted((Path(folder) / name).iterdir()):
            photo = cv2.imread(str(path))
            if photo is None:
                continue
            scale = 320 / max(photo.shape[:2])
            photo = cv2.resize(photo, None, fx=scale, fy=scale)
            photo = cv2.copyMakeBorder(photo, 60, 60, 60, 60, cv2.BORDER_REPLICATE)
            boxes = finder.find(photo, cut_faces=True)
            if len(boxes) == 1:          # skip group photos: we can't tell whose mask it is
                faces.append(cut_face(photo, boxes[0]))
                answers.append(answer)
    return np.stack(faces), np.array(answers)


def split_photos(faces):
    """Keep 1 photo in 5 for the exam. Copies of one photo stay on the same side,
    because an exam with questions you already saw is not a fair exam."""
    prints = np.stack([fingerprint(f) for f in faces] + [fingerprint(f[:, ::-1]) for f in faces])
    n = len(faces)
    group = np.arange(n)
    for i in range(n):
        different = (prints != prints[i]).sum(1)
        same = np.where((different[:n] <= 4) | (different[n:] <= 4))[0]
        group[np.isin(group, group[same])] = group[i]
    names = np.random.permutation(np.unique(group))
    return np.isin(group, names[: len(names) // 5])


# ---------- Step 2: build the brain ----------
def layer(a, b, step=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


def build_brain():
    return nn.Sequential(
        layer(3, 24), layer(24, 32, 2),       # sees edges and colours
        layer(32, 48), layer(48, 64, 2),      # sees small shapes
        layer(64, 96), layer(96, 128, 2),     # sees parts: nose, mouth, cloth
        layer(128, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(128, 2),                    # two scores: [no mask, mask]
    )


def to_numbers(faces):
    """Pictures (0..255) to numbers (-1..1). mask_check.py does the same."""
    return torch.tensor(faces).permute(0, 3, 1, 2).float() / 127.5 - 1


def shake(x):
    """Change the photos a little each time: tilt, move, zoom, flip, light, colour, blur.
    The brain then learns the mask itself and does not memorise the photos."""
    n = len(x)
    angle = (torch.rand(n) - 0.5) * 0.7
    zoom = 0.85 + torch.rand(n) * 0.35
    flip = (torch.rand(n) < 0.5).float() * 2 - 1
    move = (torch.rand(n, 2) - 0.5) * 0.25
    grid = torch.stack([
        torch.stack([zoom * flip * angle.cos(), -zoom * angle.sin(), move[:, 0]], 1),
        torch.stack([zoom * flip * angle.sin(), zoom * angle.cos(), move[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(grid, x.shape, align_corners=False),
                      padding_mode="border", align_corners=False)
    light = 0.45 + torch.rand(n, 1, 1, 1) * 0.95
    colour = 0.85 + torch.rand(n, 3, 1, 1) * 0.3
    x = ((x + 1) * light * colour - 1).clamp(-1, 1)
    grey = torch.rand(n) < 0.15
    x[grey] = x[grey].mean(1, keepdim=True).expand(-1, 3, -1, -1)
    soft = torch.rand(n) < 0.25
    x[soft] = F.interpolate(F.avg_pool2d(x[soft], 2), scale_factor=2, mode="bilinear")
    return x + torch.randn_like(x) * 0.03


# ---------- Step 3: study, take the exam, save ----------
def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "photos/dataset"
    print("Cutting out faces...")
    faces, answers = load_photos(folder)
    exam = split_photos(faces)
    x, y = to_numbers(faces), torch.tensor(answers)
    study_x, study_y, exam_x, exam_y = x[~exam], y[~exam], x[exam], y[exam]
    print(f"{len(study_y)} faces to study, {len(exam_y)} faces for the exam")

    brain = build_brain()
    steps = ROUNDS * (len(study_y) // BATCH)
    teacher = torch.optim.AdamW(brain.parameters(), lr=1e-3, weight_decay=0.02)
    pace = torch.optim.lr_scheduler.OneCycleLR(teacher, max_lr=4e-3, total_steps=steps)

    for r in range(ROUNDS):
        brain.train()
        order = torch.randperm(len(study_y))
        total = 0
        for b in range(len(study_y) // BATCH):
            pick = order[b * BATCH:(b + 1) * BATCH]
            loss = F.cross_entropy(brain(shake(study_x[pick])), study_y[pick], label_smoothing=0.05)
            teacher.zero_grad()
            loss.backward()
            teacher.step()
            pace.step()
            total += loss.item()
        if (r + 1) % 5 == 0:
            print(f"round {r + 1}/{ROUNDS}  mistakes score {total / (b + 1):.3f}", flush=True)

    brain.eval()
    with torch.no_grad():
        guess = brain(exam_x).argmax(1)
    print(f"\nEXAM: {(guess == exam_y).float().mean():.1%} correct on {len(exam_y)} new faces")
    print(f"  mask faces    {(guess[exam_y == 1] == 1).sum()} of {(exam_y == 1).sum()}")
    print(f"  no-mask faces {(guess[exam_y == 0] == 0).sum()} of {(exam_y == 0).sum()}")

    torch.onnx.export(brain, torch.zeros(1, 3, FACE_SIZE, FACE_SIZE), "mask_brain.onnx",
                      input_names=["face"], output_names=["scores"], dynamo=False)
    print("Saved mask_brain.onnx")
    return faces, answers, exam, guess


if __name__ == "__main__":
    main()
