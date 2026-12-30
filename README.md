# Mask Check

A face mask detector that looks through the camera and tells you who is wearing a mask.
Made by **Mohammed Foysal** ([@jowddin](https://github.com/jowddin)).

- **Green arc:** mask on
- **Red arc:** no mask
- **Yellow arc:** not sure

The arc around the face is longer when the program is more sure. The panel on the right counts each person **one time**, and shows how many people out of 100 wear a mask.

Everything stays on your device. No picture is sent anywhere.

## Try it now

**[Open Mask Check in your browser](https://jowddin.github.io/mask-check/)**. It works on a phone or a computer. Press **Start camera**, or check a photo.

## How to run the Python program

You need [Python](https://www.python.org/downloads/) 3.10 or newer and a camera.

1. Download this project (green **Code** button, then **Download ZIP**) and unzip it.
2. Open a terminal in the folder and install two libraries:
   ```
   pip install -r requirements.txt
   ```
3. Start it:
   ```
   python mask_check.py
   ```

To check one photo: `python mask_check.py photo.jpg`

| Key | What it does |
| --- | --- |
| S | save a picture of the screen |
| R | set the counters to zero |
| Q | quit |

## How it works

1. **Find:** a small ready-made model (YuNet) finds the faces.
2. **Check:** a small neural network looks at each face, 64 x 64 dots, and gives the chance of a mask.
3. **Count:** the program remembers each person for a moment, so nobody is counted again in every picture.
4. **Draw:** the program draws the arcs and the panel.

The Python program uses OpenCV. The web page does the same steps in JavaScript with ONNX Runtime Web.

The mask network was trained for this project with `train.py`, using 2,932 faces. On 727 other faces that it had never seen, it was right **99.2%** of the time (721 of 727). Real cameras are harder than photos, so expect some mistakes.

## What it can't do well

- A hand in front of the mouth can look like a mask.
- Unusual masks (gas masks, masks with a face printed on them) can confuse it.
- A person who leaves for more than 1.5 seconds and comes back is counted again.
- It does not know if the mask is a good one, so please don't use it for medical safety.

## Files

| File | What it is |
| --- | --- |
| `index.html` | the web page version |
| `mask_check.py` | the Python program |
| `train.py` | how the mask network was trained (you don't need to run it) |
| `mask_brain.onnx` | the trained mask network |
| `face_finder.onnx` | the face finder |
| `face_finder_fast.onnx` | the same face finder, faster, for video on the web page |

## Thanks

- Training photos: [chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection)
- Face finder: [YuNet by Shiqi Yu](https://github.com/ShiqiYu/libfacedetection.train) (BSD 3-Clause license)
- Built with help from Claude
