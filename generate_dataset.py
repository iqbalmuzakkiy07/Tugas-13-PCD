"""
generate_dataset.py
Membuat dataset citra sintetis 5 kelas bentuk geometri:
  circle, square, triangle, star, hexagon
Setiap kelas: 60 sampel (50 train + 10 test buffer)
Ukuran gambar: 64x64 px, grayscale + warna
"""

import numpy as np
import os
import random
from PIL import Image, ImageDraw
import math

CLASSES = ['circle', 'square', 'triangle', 'star', 'hexagon']
N_SAMPLES = 60
IMG_SIZE = 64
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = 'dataset'

def add_noise(img_array, noise_level=15):
    noise = np.random.randint(-noise_level, noise_level, img_array.shape, dtype=np.int16)
    noisy = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy

def random_color():
    return tuple(np.random.randint(60, 220, 3).tolist())

def random_bg():
    v = np.random.randint(220, 256)
    return (v, v, v)

def draw_circle(draw, cx, cy, r, color):
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=color, outline=(0,0,0), width=2)

def draw_square(draw, cx, cy, r, color):
    angle = random.uniform(0, 45)
    pts = []
    for i in range(4):
        a = math.radians(45 + 90*i + angle)
        pts.append((cx + r*math.cos(a), cy + r*math.sin(a)))
    draw.polygon(pts, fill=color, outline=(0,0,0))

def draw_triangle(draw, cx, cy, r, color):
    angle = random.uniform(0, 30)
    pts = []
    for i in range(3):
        a = math.radians(-90 + 120*i + angle)
        pts.append((cx + r*math.cos(a), cy + r*math.sin(a)))
    draw.polygon(pts, fill=color, outline=(0,0,0))

def draw_star(draw, cx, cy, r, color):
    angle = random.uniform(0, 36)
    pts = []
    for i in range(10):
        ri = r if i % 2 == 0 else r * 0.45
        a = math.radians(-90 + 36*i + angle)
        pts.append((cx + ri*math.cos(a), cy + ri*math.sin(a)))
    draw.polygon(pts, fill=color, outline=(0,0,0))

def draw_hexagon(draw, cx, cy, r, color):
    angle = random.uniform(0, 30)
    pts = []
    for i in range(6):
        a = math.radians(angle + 60*i)
        pts.append((cx + r*math.cos(a), cy + r*math.sin(a)))
    draw.polygon(pts, fill=color, outline=(0,0,0))

DRAW_FUNCS = {
    'circle':   draw_circle,
    'square':   draw_square,
    'triangle': draw_triangle,
    'star':     draw_star,
    'hexagon':  draw_hexagon,
}

count = 0
for cls in CLASSES:
    out_dir = os.path.join(BASE_DIR, cls)
    os.makedirs(out_dir, exist_ok=True)
    draw_fn = DRAW_FUNCS[cls]
    for i in range(N_SAMPLES):
        # Random parameters
        bg_color = random_bg()
        fg_color = random_color()
        img = Image.new('RGB', (IMG_SIZE, IMG_SIZE), bg_color)
        draw = ImageDraw.Draw(img)
        
        cx = np.random.randint(IMG_SIZE//4, 3*IMG_SIZE//4)
        cy = np.random.randint(IMG_SIZE//4, 3*IMG_SIZE//4)
        r  = np.random.randint(10, 22)
        
        draw_fn(draw, cx, cy, r, fg_color)
        
        # Add noise
        arr = np.array(img)
        arr = add_noise(arr, noise_level=10)
        img = Image.fromarray(arr)
        
        # Save
        fname = os.path.join(out_dir, f'{cls}_{i:03d}.png')
        img.save(fname)
        count += 1

print(f"Dataset selesai dibuat: {count} gambar")
print(f"Lokasi: {BASE_DIR}")
for cls in CLASSES:
    n = len(os.listdir(os.path.join(BASE_DIR, cls)))
    print(f"  {cls}: {n} gambar")
