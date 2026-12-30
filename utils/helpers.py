import uuid
import http
from pathlib import Path
import shutil
from collections import deque, defaultdict
import time
import os
import subprocess
import urllib
import json
import struct
from datetime import datetime
import cv2
import numpy as np
import selfnotify
BASE_DIR = Path(__file__).parent.parent / "data"
from tinygrad import Tensor, TinyJit

def send_notif(session_token: str, text=None, body_text=None, host="https://clearcam.org", img=None):
    if os.path.exists("notify_keys"): selfnotify.send(f"Clearcam: {text}", body_text if body_text is not None else "Open to view")
    if not session_token and host == "https://clearcam.org": return
    https = host.startswith("https://")
    if host.startswith("http"): host = host[host.index("//")+2:] # remove https:// / http:
    endpoint = "/send" #/test
    boundary = f"Boundary-{uuid.uuid4()}"
    content_type = f"multipart/form-data; boundary={boundary}"
    lines = []
    if session_token is not None:
      lines.extend([
        f"--{boundary}",
        'Content-Disposition: form-data; name="session_token"',
        "",
        session_token,
      ])
    if text is not None:
      lines.extend([
        f"--{boundary}",
        'Content-Disposition: form-data; name="text"',
        "",
        text,
      ])
    if body_text is not None:
      lines.extend([
        f"--{boundary}",
        'Content-Disposition: form-data; name="body_text"',
        "",
        body_text,
      ])
    lines.append("")

    body = "\r\n".join(lines).encode("utf-8")
    if img is not None and host != "clearcam.org":
      with open(img, "rb") as f: img_data = f.read()
      body += (f"--{boundary}\r\n"f'Content-Disposition: form-data; name="img"; filename="{os.path.basename(img)}"\r\n'f"Content-Type: image/jpeg\r\n\r\n").encode() + img_data + b"\r\n"
    body += f"--{boundary}--\r\n".encode("utf-8")

    conn = http.client.HTTPSConnection(host) if https else  http.client.HTTPConnection(host)
    headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
    try:
        conn.request("POST", endpoint, body, headers)
        response = conn.getresponse()
        print(f"Status: {response.status} {response.reason}")
        print(response.read().decode())
    except Exception as e:
        print(f"Error sending session token: {e}")
    finally:
        conn.close()


def draw_bounding_boxes(orig_img_path, predictions, class_labels):
  color_dict = {
      label: tuple((((i+1) * 50) % 256, ((i+1) * 100) % 256, ((i+1) * 150) % 256))
      for i, label in enumerate(class_labels)
  }
  font = cv2.FONT_HERSHEY_SIMPLEX

  def is_bright_color(color):
    r, g, b = color
    brightness = (r * 299 + g * 587 + b * 114) / 1000
    return brightness > 127

  orig_img = (
      cv2.imread(orig_img_path)
      if not isinstance(orig_img_path, np.ndarray)
      else cv2.imdecode(orig_img_path, 1)
  )
  if orig_img is None:
    raise ValueError(f"Failed to load image from {orig_img_path!r}")

  height, width, _ = orig_img.shape
  box_thickness = int((height + width) / 400)
  font_scale = (height + width) / 2500
  object_count = defaultdict(int)
  
  for pred in predictions:
    if len(pred) != 7:
        continue
    x1, y1, x2, y2, conf, class_id, track_id = pred
    if conf == 0:
        continue

    x1, y1, x2, y2, class_id, track_id = map(int, (x1, y1, x2, y2, class_id, track_id))
    color = color_dict[class_labels[class_id]]

    cv2.rectangle(orig_img, (x1, y1), (x2, y2), color, box_thickness)

    label = f"{class_labels[class_id]} {track_id}"
    text_size, _ = cv2.getTextSize(label, font, font_scale, 1)
    label_y, bg_y = (
        (y1 - 4, y1 - text_size[1] - 4)
        if y1 - text_size[1] - 4 > 0
        else (y1 + text_size[1], y1)
    )

    cv2.rectangle(
        orig_img,
        (x1, bg_y),
        (x1 + text_size[0], bg_y + text_size[1]),
        color,
        -1,
    )

    font_color = (0, 0, 0) if is_bright_color(color) else (255, 255, 255)
    cv2.putText(
        orig_img,
        label,
        (x1, label_y),
        font,
        font_scale,
        font_color,
        1,
        cv2.LINE_AA,
    )

    object_count[class_labels[class_id]] += 1
  return orig_img

def resize(img, new_size):
  img = img.permute(2,0,1)
  img = Tensor.interpolate(img, size=(new_size[1], new_size[0]), mode='linear', align_corners=False)
  img = img.permute(1, 2, 0)
  return img

def export_clip(stream_dir, output_path: Path, live=False, length=5, end=0, start=None):
  segments = sorted(stream_dir.glob("*.m4s"), key=os.path.getmtime)
  if not segments:
    raise FileNotFoundError(f"No .m4s segments found in {stream_dir}")
  recent_segments = deque()
  first_segment_time = os.path.getmtime(segments[0])
  if start is not None:
    cutoff = first_segment_time + start
    end_time = cutoff + length
  else:
    cutoff = time.time() - length
    end_time = time.time() - end
  recent_raw = [f for f in segments if cutoff <= os.path.getmtime(f) <= end_time]
  recent_segments.extend(recent_raw)
  if live and recent_segments and recent_segments[-1] == segments[-1]: recent_segments.pop()
  output_path.parent.mkdir(parents=True, exist_ok=True)
  ffmpeg_path = find_ffmpeg()
  init_path = stream_dir / "init.mp4"
  combined_path = stream_dir / ".export_combined.mp4"

  try:
    with open(combined_path, "wb") as out:
      with open(init_path, "rb") as f: out.write(f.read())
      for segment in recent_segments:
        with open(segment, "rb") as f: out.write(f.read())
    crf = 32
    while True:
      command = [
        ffmpeg_path,
        "-y",
        "-i", str(combined_path),
        *(["-vf", "scale=-2:240,fps=24,format=yuv420p"] if live else []),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryslow",
        "-crf", str(crf),
        "-an",
        str(output_path)
      ]
      subprocess.run(command, check=True)
      if output_path.stat().st_size < 9*1024*1024 or crf >= 51: break
      crf = min(crf + 5, 51)

  finally:
    if combined_path.exists(): combined_path.unlink()

def export_and_upload(cam_name, thumbnail, userID, key, start=None, end=0, length=20):
    os.makedirs(BASE_DIR / "cameras" / cam_name / "event_clips", exist_ok=True)
    now = datetime.now()
    timestamp = now.strftime('%Y-%m-%d_%H-%M-%S')
    mp4_filename = BASE_DIR / "cameras" / f"{cam_name}/event_clips/{timestamp}.mp4"
    temp_output = BASE_DIR / "cameras" / f"{cam_name}/event_clips/{timestamp}_temp.mp4"
    export_clip(BASE_DIR / "cameras" / f"{cam_name}/streams/{now.strftime('%Y-%m-%d')}", Path(mp4_filename), length=length, start=start, end=end)
    ffmpeg_path = find_ffmpeg()
    subprocess.run([ffmpeg_path, '-i', mp4_filename, '-i', str(thumbnail), '-map', '0', '-map', '1', '-c', 'copy', '-disposition:v:1', 'attached_pic', '-y', temp_output], check=True)
    os.replace(temp_output, mp4_filename)
    encrypt_file(Path(mp4_filename), Path(f"""{mp4_filename}.aes"""), key)
    upload_file(Path(f"{mp4_filename}.aes"), userID)
    os.unlink(mp4_filename)

def jit_infer(fn, *x, jit_cache):
  shapes = tuple(xi.shape if hasattr(xi, "shape") else xi for xi in x)
  if shapes not in jit_cache:
    @TinyJit
    def compiled(*x): return fn(*x)
    jit_cache[shapes] = compiled
  return jit_cache[shapes](*x)

def find_ffmpeg():
    ffmpeg_path = shutil.which('ffmpeg')
    if ffmpeg_path:
        return ffmpeg_path
    common_paths = [
        '/opt/homebrew/bin/ffmpeg',
        '/usr/local/bin/ffmpeg',
        '/usr/bin/ffmpeg'
    ]
    for path in common_paths:
        if os.path.exists(path):
            return path
    return 'ffmpeg'

def upload_file(file_path: Path, session_token: str):
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return False

    try:
        with open(file_path, 'rb') as f:
            file_data = f.read()
        file_name = file_path.name
        file_size = len(file_data)
    except Exception as e:
        print(f"Error reading file: {e}")
        return False

    try:
        params = {
            "filename": file_name,
            "session_token": session_token,
            "size": str(file_size)
        }
        query_string = urllib.parse.urlencode(params)
        url = f"https://clearcam.org/upload?{query_string}"
        
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as response:
            if response.status != 200:
                print(f"Failed to get upload URL: {response.status}")
                return False
            response_data = json.loads(response.read().decode('utf-8'))
            presigned_url = response_data.get("url")
            if not presigned_url:
                print("Invalid response - missing upload URL")
                return False
    except Exception as e:
        print(f"Error getting upload URL: {e}")
        return False
    success = False
    for attempt in range(10):
        conn = None
        try:
            url_parts = urllib.parse.urlparse(presigned_url)
            if url_parts.scheme == 'https':
                conn = http.client.HTTPSConnection(url_parts.netloc)
            else:
                conn = http.client.HTTPConnection(url_parts.netloc)
            
            headers = {
                "Content-Type": "application/octet-stream",
                "Content-Length": str(file_size)
            }
            request_target = f"{url_parts.path}?{url_parts.query}" if url_parts.query else url_parts.path
            conn.request("PUT", request_target, body=file_data, headers=headers)
            upload_response = conn.getresponse()
            
            if 200 <= upload_response.status < 300:
                print(f"File uploaded successfully on attempt {attempt + 1}")
                success = True
                break
            else:
                print(f"Upload failed with status {upload_response.status} on attempt {attempt + 1}")
        except Exception as e:
            print(f"Upload error on attempt {attempt + 1}: {e}")
        finally:
            if conn is not None:
                conn.close()
        if attempt < 3: time.sleep(10 * attempt)

    try:
        file_path.unlink()
        print(f"Deleted file: {file_path}")
    except Exception as e:
        print(f"Failed to delete file: {e}")
    return success

from utils import aes
MAGIC_NUMBER = 0x4D41474943
HEADER_SIZE = 8
AES_BLOCK_SIZE = 16
AES_KEY_SIZE = 32

def prepare_key(key: str) -> bytes:
    key_bytes = key.encode('utf-8')[:AES_KEY_SIZE]
    return key_bytes.ljust(AES_KEY_SIZE, b'\0')

def pkcs7_pad(data: bytes, block_size: int) -> bytes:
    pad_len = block_size - (len(data) % block_size)
    return data + bytes([pad_len] * pad_len)

def encrypt_cbc(data: bytes, key: bytes, iv: bytes) -> bytes:
    aes_cipher = aes.AES(key)
    encrypted = bytearray()
    prev_block = iv

    for i in range(0, len(data), AES_BLOCK_SIZE):
        block = data[i:i + AES_BLOCK_SIZE]
        xored = bytes([b ^ p for b, p in zip(block, prev_block)])
        encrypted_block = bytes(aes_cipher.encrypt(xored))
        encrypted += encrypted_block
        prev_block = encrypted_block
    return bytes(encrypted)

def encrypt_file(input_path: Path, output_path: Path, key: str):
    try:
        key_bytes = prepare_key(key)
        iv = os.urandom(AES_BLOCK_SIZE)

        with open(input_path, 'rb') as f:
            plaintext = f.read()
        data = struct.pack('<Q', MAGIC_NUMBER) + plaintext
        padded = pkcs7_pad(data, AES_BLOCK_SIZE)

        ciphertext = encrypt_cbc(padded, key_bytes, iv)

        with open(output_path, 'wb') as f:
            f.write(iv + ciphertext)

        return True

    except Exception as e:
        print(f"ENCRYPTION FAILED: {e}")
        return False

class Seq():
  def __init__(self, size=0):
    super().__init__()
    self.list = [None] * size
  def __len__(self): return len(self.list)
  def __setitem__(self, key, value): self.list[key] = value
  def __getitem__(self, idx): return self.list[idx]
  def __call__(self, x):
    for y in self.list: x = y(x)
    return x