import os
import pickle
from tinygrad import nn, Tensor, TinyJit
from tinygrad.helpers import fetch
from tinygrad.dtype import dtypes
import numpy as np
import cv2
from models.blazeface import BlazeFace
from models.adaface import ADAFACE
from models.paddle import PaddleOCR
from tinygrad.nn.state import safe_load, load_state_dict
from utils.clip_tokenizer import SimpleTokenizer
import math
from clearcam import event_img_info
from difflib import SequenceMatcher

class Blank: pass

class OpenCLIP:
  def __init__(self, base_path="data/cameras"):
    self.base_path = base_path
    self.tokenizer = SimpleTokenizer()
    self.text_projection = Tensor.empty(768, 768)
    self.positional_embedding_text = Tensor.empty(77, 768)
    self.token_embedding = nn.Embedding(49408, 768)

    self.ln_final = nn.LayerNorm(768, eps=1e-5, elementwise_affine=True)
    self.attn_mask = Tensor.ones(77, 77).tril().cast(dtypes.bool).where(0.0, -math.inf).cast(dtypes.float)
    self.resblocks = []
    
    for _ in range(12):
      resblock = Blank()
      resblock.ln_1 = nn.LayerNorm(768, 1e-5, elementwise_affine=True)
      resblock.ln_2 = nn.LayerNorm(768, 1e-5, elementwise_affine=True)
      resblock.attn_out_proj_weight = Tensor.empty(768, 768)
      resblock.attn_out_proj_bias = Tensor.empty(768)
      resblock.mlp_c_fc = nn.Linear(768, 3072)
      resblock.mlp_c_proj = nn.Linear(3072, 768)
      resblock.in_proj_weight = Tensor.empty(2304, 768)
      resblock.in_proj_bias = Tensor.empty(2304)        
      self.resblocks.append(resblock)


    self.visual_conv1 = nn.Conv2d(3, 1024, (14, 14), (14, 14), (0, 0), (1, 1), 1, bias=False)
    self.class_embedding = Tensor.empty(1024)
    self.positional_embedding = Tensor.empty(257, 1024)

    self.ln_pre = nn.LayerNorm(1024)
    self.ln_post = nn.LayerNorm(1024)
    self.proj = Tensor.empty(1024, 768)

    self.resblocks_img = []
    for _ in range(24):
      resblock = Blank()
      resblock.ln_1 = nn.LayerNorm(1024, 1e-05, elementwise_affine=True)
      resblock.ln_2 = nn.LayerNorm(1024, 1e-05, elementwise_affine=True)
      resblock.in_proj_weight = Tensor.empty(3072, 1024)
      resblock.in_proj_bias = Tensor.empty(3072)
      resblock.out_proj_weight = Tensor.empty(1024, 1024)
      resblock.out_proj_bias = Tensor.empty(1024)
      resblock.mlp_c_fc = nn.Linear(1024, 4096)
      resblock.mlp_c_proj = nn.Linear(4096, 1024)
      self.resblocks_img.append(resblock)

    state_dict = safe_load(fetch("https://huggingface.co/roryclear/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/main/CLIP-ViT-L-14-laion2B-s32B-b82K.safetensors"))
    load_state_dict(self, state_dict)

  @TinyJit
  def __call__(self, x):
    if len(x.shape) == 3:x = x.unsqueeze(0)
    x = self.visual_conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    cls_emb = self.class_embedding
    cls_emb = cls_emb.unsqueeze(0).expand(x.shape[0], -1, -1)
    x = Tensor.cat(cls_emb, x, dim=1)
    x = x + self.positional_embedding
    x = self.ln_pre(x)
    # https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/modules/activation.py#L1252
    for i in range(len(self.resblocks_img)):
      x_ln1 = self.resblocks_img[i].ln_1(x)
      B, L, D = x_ln1.shape
      H = 16 #block.attn.num_heads
      d_head = D // H
      qkv = x_ln1 @ self.resblocks_img[i].in_proj_weight.T + self.resblocks_img[i].in_proj_bias           
      q, k, v = qkv.split(D, dim=-1)
      def shape(x): return x.view(B, L, H, d_head).transpose(1, 2)
      q = shape(q)
      k = shape(k)
      v = shape(v)
      scale = 1.0 / (d_head ** 0.5)
      attn_scores = q.matmul(k.transpose(-2, -1)) * scale
      attn_probs = Tensor.softmax(attn_scores)
      context = attn_probs.matmul(v)
      context = context.transpose(1, 2).contiguous().view(B, L, D)
      attn_out = context @ self.resblocks_img[i].out_proj_weight.T + self.resblocks_img[i].out_proj_bias      
      attn_scaled = attn_out
      x = x + attn_scaled
      x_ln2 = self.resblocks_img[i].ln_2(x)
      ff = self.resblocks_img[i].mlp_c_fc(x_ln2)
      ff = ff.gelu()
      ff = self.resblocks_img[i].mlp_c_proj(ff)
      x = x + ff

    x = self.ln_post(x)
    image_embeds = x[:, 0, :]
    embeddings = image_embeds @ self.proj
    embeddings = embeddings / (embeddings.pow(2).sum(axis=-1, keepdim=True).sqrt() + 1e-8)
    return embeddings

  def _encode_text(self, query, realize=False):
    tokens = [49406]
    tokens += self.tokenizer.encode(query)
    tokens.append(49407)
    if len(tokens) < 77: tokens += [0] * (77 - len(tokens))
    tokens = Tensor([tokens])
    text_emb = encode_text(self, tokens)
    if realize: return text_emb.numpy()
    return text_emb

  def preprocess(self, img):
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = np.transpose(img, (2, 0, 1))
    return Tensor(img)

@TinyJit
def encode_text(model, text):
  x = text
  x = model.token_embedding(x)
  x = x + model.positional_embedding_text
  
  for i in range(len(model.resblocks)):
    residual = x
    x = model.resblocks[i].ln_1(x)
    
    B, L, D = x.shape
    H = 12 #resblock.attn.num_heads
    d_head = D // H

    qkv = x.matmul(model.resblocks[i].in_proj_weight.T) + model.resblocks[i].in_proj_bias
    q, k, v = qkv.split(D, dim=-1)
    q = q.view(B, L, H, d_head).transpose(1, 2)
    k = k.view(B, L, H, d_head).transpose(1, 2)
    v = v.view(B, L, H, d_head).transpose(1, 2)

    scale = 1.0 / (d_head ** 0.5)
    attn_scores = q.matmul(k.transpose(-2, -1)) * scale  # (B,H,L,L)
    bool_mask = model.attn_mask < 0
    attn_scores = attn_scores.masked_fill(bool_mask, float("-inf"))
    attn_probs = Tensor.softmax(attn_scores)
    context = attn_probs.matmul(v)
    context = context.transpose(1, 2).contiguous().view(B, L, D)
    x = context.matmul(model.resblocks[i].attn_out_proj_weight.T) + model.resblocks[i].attn_out_proj_bias

    x += residual
    residual = x
    x = model.resblocks[i].ln_2(x)
    x = model.resblocks[i].mlp_c_fc(x)
    x = x.gelu()
    x = model.resblocks[i].mlp_c_proj(x)
    x += residual

  x = model.ln_final(x)  # [batch_size, n_ctx, transformer.width]
  argmax = text.argmax()
  x = x[0][argmax]
  x = x @ model.text_projection
  return x / (x * x).sum(axis=-1, keepdim=True).sqrt()

class ObjectFinder:
    def __init__(self, base_path="data/cameras"):
      self.base_path = base_path
      self.embeddings = {"objects": {}, "faces": {}, "texts": {}}
      self.clip = False # todo, should be able to init at start
      self.face = False # todo
      self.ocr = False
      self.jit_cache = {}

    def init_clip(self, prewarm=True):
      if self.clip: return
      self.clip = True
      self.model = OpenCLIP()
      if prewarm:
        print("prewarming CLIP....")
        for _ in range(2): _ = self.model._encode_text("text here", realize=True)
        for _ in range(2): _ = self.model(Tensor.rand(3, 224, 224)).numpy()
      print("DONE")

    def turn_off_clip(self):
      self.clip = False
      self.model = None

    def init_face(self):
      if self.face: return
      self.face = True
      self.blazeface = BlazeFace()
      self.adaface = ADAFACE()
    
    def turn_off_face(self):
      self.face = False
      self.blazeface = None
      self.adaface = None

    def init_ocr(self):
      self.ocr = True
      self.paddle_ocr = PaddleOCR()
       
    def turn_off_ocr(self):
      self.ocr = False
      self.paddle_ocr = None

    def find_object_folders(self, base_path="data/cameras"):
        object_folders = []
        if not os.path.exists(base_path): return object_folders
        for camera_folder in os.listdir(base_path):
            camera_path = os.path.join(base_path, camera_folder)
            if os.path.isdir(camera_path):
                objects_path = os.path.join(camera_path, "objects")
                if os.path.isdir(objects_path):
                    for date_folder in os.listdir(objects_path):
                        date_path = os.path.join(objects_path, date_folder)
                        if os.path.isdir(date_path):
                            object_folders.append(date_path)
        return object_folders

    def preprocess_clip(self, img):
      if type(img) == bytes:
        img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
      else:
        img = f"data/cameras{img}"
        img = cv2.imread(img) 
      img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
      return self.model.preprocess(img)
    
    def preprocess_face(self, img):
      if type(img) == bytes: # todo dup of above
        img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
      else:
        img = f"data/cameras{img}"
        img = cv2.imread(img) 
      img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
      if img.shape != (112, 112, 3): img = self.blazeface.preprocess(img)
      return img

    def search(self, query=None, top_k=10, cam_name=None, timestamp=None, query_embedding=None, is_face=False):
      embeddings = self.embeddings["faces" if is_face else "objects"]
      if not embeddings:
        print("No embeddings available.")
        return []

      text_results = []
      if query:
        texts = self.embeddings.get("texts", {})
        best_text_per_id = {}
        for path, descriptions in texts.items():
          normalized_path = path.replace("\\", "/")
          if cam_name and f"/cameras/{cam_name}/" not in normalized_path: continue
          if timestamp and f"/objects/{timestamp}/" not in normalized_path and "/objects/video/" not in normalized_path: continue
          for text in descriptions:
            score = SequenceMatcher(None, query.lower(), text.lower()).ratio()
            if score >= 0.5:
              filename = os.path.basename(path)
              object_id = event_img_info(filename.split(".jpg")[0])["object_id"] if filename.lower().endswith(".jpg") and "_" in filename else None
              item = {"path": path, "text": text, "score": score, "object_id": object_id}
              if object_id is not None:
                if object_id not in best_text_per_id or score > best_text_per_id[object_id]["score"]:
                  best_text_per_id[object_id] = item
              else:
                text_results.append(item)
        text_results.extend(best_text_per_id.values())
        text_results.sort(key=lambda x: x["score"], reverse=True)

      if query_embedding is None:
        query_embedding = self.model._encode_text(query)
        query_embedding = query_embedding.numpy()
      all_similarities = []
      for path, img_embedding in embeddings.items():
        if img_embedding is None: continue
        normalized_path = path.replace("\\", "/")
        if cam_name and f"/cameras/{cam_name}/" not in normalized_path: continue
        if timestamp and f"/objects/{timestamp}/" not in normalized_path and "/objects/video/" not in normalized_path:
          continue
        similarity = (img_embedding @ query_embedding.T).item()
        filename = os.path.basename(path)
        if filename.lower().endswith((".jpg")):
          object_id = event_img_info(filename.split(".jpg")[0])["object_id"] if "_" in filename else None
          all_similarities.append({"path": path, "score": similarity, "object_id": object_id})

      if any(item["object_id"] for item in all_similarities):
        best_per_id = {}
        for item in all_similarities:
          if item["object_id"] is not None:
            if item["object_id"] not in best_per_id or item["score"] > best_per_id[item["object_id"]]["score"]:
              best_per_id[item["object_id"]] = {"path": item["path"], "score": item["score"]}
        items_without_id = [{"path": item["path"], "score": item["score"]} for item in all_similarities if item["object_id"] is None]
        results = list(best_per_id.values()) + items_without_id
      else:
        results = [{"path": item["path"], "score": item["score"]} for item in all_similarities]
      results.sort(key=lambda x: x["score"], reverse=True)
      return (text_results + results)[:top_k]

    def _load_all_embeddings(self, embedding_type="objects"):
      total_loaded = 0
      valid_paths = set()
      cache_filename = "embeddings.pkl"
      target_embeddings = self.embeddings.get(embedding_type, {})

      for camera_folder in os.listdir(self.base_path):
        camera_path = os.path.join(self.base_path, camera_folder)
        if not os.path.isdir(camera_path): continue
        objects_path = os.path.join(camera_path, embedding_type)
        if not os.path.isdir(objects_path): continue
        for date_folder in os.listdir(objects_path):
          date_path = os.path.join(objects_path, date_folder)
          if not os.path.isdir(date_path): continue
          cache_file = os.path.join(date_path, cache_filename)
          if not os.path.exists(cache_file): continue
          with open(cache_file, "rb") as f: cache = pickle.load(f)
          folder_embeddings = cache.get("embeddings", {})
          valid_paths.update(folder_embeddings.keys())
          target_embeddings.update(folder_embeddings)
          total_loaded += len(folder_embeddings)
      stale_keys = set(target_embeddings.keys()) - valid_paths
      for k in stale_keys: del target_embeddings[k]

      print(f"\nTotal {embedding_type} embeddings loaded: {total_loaded}")
      # todo, dont love this, ignore blank text detections! this means we can't do texts alone too?
      if embedding_type == "objects" and self.ocr is not None: self._load_all_embeddings("texts")