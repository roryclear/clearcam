from collections import UserDict
import numpy as np
import cv2
import math
import copy
from tinygrad import Tensor, nn, dtypes, TinyJit
from tinygrad.nn.state import safe_load, load_state_dict
from tinygrad.helpers import fetch

# f9df7d6425d7e54db702c5d58c30857b9f20de76 slopcopy
# f18d2f5382fbddbaa309391683204f1b26d8aecd switch from paddle to pure torch started

class Blank: pass

import time

# from clearcam
def jit_infer(fn, *x, jit_cache):
  shapes = tuple(xi.shape if hasattr(xi, "shape") else xi for xi in x)
  if shapes not in jit_cache:
    @TinyJit
    def compiled(*x): return fn(*x)
    jit_cache[shapes] = compiled
  return jit_cache[shapes](*x)

class PaddleOCR:
  def __init__(self, size="small", image_size=2560):
    self.image_size = image_size
    self.paddlex_pipeline = Blank()
    self.paddlex_pipeline._pipeline = Blank()
    self.paddlex_pipeline._pipeline.text_det_model = Blank()
    self.paddlex_pipeline._pipeline.text_det_model.infer = Blank()
    self.paddlex_pipeline._pipeline.text_det_model.infer.head = PPOCRV6SmallDetHead()
    self.paddlex_pipeline._pipeline.text_det_model.infer.model = Blank()
    self.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone = PPLCNetV4Backbone(PPLCNetV4Encoder(convolution=PPLCNetV4LargeStem(stem1_out_ch=16), blocks=make_pplcnetv4_blocks(DET_BLOCKS)))
    self.paddlex_pipeline._pipeline.text_det_model.infer.model.neck = (PPOCRV6SmallDetNeck())
    self.paddlex_pipeline._pipeline.text_rec_model = Blank()
    self.paddlex_pipeline._pipeline.text_rec_model.infer = PPOCRV6RecForTextRecognition(size=size)
    load_state_dict(self, safe_load(fetch(f"https://huggingface.co/roryclear/PaddleOCR/resolve/main/tiny_det_{size}_rec.safetensors")))

    if size == "tiny":
      with open("models/character_list_tiny.pkl", "rb") as f: self.character_list = pickle.load(f)
    else:
      with open("models/character_list.pkl", "rb") as f: self.character_list = pickle.load(f)

    self.jit_cache = {}

  def det(self, pixel_values):
    hidden_state = self.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.convolution(pixel_values)
    hidden_states = (hidden_state,)

    for block in self.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks:
      hidden_state = block(hidden_state)
      hidden_states += (hidden_state,)

    hidden_state = ()
    # stage_names from self.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.stage_names
    for i in range(1, 5): hidden_state += (hidden_states[i],)

    hidden_state = self.paddlex_pipeline._pipeline.text_det_model.infer.model.neck(hidden_state)
    logits = self.paddlex_pipeline._pipeline.text_det_model.infer.head(hidden_state)
    return logits[0][0]

  def rec(self, pixel_values):
    return self.paddlex_pipeline._pipeline.text_rec_model.infer(pixel_values=pixel_values)

  def __call__(self, input):
    image = read(input)
    raw_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    dt_boxes = self.det_preprocess(image=raw_img, image_size=self.image_size)

    all_subs = []

    for bno in range(len(dt_boxes)):
      tmp_box = copy.deepcopy(dt_boxes[bno])
      img_crop = get_minarea_rect_crop(image, tmp_box)
      all_subs.append(img_crop)
    
    rec_results = []
    for sub in all_subs:
      pixel_values = image_processor_preprocess(img=sub).contiguous().realize()
      logits = jit_infer(self.rec, pixel_values, jit_cache=self.jit_cache)
      res = post_process_text_recognition(self.character_list, logits)
      rec_results.append(res)
    return rec_results

  def det_preprocess(self, image, image_size=2560):
    height, width = image.shape[:2]

    # Preserve original dimensions for postprocessing
    target_shape = [height, width]

    # Fit the image inside a square, preserving aspect ratio
    scale = min(image_size / width, image_size / height)

    resize_width = max(1, int(round(width * scale)))
    resize_height = max(1, int(round(height * scale)))

    # Convert image to CHW
    stacked_images = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)

    # Resize without stretching
    stacked_images = _resize_bilinear_antialias(
      stacked_images, (resize_height, resize_width)
    )

    # Keep your original normalization
    image_mean = np.array(
      [103.5300, 116.2800, 123.6750], dtype=np.float32
    ).reshape(3, 1, 1)

    image_std = np.array(
      [57.3750, 57.1200, 58.3950], dtype=np.float32
    ).reshape(3, 1, 1)

    stacked_images = (stacked_images - image_mean) / image_std
    stacked_images = stacked_images[[2, 1, 0]]

    # Create square canvas filled with ZERO
    padded = np.zeros(
      (3, image_size, image_size), dtype=np.float32
    )

    # Centre the image (letterbox / pillarbox)
    x_offset = (image_size - resize_width) // 2
    y_offset = (image_size - resize_height) // 2

    padded[:, y_offset:y_offset + resize_height, x_offset:x_offset + resize_width] = stacked_images

    pixel_values = Tensor(padded).unsqueeze(0)
    target_sizes = target_shape

    prediction = jit_infer(self.det, pixel_values, jit_cache=self.jit_cache).numpy()
    # post process
    box_threshold = 0.6
    threshold = 0.3
    max_candidates = 1000
    min_size = 3
    unclip_ratio = 1.5
    src_height, src_width = target_sizes
    mask = prediction > threshold
    st = time.time()
    boxes = _boxes_from_bitmap(prediction, mask, src_width, src_height, box_threshold, unclip_ratio, min_size, max_candidates, image_size=self.image_size)
    print("rory time to here =", time.time() - st)
    det_results = boxes.astype(np.int16, copy=False) # todo
    dt_boxes = np.array(det_results)
    return dt_boxes

import pickle

# PPLCNetV4 block configs.  Each layer is
# (in_channels, out_channels, token_stride, use_token_squeeze_excitation, has_residual)
REC_BLOCKS = {
  "tiny": [
    [(48, 48, 1, True, True)],
    [(48, 48, 1, False, True)],
    [
      (48, 96, (2, 1), False, False),
      (96, 96, 1, True, True),
      (96, 96, 1, False, True),
    ],
    [
      (96, 160, (2, 1), False, False),
      (160, 160, 1, True, True),
      (160, 160, 1, False, True),
      (160, 160, 1, False, True),
    ],
  ],
  "small": [
    [(96, 96, 1, True, True)],
    [(96, 96, 1, False, True), (96, 96, 1, False, True)],
    [
      (96, 192, (2, 1), False, False),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
    ],
    [
      (192, 384, (2, 1), False, False),
      (384, 384, 1, True, True),
      (384, 384, 1, False, True),
    ],
  ],
  "medium": [
    [(128, 128, 1, True, True)],
    [
      (128, 256, 1, False, False),
      (256, 256, 1, False, True),
      (256, 256, 1, True, True),
    ],
    [
      (256, 512, (2, 1), False, False),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
    ],
    [
      (512, 768, (2, 1), False, False),
      (768, 768, 1, True, True),
      (768, 768, 1, False, True),
    ],
  ],
}

DET_BLOCKS = [
  [(32, 32, 1, True, True), (32, 32, 1, False, True)],
  [
    (32, 48, (2, 2), False, False),
    (48, 48, 1, True, True),
    (48, 48, 1, False, True),
  ],
  [
    (48, 64, (2, 2), False, False),
    (64, 64, 1, True, True),
    (64, 64, 1, False, True),
    (64, 64, 1, True, True),
    (64, 64, 1, False, True),
  ],
  [
    (64, 160, (2, 2), False, False),
    (160, 160, 1, True, True),
    (160, 160, 1, False, True),
  ],
]


def make_pplcnetv4_blocks(block_configs):
  return [
    PPLCNetV4Block([
      PPLCNetV4DepthwiseSeparableConvLayer(*layer)
      for layer in layers
    ])
    for layers in block_configs
  ]


# huggingface has PPOCRV6SmallRecHead and PPOCRV6TinyRecHead that have the same forward, nice

class PPLCNetV4Encoder():
  def __init__(self, convolution, blocks):
    self.convolution = convolution
    self.blocks = blocks

  def __call__(self, pixel_values: Tensor):
    ret = [] # just guessed this is how it works...test passes
    hidden_state = self.convolution(pixel_values)
    ret.append(hidden_state)
    for block in self.blocks:
      hidden_state = block(hidden_state)
      ret.append(hidden_state)
    return ret

class PPLCNetV4Backbone():
  def __init__(self, encoder):
    self.encoder = encoder


  def __call__(self, pixel_values: Tensor):
    hidden_states = self.encoder(pixel_values)
    feature_maps = ()
    for i in range(5): feature_maps += (hidden_states[i],) # todo just output the sum instead of a list from PPLCNetV4Encoder
    return feature_maps

class PPOCRV6RecHead():
  def __init__(self, backbone):
    self.backbone = backbone

  def __call__(self, pixel_values):
    hidden_state = self.backbone(pixel_values)[-1]
    hidden_state = hidden_state.avg_pool2d((3, 2))
    return hidden_state

class PPOCRV6TinyRecHead():
  def __init__(self):
    self.fc1 = nn.Linear(160, 80, bias=True)
    self.fc2 = nn.Linear(80, 6906, bias=True)

    self.norm1 = nn.BatchNorm(sz=160, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
    self.norm2 = nn.BatchNorm(sz=160, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
    self.conv1 = nn.Conv1d(in_channels=160, out_channels=160, kernel_size=5, stride=1, padding=2, dilation=1, groups=160, bias=False)
    self.conv2 = nn.Conv1d(in_channels=160, out_channels=160, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, bias=False)

  def __call__(self, hidden_states: Tensor):
    hidden_states = hidden_states.squeeze(2)
    hidden_states = self.conv1(hidden_states)
    hidden_states = self.norm1(hidden_states).hardswish()
    hidden_states = self.conv2(hidden_states)
    hidden_states = self.norm2(hidden_states).hardswish()
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = self.fc1(hidden_states)
    hidden_states = self.fc2(hidden_states)
    hidden_states = hidden_states.softmax(axis=2, dtype=dtypes.float32).cast(hidden_states.dtype)
    return hidden_states

class PPOCRV6SmallRecConvLayer():
  def __init__(self, in_channels, out_channels, kernel_size=(3, 3), groups=1):
    self.convolution = nn.Conv2d(
      in_channels=in_channels,
      out_channels=out_channels,
      kernel_size=kernel_size,
      stride=(1, 1),
      padding=(kernel_size[0] // 2, kernel_size[1] // 2),
      dilation=(1, 1),
      groups=groups,
      bias=False,
    )
    self.normalization = nn.BatchNorm(
      sz=out_channels,
      eps=1e-5,
      momentum=0.1,
      affine=True,
      track_running_stats=True,
    )

  def __call__(self, hidden_states):
    hidden_states = self.convolution(hidden_states)
    hidden_states = self.normalization(hidden_states)
    hidden_states = hidden_states.silu()
    return hidden_states


class PPOCRV6SmallRecAttention():
  def __init__(self, embed_dim, num_heads):
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.scale = self.head_dim ** -0.5
    self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
    self.projection = nn.Linear(embed_dim, embed_dim, bias=True)

  def __call__(self, hidden_states):
    bsz, tgt_len, embed_dim = hidden_states.shape
    mixed_qkv = self.qkv(hidden_states)
    mixed_qkv = mixed_qkv.reshape(bsz, tgt_len, 3, self.num_heads, embed_dim // self.num_heads).permute(2, 0, 3, 1, 4)
    query_states, key_states, value_states = mixed_qkv[0], mixed_qkv[1], mixed_qkv[2]

    attn_weights = query_states.matmul(key_states.transpose(-1, -2)) * self.scale
    attn_weights = attn_weights.softmax(axis=-1)
    attn_output = attn_weights.matmul(value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, tgt_len, -1).contiguous()
    attn_output = self.projection(attn_output)
    return attn_output


class PPOCRV6SmallRecMLP():
  def __init__(self, in_features, hidden_features):
    self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
    self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

  def __call__(self, hidden_state):
    hidden_state = self.fc1(hidden_state)
    hidden_state = hidden_state.silu()
    hidden_state = self.fc2(hidden_state)
    return hidden_state


class PPOCRV6SmallRecBlock():
  def __init__(self, embed_dim, num_heads, mlp_ratio):
    self.self_attn = PPOCRV6SmallRecAttention(embed_dim, num_heads)
    self.layer_norm1 = nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=True)
    self.mlp = PPOCRV6SmallRecMLP(embed_dim, int(embed_dim * mlp_ratio))
    self.layer_norm2 = nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=True)

  def __call__(self, hidden_states):
    residual = hidden_states
    hidden_states = self.layer_norm1(hidden_states)
    hidden_states = self.self_attn(hidden_states)
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.layer_norm2(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


class PPOCRV6SmallRecEncoderWithSVTR():
  def __init__(self, in_channels, hidden_size, num_heads, mlp_ratio, depth, conv_kernel_size, layer_norm_eps):
    self.conv_block = [
      PPOCRV6SmallRecConvLayer(in_channels, hidden_size, kernel_size=(1, 1)),
      PPOCRV6SmallRecConvLayer(in_channels, hidden_size, kernel_size=(1, 1)),
      PPOCRV6SmallRecConvLayer(hidden_size, hidden_size, kernel_size=conv_kernel_size, groups=hidden_size),
    ]

    self.svtr_block = [
      PPOCRV6SmallRecBlock(hidden_size, num_heads, mlp_ratio)
      for _ in range(depth)
    ]

    self.norm = nn.LayerNorm(
        normalized_shape=hidden_size,
        eps=layer_norm_eps,
        elementwise_affine=True,
    )

  def __call__(self, hidden_states: Tensor):
    residual = self.conv_block[0](hidden_states)

    hidden_states = self.conv_block[1](hidden_states)
    hidden_states = hidden_states + self.conv_block[2](hidden_states)

    batch_size, channels, height, width = hidden_states.shape
    hidden_states = hidden_states.flatten(2).transpose(1, 2)
    for block in self.svtr_block: hidden_states = block(hidden_states)

    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
    hidden_states = hidden_states + residual
    hidden_states = hidden_states.squeeze(2).transpose(1, 2)

    return hidden_states



class PPOCRV6SmallRecHead():
  def __init__(self, in_channels, hidden_size, num_heads, mlp_ratio, depth, out_features, conv_kernel_size, layer_norm_eps):
    self.encoder = PPOCRV6SmallRecEncoderWithSVTR(in_channels=in_channels, hidden_size=hidden_size, num_heads=num_heads, mlp_ratio=mlp_ratio, depth=depth, conv_kernel_size=conv_kernel_size, layer_norm_eps=layer_norm_eps)
    self.head = nn.Linear(in_features=hidden_size, out_features=out_features, bias=True)

  def __call__(self, hidden_states: Tensor):
    outputs = self.encoder(hidden_states)
    hidden_states = self.head(outputs)
    hidden_states = hidden_states.softmax(axis=2, dtype=dtypes.float32).cast(hidden_states.dtype)
    return hidden_states

class PPOCRV6RecForTextRecognition():
  def __init__(self, size="small"):
    if size == "tiny":
      stem = PPLCNetV4SmallStem()
      head = PPOCRV6TinyRecHead()
    else:
      stem1_out_ch = 48 if size == "small" else 64
      stem = PPLCNetV4LargeStem(stem1_out_ch=stem1_out_ch)
      hidden_size = 120 if size == "small" else 192
      in_channels = 384 if size == "small" else 768
      mlp_ratio = 2.0 if size == "small" else 4.0
      head = PPOCRV6SmallRecHead(
        in_channels=in_channels,
        hidden_size=hidden_size,
        num_heads=8,
        mlp_ratio=mlp_ratio,
        depth=2,
        out_features=18710,
        conv_kernel_size=(1, 7),
        layer_norm_eps=1e-6,
      )

    blocks = make_pplcnetv4_blocks(REC_BLOCKS[size])
    self.model = PPOCRV6RecHead(PPLCNetV4Backbone(PPLCNetV4Encoder(stem, blocks)))
    self.head = head

  def __call__(self, pixel_values):
    outputs = self.model(pixel_values)
    head_outputs = self.head(outputs)
    return head_outputs
  
class PPOCRV6SmallDetConvBatchnormLayer():
  def __init__(self, transposed=False):
    if not transposed:
      self.convolution = nn.Conv2d(in_channels=64, out_channels=16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1, bias=False,)
    else:
      self.convolution = nn.ConvTranspose2d(in_channels=16, out_channels=16, kernel_size=(2, 2), stride=(2, 2), padding=(0, 0), output_padding=(0, 0), groups=1, bias=True, dilation=(1, 1),)

    self.norm = nn.BatchNorm2d(16, eps=1e-5, affine=True, track_running_stats=True)

  def __call__(self, hidden_states: Tensor):
    hidden_states = self.convolution(hidden_states)
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states.relu()
    return hidden_states

class PPOCRV6SmallDetHead():
  def __init__(self):
    self.conv_down = PPOCRV6SmallDetConvBatchnormLayer(transposed=False)
    self.conv_up = PPOCRV6SmallDetConvBatchnormLayer(transposed=True)
    self.conv_final = nn.ConvTranspose2d(in_channels=16, out_channels=1, kernel_size=2, stride=2, padding=0, output_padding=0, groups=1, bias=True, dilation=1,)
    
  def __call__(self, hidden_states: Tensor):
    hidden_states = self.conv_down(hidden_states)
    hidden_states = self.conv_up(hidden_states)
    hidden_states = self.conv_final(hidden_states)
    hidden_states = hidden_states.sigmoid()
    return hidden_states


class PPOCRV6SmallDetDepthwiseSeparableConvLayer():
  def __init__(self):
    self.depthwise_convolution = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2), dilation=(1, 1), groups=64, bias=True)
    self.pointwise_convolution = nn.Conv2d(in_channels=64, out_channels=16, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=False,)
    self.squeeze_excitation_module = PPOCRV6SmallDetSqueezeExcitationModule(channels=16, reduced=4)

  def __call__(self, hidden_states: Tensor) -> Tensor:
    hidden_states = self.depthwise_convolution(hidden_states)
    hidden_states = self.pointwise_convolution(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_module(hidden_states)
    return hidden_states

class PPOCRV6SmallDetSqueezeExcitationModule():
  def __init__(self, channels, reduced):
    self.conv1 = nn.Conv2d(in_channels=channels, out_channels=reduced, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=True)
    self.conv2 = nn.Conv2d(in_channels=reduced, out_channels=channels, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=True)

  def __call__(self, hidden_states):
    residual = hidden_states
    hidden_states = hidden_states.mean(axis=(2, 3), keepdim=True)
    hidden_states = self.conv1(hidden_states).relu()
    hidden_states = self.conv2(hidden_states)
    hidden_states = (0.2 * hidden_states + 0.5).clamp(0.0, 1.0)
    return residual * hidden_states 

class PPOCRV6SmallDetResidualSqueezeExcitationLayer():
  def __init__(self, in_channels):
    self.in_conv = nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=False)
    self.squeeze_excitation_block = PPOCRV6SmallDetSqueezeExcitationModule(channels=64, reduced=16)

  def __call__(self, hidden_states):
    hidden_states = self.in_conv(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_block(hidden_states)
    return hidden_states

class PPOCRV6SmallDetNeck():
  def __init__(self):
    self.insert_conv = [
      PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=32),
      PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=48),
      PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=64),
      PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=160),
    ]

    self.input_conv = [
      PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
    ]

  def __call__(self, feature_maps):
    fused = []
    for conv, feature in zip(self.insert_conv, feature_maps):  # [p2, p3, p4, p5]
      hidden_states = conv(feature)
      fused.append(hidden_states)

    for i in range(2, -1, -1):  # p4 -> p3-> p2
      next_size = tuple(s * 2 for s in fused[i + 1].shape[-2:])
      fused[i] = fused[i] + fused[i + 1].interpolate(size=next_size, mode="nearest")

    features = []
    for conv, feat in zip(self.input_conv, [fused[0], fused[1], fused[2], fused[3]]):
      features.append(conv(feat))

    processed = []
    upsample_scales = [1, 2, 4, 8]  # p2, p3, p4, p5
    for feat, scale in zip(features, upsample_scales):
      if scale != 1:
        size = tuple(s * scale for s in feat.shape[-2:])
        hidden_states = feat.interpolate(size=size, mode="nearest")
      else:
        hidden_states = feat
      processed.append(hidden_states)

    fused_feature_map = processed[-1].cat(*processed[-2::-1], dim=1)  # [p5, p4, p3, p2]
    return fused_feature_map

class PPLCNetV4SqueezeExcitationModule():
  def __init__(self, channels):
    self.convolutions = [
      nn.Conv2d(in_channels=channels, out_channels=channels // 4, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=True),
      lambda x: x.relu(),
      nn.Conv2d(in_channels=channels // 4, out_channels=channels, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=True),
      lambda x: x.hardsigmoid(),
    ]

  def __call__(self, hidden_state):
    residual = hidden_state
    hidden_state = hidden_state.mean(axis=(2, 3), keepdim=True)
    for layer in self.convolutions: hidden_state = layer(hidden_state)
    hidden_state = residual * hidden_state
    return hidden_state

class PPLCNetV4DepthwiseSeparableConvLayer():
  def __init__(self, in_channels, out_channels, token_stride=1, use_token_squeeze_excitation=True, has_residual=True):
    if token_stride == 1 and in_channels == out_channels:
      self.token_conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=in_channels, bias=True)
    else:
      self.token_conv = PPLCNetV4ConvLayer(in_channels=in_channels, out_channels=in_channels, kernel_size=(3, 3), stride=token_stride, padding=(1, 1), groups=in_channels, ReLU=False)
    if use_token_squeeze_excitation:
      self.token_squeeze_excitation = PPLCNetV4SqueezeExcitationModule(channels=in_channels)
    else:
      self.token_squeeze_excitation = None

    self.channel_conv1 = PPLCNetV4ConvLayer(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), ReLU=False)
    self.channel_conv2 = PPLCNetV4ConvLayer(in_channels=in_channels * 2, out_channels=out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), ReLU=False)
    self.has_residual = has_residual

  def __call__(self, hidden_states: Tensor) -> Tensor:
    hidden_states = self.token_conv(hidden_states)
    if self.token_squeeze_excitation is not None:
      hidden_states = self.token_squeeze_excitation(hidden_states)
    residual = hidden_states
    hidden_states = self.channel_conv1(hidden_states)
    hidden_states = hidden_states.gelu(approximate="none")
    hidden_states = self.channel_conv2(hidden_states)
    hidden_states = residual + hidden_states if self.has_residual else hidden_states
    return hidden_states

class PPLCNetV4Block():
  def __init__(self, blocks):
    self.blocks = blocks

  def __call__(self, hidden_states):
    for block in self.blocks: hidden_states = block(hidden_states)
    return hidden_states

class PPLCNetV4ConvLayer():
  def __init__(self, in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=1, ReLU=True):
    self.convolution = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=1, groups=groups, bias=False)
    self.normalization = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1,)
    self.relu = ReLU

  def __call__(self, input):
    hidden_state = self.convolution(input)
    hidden_state = self.normalization(hidden_state)
    hidden_state = hidden_state.relu() if self.relu else hidden_state
    return hidden_state

class PPLCNetV4SmallStem():
  def __init__(self):
    self.conv1 = PPLCNetV4ConvLayer(in_channels=3, out_channels=24, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ReLU=False)
    self.conv2 = PPLCNetV4ConvLayer(in_channels=24, out_channels=48, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ReLU=False)

  def __call__(self, hidden_states):
    hidden_states = self.conv1(hidden_states)
    hidden_states = hidden_states.gelu(approximate="none")
    hidden_states = self.conv2(hidden_states)
    return hidden_states

class PPLCNetV4LargeStem():
  def __init__(self, stem1_out_ch=16):
    self.stem1 = PPLCNetV4ConvLayer(in_channels=3, out_channels=stem1_out_ch, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ReLU=True)
    self.stem2a = PPLCNetV4ConvLayer(in_channels=stem1_out_ch, out_channels=stem1_out_ch // 2, kernel_size=(2, 2), stride=(1, 1), padding=(0, 0), ReLU=True)
    self.stem2b = PPLCNetV4ConvLayer(in_channels=stem1_out_ch // 2, out_channels=stem1_out_ch, kernel_size=(2, 2), stride=(1, 1), padding=(0, 0), ReLU=True)
    self.stem3 = PPLCNetV4ConvLayer(in_channels=stem1_out_ch * 2, out_channels=stem1_out_ch, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ReLU=True)
    self.stem4 = PPLCNetV4ConvLayer(in_channels=stem1_out_ch, out_channels=stem1_out_ch * 2, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), ReLU=True)

  def __call__(self, pixel_values):
    embedding = self.stem1(pixel_values)
    embedding = embedding.pad((0, 1, 0, 1))
    emb_stem_2a = self.stem2a(embedding)
    emb_stem_2a = emb_stem_2a.pad((0, 1, 0, 1))
    emb_stem_2a = self.stem2b(emb_stem_2a)
    pooled_emb = embedding.max_pool2d(kernel_size=2, stride=1, padding=0, dilation=1, ceil_mode=True)
    embedding = pooled_emb.cat(emb_stem_2a, dim=1)
    embedding = self.stem3(embedding)
    embedding = self.stem4(embedding)
    return embedding

def read(img):
  with open(img, "rb") as f:
    img_array = np.frombuffer(f.read(), np.uint8)
  return cv2.imdecode(img_array, flags=1)


def _resize_bilinear_antialias(arr, size):
  out_h, out_w = size
  res = np.empty(arr.shape[:-2] + (out_h, out_w), dtype=np.float32)
  for idx in np.ndindex(arr.shape[:-2]):
    ch = np.ascontiguousarray(arr[idx], dtype=np.float32)
    interp = cv2.INTER_AREA if (out_h <= ch.shape[0] and out_w <= ch.shape[1]) else cv2.INTER_LINEAR
    res[idx] = cv2.resize(ch, (out_w, out_h), interpolation=interp)
  return res

def _bitmap_runs(bitmap: np.ndarray):
  # row-major horizontal runs of True: (y, x_start, x_end_inclusive)
  height, width = bitmap.shape
  padded = np.zeros((height, width + 2), dtype=np.int8)
  padded[:, 1:-1] = bitmap
  d = np.diff(padded, axis=1)
  ys, xs = np.nonzero(d == 1)
  _, xe = np.nonzero(d == -1)
  return ys, xs, xe - 1

def _run_components(ys, xs, xe, width: int, height: int, max_candidates: int):
  # 8-connected components over runs via union-find; runs in scan order so root id == first pixel
  n = ys.size
  parent = np.arange(n, dtype=np.int32)
  if n:
    W = width + 2
    y64 = ys.astype(np.int64)
    key = y64 * W + xs
    endkey = y64 * W + xe
    row_first = np.searchsorted(ys, np.arange(height + 1), side="left")
    prev_lo = row_first[np.maximum(ys - 1, 0)]
    prev_hi = row_first[ys]
    lo = np.searchsorted(endkey, (y64 - 1) * W + xs - 1, side="left")
    hi = np.searchsorted(key, (y64 - 1) * W + xe + 1, side="right")
    lo = np.maximum(lo, prev_lo)
    hi = np.minimum(hi, prev_hi)
    counts = np.where(ys > 0, np.maximum(hi - lo, 0), 0)
    tot = int(counts.sum())
    if tot:
      u = np.repeat(np.arange(n, dtype=np.int32), counts)
      off = np.arange(tot, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
      v = np.repeat(lo.astype(np.int32), counts) + off
      for _ in range(24):
        pu, pv = parent[u], parent[v]
        np.minimum.at(parent, np.maximum(pu, pv), np.minimum(pu, pv))
        new = parent[parent]
        if np.array_equal(new, parent): break
        parent = new
    for _ in range(int(math.ceil(math.log2(max(n, 2)))) + 2): parent = parent[parent]
  roots = np.flatnonzero(parent == np.arange(n, dtype=np.int32))
  # cv2.findContours order is reverse scan order: descending (first_y, first_x)
  order = np.argsort(ys[roots].astype(np.int64) * width + xs[roots])[::-1]
  roots = roots[order][:max_candidates]
  count = roots.size
  slot = np.full(n, -1, dtype=np.int32)
  slot[roots] = np.arange(count, dtype=np.int32)
  return slot[parent], count

def _line_mask(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int):
  height, width = mask.shape
  dx, dy = x1 - x0, y1 - y0
  if abs(dx) >= abs(dy):
    if dx == 0:
      if 0 <= x0 < width and 0 <= y0 < height: mask[y0, x0] = True
      return
    if dx < 0: x0, y0, x1, y1 = x1, y1, x0, y0; dx, dy = -dx, -dy
    xs = np.arange(x0, x1 + 1, dtype=np.int32)
    ys = np.ceil(y0 + (xs - x0) * (dy / dx) - 0.5).astype(np.int32)
  else:
    if dy < 0: x0, y0, x1, y1 = x1, y1, x0, y0; dx, dy = -dx, -dy
    ys = np.arange(y0, y1 + 1, dtype=np.int32)
    xs = np.ceil(x0 + (ys - y0) * (dx / dy) - 0.5).astype(np.int32)
  ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
  mask[ys[ok], xs[ok]] = True

def _quad_mask(quad: np.ndarray, height: int, width: int):
  yy, xx = np.mgrid[0:height, 0:width]
  area2 = sum(int(quad[i, 0]) * int(quad[(i + 1) % 4, 1]) - int(quad[(i + 1) % 4, 0]) * int(quad[i, 1]) for i in range(4))
  sgn = 1 if area2 >= 0 else -1
  inside = np.ones((height, width), dtype=bool)
  for i in range(4):
    x1, y1 = int(quad[i, 0]), int(quad[i, 1])
    x2, y2 = int(quad[(i + 1) % 4, 0]), int(quad[(i + 1) % 4, 1])
    inside &= ((x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1)) * sgn >= 0
  for i in range(4):
    _line_mask(inside, int(quad[i, 0]), int(quad[i, 1]), int(quad[(i + 1) % 4, 0]), int(quad[(i + 1) % 4, 1]))
  return inside

def _sort_quad(pts):
  pts = sorted((tuple(float(v) for v in p) for p in pts), key=lambda p: p[0])
  left = sorted(pts[:2], key=lambda p: p[1])
  right = sorted(pts[2:], key=lambda p: p[1])
  return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)

def _boxes_from_bitmap(prediction: np.ndarray, bitmap: np.ndarray, dest_width: int, dest_height: int, box_threshold: float, unclip_ratio: float,
  min_size: int, max_candidates: int, image_size=2560):

  height, width = bitmap.shape

  # Recreate the exact letterbox geometry
  scale = min(image_size / dest_width, image_size / dest_height)

  resize_width = int(round(dest_width * scale))
  resize_height = int(round(dest_height * scale))

  x_offset = (image_size - resize_width) // 2
  y_offset = (image_size - resize_height) // 2

  # Convert prediction coordinates back to original image coordinates
  width_scale = image_size / (width * scale)
  height_scale = image_size / (height * scale)

  x_pad = x_offset / scale
  y_pad = y_offset / scale

  ys, xs, xe = _bitmap_runs(bitmap)
  comp, count = _run_components(ys, xs, xe, width, height, max_candidates)
  if count == 0: return np.zeros((0, 4, 2), dtype=np.int16)

  # run endpoints contain every support-function extreme of each component
  keep_run = comp >= 0
  c = comp[keep_run]
  px = np.concatenate([xs[keep_run], xe[keep_run]]).astype(np.float32)
  py = np.concatenate([ys[keep_run], ys[keep_run]]).astype(np.float32)
  pc = np.concatenate([c, c])
  order = np.argsort(pc, kind="stable")
  px, py, pc = px[order], py[order], pc[order]
  starts = np.searchsorted(pc, np.arange(count, dtype=np.int32))

  def seg_minmax(pu):
    return (np.diagonal(np.minimum.reduceat(pu, starts, axis=1)),
            np.diagonal(np.maximum.reduceat(pu, starts, axis=1)))

  # coarse min-area-rect angle sweep over a fixed grid
  n_angles = 180
  angles = np.arange(n_angles, dtype=np.float32) * np.float32(math.pi / n_angles)
  ca, sa = np.cos(angles), np.sin(angles)
  proj = ca[:, None] * px[None, :] + sa[:, None] * py[None, :]
  widths = np.maximum.reduceat(proj, starts, axis=1) - np.minimum.reduceat(proj, starts, axis=1)
  areas = widths * np.roll(widths, -n_angles // 2, axis=0)
  theta = angles[np.argmin(areas, axis=0)]

  # fixed ternary refinement per component
  def eval_areas(th):
    cc = np.cos(th).astype(np.float32)[:, None]
    ss = np.sin(th).astype(np.float32)[:, None]
    pu = px[None, :] * cc + py[None, :] * ss
    u0, u1 = seg_minmax(pu)
    pv = -px[None, :] * ss + py[None, :] * cc
    v0, v1 = seg_minmax(pv)
    return (u1 - u0) * (v1 - v0)

  delta = math.pi / n_angles
  lo, hi = theta - delta, theta + delta
  for _ in range(16):
    m1 = lo + (hi - lo) / 3.0; m2 = hi - (hi - lo) / 3.0
    left = eval_areas(m1) <= eval_areas(m2)
    hi = np.where(left, m2, hi); lo = np.where(left, lo, m1)
  theta = (lo + hi) / 2.0

  cos = np.cos(theta).astype(np.float32); sin = np.sin(theta).astype(np.float32)
  pu = px[None, :] * cos[:, None] + py[None, :] * sin[:, None]
  u0, u1 = seg_minmax(pu)
  pv = -px[None, :] * sin[:, None] + py[None, :] * cos[:, None]
  v0, v1 = seg_minmax(pv)
  w, h = u1 - u0, v1 - v0
  cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
  cx, cy = cu * cos - cv * sin, cu * sin + cv * cos
  su = np.array([1, 1, -1, -1], dtype=np.float32)[None, :]
  sv = np.array([1, -1, -1, 1], dtype=np.float32)[None, :]
  hw, hh = (w / 2.0)[:, None], (h / 2.0)[:, None]
  ex = cx[:, None] + su * hw * cos[:, None] + sv * hh * (-sin[:, None])
  ey = cy[:, None] + su * hw * sin[:, None] + sv * hh * cos[:, None]
  corners = np.stack([ex, ey], axis=-1)

  distance = (w * h * unclip_ratio) / (2.0 * np.maximum(w + h, 1e-6))
  we, he = w + 2.0 * distance, h + 2.0 * distance
  short_side = np.minimum(we, he)
  out_boxes = np.zeros((count, 4, 2), dtype=np.float32)
  scores = np.zeros(count, dtype=np.float32)

  for i in range(count):
    box = _sort_quad(corners[i])
    xmin = max(0, min(math.floor(float(box[:, 0].min())), width - 1))
    xmax = max(0, min(math.ceil(float(box[:, 0].max())), width - 1))
    ymin = max(0, min(math.floor(float(box[:, 1].min())), height - 1))
    ymax = max(0, min(math.ceil(float(box[:, 1].max())), height - 1))
    q = box.copy(); q[:, 0] -= xmin; q[:, 1] -= ymin
    mask = _quad_mask(q.astype(np.int32), ymax - ymin + 1, xmax - xmin + 1)
    scores[i] = prediction[ymin:ymax + 1, xmin:xmax + 1][mask].mean() if mask.any() else 0.0
    cos_i, sin_i = math.cos(float(theta[i])), math.sin(float(theta[i]))
    exi = (cx[i] + su * (we[i] * 0.5) * cos_i + sv * (he[i] * 0.5) * (-sin_i)).reshape(-1)
    eyi = (cy[i] + su * (we[i] * 0.5) * sin_i + sv * (he[i] * 0.5) * cos_i).reshape(-1)
    expanded = _sort_quad(np.stack([exi, eyi], axis=-1))

    expanded[:, 0] = np.clip(
      np.round(expanded[:, 0] * width_scale - x_pad),
      0, dest_width
    )

    expanded[:, 1] = np.clip(
      np.round(expanded[:, 1] * height_scale - y_pad),
      0, dest_height
    )

    out_boxes[i] = expanded

  keep = (short_side >= min_size + 2) & (scores >= box_threshold)
  idx = np.nonzero(keep)[0]
  boxes = out_boxes[idx].astype(np.int16)
  return boxes


def pad(image):
  pad_height, pad_width = 48, 320

  h, w = image.shape[-2:]

  # Resize if image exceeds target dimensions
  if h > pad_height or w > pad_width:
    scale = min(pad_height / h, pad_width / w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))

    image = Tensor(_resize_bilinear_antialias(image.numpy(), (new_h, new_w)))

    h, w = image.shape[-2:]

  # Pad bottom and right
  image = image.pad((0, pad_width - w, 0, pad_height - h))

  return image

def image_processor_preprocess(img):
  image = np.asarray(img)
  image = Tensor(image.transpose(2, 0, 1)).unsqueeze(0)

  default_height, default_width = 48, 320
  ratio = max(image.shape[-1] / image.shape[-2], default_width / default_height)

  target_width = int(default_height * ratio)
  target_height = default_height

  ratio = image.shape[-1] / float(image.shape[-2])
  target_width = min(target_width, math.ceil(default_height * ratio))

  stacked_images = image.float().interpolate(size=(target_height, target_width), mode="linear", align_corners=False)
  stacked_images = stacked_images[:, 2:3].cat(stacked_images[:, 1:2], stacked_images[:, 0:1], dim=1)
  stacked_images = (stacked_images - 127.5) / 127.5

  return pad(stacked_images)

def post_process_text_recognition(character_list, logits,) -> list[dict[str, str | float]]:
  preds_idx = logits.argmax(axis=-1)[0].tolist()

  output = []
  for i in range(40): # todo, whyy 40?
    text_id = preds_idx[i]
    if (i == 0 or text_id != preds_idx[i - 1]) and text_id != 0: output.append(character_list[text_id])
  results = ("".join(output))
  return results

def _min_area_rect_points(points: np.ndarray):
  # pure numpy minAreaRect for small point sets: min area rectangle has a side parallel to a hull edge
  pts = np.asarray(points, dtype=np.float32)
  n = pts.shape[0]
  best_area = None
  best = None
  for i in range(n):
    for j in range(i + 1, n):
      v = pts[j] - pts[i]
      norm = math.sqrt(float(v[0] * v[0] + v[1] * v[1]))
      if norm < 1e-12: continue
      ux, uy = v[0] / norm, v[1] / norm
      vx, vy = -uy, ux
      pu = pts[:, 0] * ux + pts[:, 1] * uy
      pv = pts[:, 0] * vx + pts[:, 1] * vy
      u0, u1 = float(pu.min()), float(pu.max())
      v0, v1 = float(pv.min()), float(pv.max())
      area = (u1 - u0) * (v1 - v0)
      if best_area is None or area < best_area:
        best_area = area
        best = (ux, uy, vx, vy, u0, u1, v0, v1)
  ux, uy, vx, vy, u0, u1, v0, v1 = best
  cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
  hw, hh = (u1 - u0) / 2.0, (v1 - v0) / 2.0
  cx, cy = cu * ux + cv * vx, cu * uy + cv * vy
  corners = np.array([
    [cx + hw * ux + hh * vx, cy + hw * uy + hh * vy],
    [cx + hw * ux - hh * vx, cy + hw * uy - hh * vy],
    [cx - hw * ux - hh * vx, cy - hw * uy - hh * vy],
    [cx - hw * ux + hh * vx, cy - hw * uy + hh * vy],
  ], dtype=np.float32)
  return corners

def get_minarea_rect_crop(img: np.ndarray, points: np.ndarray) -> np.ndarray:
  box = _min_area_rect_points(np.array(points).astype(np.int32).astype(np.float32))
  points = sorted(list(box), key=lambda x: x[0])
  index_a = min(range(2), key=lambda i: points[i][1])
  index_d = max(range(2), key=lambda i: points[i][1])
  index_b = min(range(2, 4), key=lambda i: points[i][1])
  index_c = max(range(2, 4), key=lambda i: points[i][1])
  box = [points[index_a], points[index_b], points[index_c], points[index_d]]
  crop_img = get_rotate_crop_image(img, np.array(box))
  return crop_img

def getPerspectiveTransform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
  # 8x8 linear solve via fixed-iteration Gauss-Jordan with partial pivoting (no linalg)
  src = np.asarray(src, dtype=np.float64)
  dst = np.asarray(dst, dtype=np.float64)
  x, y = src[:, 0], src[:, 1]
  xp, yp = dst[:, 0], dst[:, 1]
  A = np.zeros((8, 8), dtype=np.float64)
  b = np.zeros((8,), dtype=np.float64)
  A[0::2, 0] = x; A[0::2, 1] = y; A[0::2, 2] = 1.0
  A[0::2, 6] = -x * xp; A[0::2, 7] = -y * xp
  b[0::2] = xp
  A[1::2, 3] = x; A[1::2, 4] = y; A[1::2, 5] = 1.0
  A[1::2, 6] = -x * yp; A[1::2, 7] = -y * yp
  b[1::2] = yp
  M = np.concatenate([A, b[:, None]], axis=1)
  row_idx = np.arange(8)
  for col in range(8):
    piv = col + int(np.argmax(np.abs(M[col:, col])))
    swap = row_idx.copy()
    swap[col], swap[piv] = swap[piv], swap[col]
    M = M[swap]
    M[col] = M[col] / M[col, col]
    factors = M[:, col].copy()
    factors[col] = 0.0
    M = M - factors[:, None] * M[col][None, :]
  return np.append(M[:, 8], 1.0).reshape(3, 3)

def _invert_homography(M: np.ndarray) -> np.ndarray:
  a, b, c = M[0]
  d, e, f = M[1]
  g, h, i = M[2]
  det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  return np.array([
    [e * i - f * h, c * h - b * i, b * f - c * e],
    [f * g - d * i, a * i - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ], dtype=np.float64) / det

def _cubic_weights(t: np.ndarray):
  # INTER_CUBIC (Catmull-Rom-ish with a = -0.75)
  a = -0.75
  t2 = t * t
  t3 = t2 * t
  w0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a
  w1 = ((a + 2.0) * t - (a + 3.0)) * t2 + 1.0
  u = 1.0 - t
  w2 = ((a + 2.0) * u - (a + 3.0)) * (u * u) + 1.0
  v = 2.0 - t
  w3 = ((a * v - 5.0 * a) * v + 8.0 * a) * v - 4.0 * a
  return w0, w1, w2, w3

def warpPerspective(img: np.ndarray, M: np.ndarray, dsize) -> np.ndarray:
  # static-shape inverse mapping with INTER_CUBIC sampling and BORDER_REPLICATE
  out_w, out_h = int(dsize[0]), int(dsize[1])
  Minv = _invert_homography(np.asarray(M, dtype=np.float64))
  ys, xs = np.mgrid[0:out_h, 0:out_w]
  xs = xs.astype(np.float64); ys = ys.astype(np.float64)
  den = Minv[2, 0] * xs + Minv[2, 1] * ys + Minv[2, 2]
  u = (Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2]) / den
  v = (Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2]) / den
  # OpenCV's 8U remap path quantizes map coords to 1/32 subpixels
  u = np.round(u * 32.0) / 32.0
  v = np.round(v * 32.0) / 32.0
  sx = np.floor(u).astype(np.int32)
  sy = np.floor(v).astype(np.int32)
  fx = u - sx
  fy = v - sy
  wx = _cubic_weights(fx)
  wy = _cubic_weights(fy)
  height, width = img.shape[:2]
  out = np.zeros((out_h, out_w) + img.shape[2:], dtype=np.float64)
  src = img.astype(np.float64)
  for j in range(4):
    yy = np.clip(sy + (j - 1), 0, height - 1)
    for i in range(4):
      xx = np.clip(sx + (i - 1), 0, width - 1)
      w = wy[j] * wx[i]
      out += src[yy, xx] * w[..., None]
  if img.dtype == np.uint8:
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
  return out.astype(img.dtype)

def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
  img_crop_width = int(max(np.sqrt(np.sum((points[0] - points[1]) ** 2)), np.sqrt(np.sum((points[2] - points[3]) ** 2)),))
  img_crop_height = int(max(np.sqrt(np.sum((points[0] - points[3]) ** 2)),np.sqrt(np.sum((points[1] - points[2]) ** 2))))
  pts_std = np.float32([[0, 0], [img_crop_width, 0], [img_crop_width, img_crop_height], [0, img_crop_height]])
  M = getPerspectiveTransform(points.astype(np.float32), pts_std)
  dst_img = warpPerspective(img, M, (img_crop_width, img_crop_height))
  dst_img_height, dst_img_width = dst_img.shape[:2]
  if dst_img_width == 0: return dst_img
  return np.rot90(dst_img, k=int(dst_img_height / dst_img_width >= 1.5))

def text_rec_model_forward(self, pixel_values: Tensor):
  outputs = self.model(pixel_values)
  head_outputs = self.head(outputs.last_hidden_state)
  if type(head_outputs) == Tensor: return head_outputs
  return head_outputs.last_hidden_state

if __name__ == "__main__":
  exit()
  ocr = PaddleOCR("small")
  result = ocr("zonda.jpg")
  print(result)
  assert result == ['GESPOT', 'AG', 'AUTO', '', '', '粤Z·82H8港', '沪A·911M5']
  result = ocr("f1.jpg")
  print(result)
  assert result == ['FILRK', 'LARK', 'KENWOOD', 'KENWOOD', 'Sun', '儿', 'BMWJapar']
  result = ocr("sf90.jpg")
  print(result)
  assert result == ['AG', 'AUTO', '神户314°', 'R', '15-87', '和泉583', '12-74', 'W', '4にn33C', '53-91']
  result = ocr("tiguan.png")
  print(result)
  assert result == ["AK64 DMV", "4"]
  print("done")
  ocr = PaddleOCR("tiny")
  result = ocr("zonda.jpg")
  print(result)
  assert result == ['GESPOT', 'AG', 'AUTO', '352955512283', '52039826387252', '粤Z·82H8卷', '沪A·9115']
  result = ocr("f1.jpg")
  print(result)
  assert result == ['FILRK', 'ARK', 'KENWOOD', 'KENWOOD', 'Sum', '', 'BMWJapal']
  result = ocr("sf90.jpg")
  print(result)
  assert result == ['AG', 'STO', '神户314°', 'R', '15:87', '和果5836', '12-74', '', 'GCD33C', '253-91']
  result = ocr("tiguan.png")
  print(result)
  assert result == ['AK64 DMV', 'A']
  print("done")
  ocr = PaddleOCR("medium")
  result = ocr("zonda.jpg")
  print(result)
  assert result == ['GESPOT', 'AG', 'AUTO', '', 'のが', '粤Z·82H8港', '沪A·911M5']
  result = ocr("f1.jpg")
  print(result)
  assert result == ['FILRK', 'ARK', 'KENWOOD', 'KENWOOD', 'Sun', '元', 'SMW Japar']
  result = ocr("sf90.jpg")
  print(result)
  assert result == ['AG', 'AUTO UTTT', '神戸314°', 'R', '15-87', '和泉583', '12-74', 'M', 'Uにn33C', '53-91']
  result = ocr("tiguan.png")
  print(result)
  assert result == ['AK64 DMV', '4']
  print("done")
  ocr = PaddleOCR("small", image_size=640)

  ocr = PaddleOCR("tiny", image_size=640)
  for _ in range(2): _ = ocr("tiguan.png")
  st = time.perf_counter()
  for _ in range(10): result = ocr("tiguan.png")
  print(f"FPS tiny: {10 / (time.perf_counter() - st):.2f}")
  print(result,"\n")

  for _ in range(2): _ = ocr("tiguan.png")
  st = time.perf_counter()
  for _ in range(10): result = ocr("tiguan.png")
  print(f"FPS small: {10 / (time.perf_counter() - st):.2f}")
  print(result,"\n")

  ocr = PaddleOCR("medium", image_size=640)
  for _ in range(2): _ = ocr("tiguan.png")
  st = time.perf_counter()
  for _ in range(10): result = ocr("tiguan.png")
  print(f"FPS medium: {10 / (time.perf_counter() - st):.2f}")
  print(result,"\n")