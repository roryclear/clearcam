from models.objects import ObjectFinder
import numpy as np
from tinygrad import Tensor
import cv2
import urllib.request

def test_clip_outputs():
  img1 = cv2.imread("test/clip_images/f40.jpg")
  img1 = clip.model.preprocess(img1)
  emb1 = clip.model(Tensor(img1))
  emb1_text = clip.model._encode_text("ferrari f40")
  sim = (emb1_text @ emb1.T).numpy()[0]
  np.testing.assert_allclose(0.330654, sim, rtol=1e-6, atol=1e-6)

def test_face_outputs():
  resp1 = urllib.request.urlopen("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQg1tix5jlYuopDDGOKBV2aGokwhKcoyrqy8gKwF6y0ccGGTMirDpkhdTE&s=10")
  img1 = cv2.imdecode(np.asarray(bytearray(resp1.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
  img1 = clip.blazeface.preprocess(img1)
  emb1 = clip.adaface(Tensor(img1))

  resp2 = urllib.request.urlopen("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRdvN9A78sboT0l--iKNk5e_u8uXiuMy6p8nIPjmSjO_g&s=10")
  img2 = cv2.imdecode(np.asarray(bytearray(resp2.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
  img2 = clip.blazeface.preprocess(img2)
  emb2 = clip.adaface(Tensor(img2))
  sim = (emb1 @ emb2.T).numpy()[0]
  np.testing.assert_allclose(0.63024396, sim, rtol=1e-6, atol=1e-6)

if __name__ == "__main__":
  clip = ObjectFinder()
  clip.init_clip(prewarm=False)
  clip.init_face()
  test_clip_outputs()
  test_face_outputs()


