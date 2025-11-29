from patchify import patchify

def patching(image,channel,image_patch_size = 512):
  patched_images = patchify(image, (image_patch_size, image_patch_size, channel), step=image_patch_size)
  return patched_images