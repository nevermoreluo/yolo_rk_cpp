#include "image.hpp"

#include <cstdio>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

bool LoadImage(const std::string& path, Image& out, std::string* err) {
  int w = 0, h = 0, channels = 0;
  unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &channels, 3);
  if (!pixels) {
    if (err) {
      const char* reason = stbi_failure_reason();
      *err = "failed to load image '" + path + "': " + (reason ? reason : "unknown error");
    }
    return false;
  }
  out.width = w;
  out.height = h;
  out.data.assign(pixels, pixels + static_cast<size_t>(w) * h * 3);
  stbi_image_free(pixels);
  return true;
}

bool SaveImageJpg(const std::string& path, const Image& img, int quality, std::string* err) {
  if (img.Empty()) {
    if (err) *err = "cannot save empty image";
    return false;
  }
  if (!stbi_write_jpg(path.c_str(), img.width, img.height, 3, img.data.data(), quality)) {
    if (err) *err = "failed to write image '" + path + "'";
    return false;
  }
  return true;
}
