#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> data;  // RGB, 3 bytes per pixel

  bool Empty() const { return width <= 0 || height <= 0 || data.empty(); }
  uint8_t* Pixel(int x, int y) { return &data[(static_cast<size_t>(y) * width + x) * 3]; }
  const uint8_t* Pixel(int x, int y) const {
    return &data[(static_cast<size_t>(y) * width + x) * 3];
  }
};

bool LoadImage(const std::string& path, Image& out, std::string* err = nullptr);
bool SaveImageJpg(const std::string& path, const Image& img, int quality = 92,
                  std::string* err = nullptr);
