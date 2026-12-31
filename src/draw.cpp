#include "draw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// stb_easy_font is a header-only ASCII bitmap font.
#include "stb_easy_font.h"

namespace {

inline int ClampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t Blend(uint8_t dst, uint8_t src, float alpha) {
  float v = dst * (1.0f - alpha) + src * alpha;
  return static_cast<uint8_t>(std::lround(std::max(0.0f, std::min(255.0f, v))));
}

}  // namespace

Color ClassColor(int class_id) {
  // Deterministic golden-ratio hue palette, bright enough for RGB masks/boxes.
  const float h = std::fmod(static_cast<float>(class_id) * 0.61803398875f + 0.05f, 1.0f);
  const float s = 0.78f;
  const float v = 0.98f;
  const float h6 = h * 6.0f;
  const int i = static_cast<int>(std::floor(h6));
  const float f = h6 - i;
  const float p = v * (1.0f - s);
  const float q = v * (1.0f - s * f);
  const float t = v * (1.0f - s * (1.0f - f));
  float r = v, g = t, b = p;
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
  }
  return Color{static_cast<uint8_t>(r * 255.0f), static_cast<uint8_t>(g * 255.0f),
               static_cast<uint8_t>(b * 255.0f)};
}

void FillRect(Image& img, int x0, int y0, int x1, int y1, Color color, float alpha) {
  if (img.Empty()) return;
  int ix0 = ClampInt(std::min(x0, x1), 0, img.width);
  int ix1 = ClampInt(std::max(x0, x1), 0, img.width);
  int iy0 = ClampInt(std::min(y0, y1), 0, img.height);
  int iy1 = ClampInt(std::max(y0, y1), 0, img.height);
  if (alpha >= 0.999f) {
    for (int y = iy0; y < iy1; ++y) {
      for (int x = ix0; x < ix1; ++x) {
        uint8_t* p = img.Pixel(x, y);
        p[0] = color.r;
        p[1] = color.g;
        p[2] = color.b;
      }
    }
    return;
  }
  alpha = std::max(0.0f, std::min(1.0f, alpha));
  for (int y = iy0; y < iy1; ++y) {
    for (int x = ix0; x < ix1; ++x) {
      uint8_t* p = img.Pixel(x, y);
      p[0] = Blend(p[0], color.r, alpha);
      p[1] = Blend(p[1], color.g, alpha);
      p[2] = Blend(p[2], color.b, alpha);
    }
  }
}

void DrawLine(Image& img, int x0, int y0, int x1, int y1, Color color, int thickness) {
  if (img.Empty()) return;
  int dx = std::abs(x1 - x0);
  int dy = std::abs(y1 - y0);
  int sx = x0 < x1 ? 1 : -1;
  int sy = y0 < y1 ? 1 : -1;
  int err = dx - dy;
  thickness = std::max(1, thickness);
  const int r = thickness / 2;
  while (true) {
    if (thickness == 1) {
      if (x0 >= 0 && x0 < img.width && y0 >= 0 && y0 < img.height) {
        uint8_t* p = img.Pixel(x0, y0);
        p[0] = color.r;
        p[1] = color.g;
        p[2] = color.b;
      }
    } else {
      for (int oy = -r; oy <= r; ++oy) {
        for (int ox = -r; ox <= r; ++ox) {
          int x = x0 + ox, y = y0 + oy;
          if (x >= 0 && x < img.width && y >= 0 && y < img.height) {
            uint8_t* p = img.Pixel(x, y);
            p[0] = color.r;
            p[1] = color.g;
            p[2] = color.b;
          }
        }
      }
    }
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x0 += sx;
    }
    if (e2 < dx) {
      err += dx;
      y0 += sy;
    }
  }
}

void DrawRect(Image& img, int x0, int y0, int x1, int y1, Color color, int thickness) {
  if (img.Empty()) return;
  x0 = ClampInt(x0, 0, img.width - 1);
  x1 = ClampInt(x1, 0, img.width - 1);
  y0 = ClampInt(y0, 0, img.height - 1);
  y1 = ClampInt(y1, 0, img.height - 1);
  if (x1 < x0) std::swap(x0, x1);
  if (y1 < y0) std::swap(y0, y1);
  thickness = std::max(1, thickness);
  for (int t = 0; t < thickness; ++t) {
    int lx = ClampInt(x0 + t, 0, img.width - 1);
    int rx = ClampInt(x1 - t, 0, img.width - 1);
    int ty = ClampInt(y0 + t, 0, img.height - 1);
    int by = ClampInt(y1 - t, 0, img.height - 1);
    for (int x = lx; x <= rx; ++x) {
      uint8_t* p1 = img.Pixel(x, ty);
      p1[0] = color.r; p1[1] = color.g; p1[2] = color.b;
      uint8_t* p2 = img.Pixel(x, by);
      p2[0] = color.r; p2[1] = color.g; p2[2] = color.b;
    }
    for (int y = ty; y <= by; ++y) {
      uint8_t* p1 = img.Pixel(lx, y);
      p1[0] = color.r; p1[1] = color.g; p1[2] = color.b;
      uint8_t* p2 = img.Pixel(rx, y);
      p2[0] = color.r; p2[1] = color.g; p2[2] = color.b;
    }
  }
}

void DrawRotatedBox(Image& img, float cx, float cy, float w, float h, float angle,
                    Color color, int thickness) {
  if (img.Empty()) return;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float hw = w * 0.5f;
  const float hh = h * 0.5f;
  const float v1x = hw * c, v1y = hw * s;
  const float v2x = -hh * s, v2y = hh * c;
  const float rx = cx + v1x, ry = cy + v1y;
  const float lx = cx - v1x, ly = cy - v1y;
  const int x[4] = {static_cast<int>(std::lround(rx + v2x)),
                    static_cast<int>(std::lround(rx - v2x)),
                    static_cast<int>(std::lround(lx - v2x)),
                    static_cast<int>(std::lround(lx + v2x))};
  const int y[4] = {static_cast<int>(std::lround(ry + v2y)),
                    static_cast<int>(std::lround(ry - v2y)),
                    static_cast<int>(std::lround(ly - v2y)),
                    static_cast<int>(std::lround(ly + v2y))};
  for (int i = 0; i < 4; ++i) {
    const int j = (i + 1) % 4;
    DrawLine(img, x[i], y[i], x[j], y[j], color, thickness);
  }
}

void FillCircle(Image& img, int cx, int cy, int radius, Color color) {
  if (img.Empty() || radius <= 0) return;
  for (int y = -radius; y <= radius; ++y) {
    for (int x = -radius; x <= radius; ++x) {
      if (x * x + y * y > radius * radius) continue;
      int px = cx + x, py = cy + y;
      if (px >= 0 && px < img.width && py >= 0 && py < img.height) {
        uint8_t* p = img.Pixel(px, py);
        p[0] = color.r;
        p[1] = color.g;
        p[2] = color.b;
      }
    }
  }
}

int TextWidth(const std::string& text, int scale) {
  std::string tmp = text;
  return stb_easy_font_width(&tmp[0]) * std::max(1, scale);
}

int TextHeight(int scale) {
  // stb_easy_font glyphs are 12 px line height; visible glyph height is ~8 px.
  return 8 * std::max(1, scale) + 2;
}

void DrawText(Image& img, int x, int y, const std::string& text, Color color, int scale) {
  if (img.Empty() || text.empty()) return;
  scale = std::max(1, scale);
  stb_easy_font_spacing(1.0f);
  std::string tmp = text;
  // Each quad consumes 64 bytes (4 vertices * 16 bytes); reserve generously.
  std::vector<char> buffer(static_cast<size_t>(tmp.size() + 1) * 64 * 20 + 256, 0);
  unsigned char rgba[4] = {color.r, color.g, color.b, 255};
  const int quads = stb_easy_font_print(0.0f, 0.0f, &tmp[0], rgba, buffer.data(),
                                        static_cast<int>(buffer.size()));
  struct Vertex {
    float x, y, z;
    unsigned char c[4];
  };
  const Vertex* verts = reinterpret_cast<const Vertex*>(buffer.data());
  for (int q = 0; q < quads; ++q) {
    float minx = verts[q * 4].x, maxx = verts[q * 4].x;
    float miny = verts[q * 4].y, maxy = verts[q * 4].y;
    for (int j = 1; j < 4; ++j) {
      minx = std::min(minx, verts[q * 4 + j].x);
      maxx = std::max(maxx, verts[q * 4 + j].x);
      miny = std::min(miny, verts[q * 4 + j].y);
      maxy = std::max(maxy, verts[q * 4 + j].y);
    }
    int x0 = x + static_cast<int>(std::lround(minx * scale));
    int y0 = y + static_cast<int>(std::lround(miny * scale));
    int x1 = x + static_cast<int>(std::lround(maxx * scale));
    int y1 = y + static_cast<int>(std::lround(maxy * scale));
    FillRect(img, x0, y0, std::max(x0 + 1, x1), std::max(y0 + 1, y1), color, 1.0f);
  }
}

void DrawLabel(Image& img, int x, int y, const std::string& text, Color fg, Color bg,
               int scale, float bg_alpha) {
  if (img.Empty() || text.empty()) return;
  scale = std::max(1, scale);
  const int w = TextWidth(text, scale) + 6;
  const int h = TextHeight(scale) + 2;
  x = ClampInt(x, 0, std::max(0, img.width - w));
  y = ClampInt(y, 0, std::max(0, img.height - h));
  FillRect(img, x, y, x + w, y + h, bg, bg_alpha);
  DrawText(img, x + 3, y + 2, text, fg, scale);
}
