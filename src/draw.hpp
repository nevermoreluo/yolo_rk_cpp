#pragma once

#include "image.hpp"

#include <cstdint>
#include <string>

struct Color {
  uint8_t r = 255;
  uint8_t g = 255;
  uint8_t b = 255;
};

Color ClassColor(int class_id);

void FillRect(Image& img, int x0, int y0, int x1, int y1, Color color, float alpha = 1.0f);
void DrawRect(Image& img, int x0, int y0, int x1, int y1, Color color, int thickness = 2);
void DrawRotatedBox(Image& img, float cx, float cy, float w, float h, float angle,
                    Color color, int thickness = 2);
void DrawLine(Image& img, int x0, int y0, int x1, int y1, Color color, int thickness = 1);
void FillCircle(Image& img, int cx, int cy, int radius, Color color);

int TextWidth(const std::string& text, int scale = 2);
int TextHeight(int scale = 2);
void DrawText(Image& img, int x, int y, const std::string& text, Color color, int scale = 2);
void DrawLabel(Image& img, int x, int y, const std::string& text, Color fg, Color bg,
               int scale = 2, float bg_alpha = 0.75f);
